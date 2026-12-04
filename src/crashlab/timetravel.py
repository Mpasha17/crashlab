"""Time-travel debugging: fork a recorded run at step N, *edit that step*, and continue.

:func:`crashlab.fork` already re-runs a recording up to a step from its cassette and goes
live from there with request patches applied. This module adds the "edit the step
itself" half and the bookkeeping around it:

- ``edit=`` at the fork step: override the **LLM response** (text and / or tool calls),
  the **tool result**, the **system prompt**, a **message**, or the **model params**
  (or pass any :mod:`crashlab.patch` patch);
- after the fork step the run goes **live** (the agent's real client / tools), or a
  **stand-in** answers the LLM calls instead (``responder=`` a function, or ``"parent"``
  to serve the parent's recorded responses step for step), so a fork can run offline;
- :func:`what_if` forks the same step N times with N edits and says which children
  pass;
- :func:`lineage` / :func:`fork_diff` show the fork tree of a run and a child's diff
  against its parent (:mod:`crashlab.compare` / :mod:`crashlab.diff_report`).

Every child is an ordinary stored run linked to its parent (``forked_from``,
``fork_step``), so ``crashlab show`` / ``diff`` / ``export-test`` work on it as usual.

.. code-block:: python

    import crashlab

    child = crashlab.fork("last", at=2, edit="Sorry, I can't refund that order.")
    batch = crashlab.timetravel.what_if("last", at=1, edits={
        "empty": {"tool_result": {}},
        "html": {"tool_result": "<html>502</html>"},
    })
    print(batch.summary())
"""

from __future__ import annotations

import contextlib
import copy
import json
import os
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

from .models import SEVERITY_RANK, Run, Step
from .patch import (
    MessagePatch,
    ModelParamPatch,
    PatchSet,
    SystemPromptPatch,
    ToolResultPatch,
    as_patchset,
    preview_patches,
)
from .replay.divergence import DivergenceError, ForkError, ReplayError
from .replay.engine import Forker, ToolsMode, _execute, _load_source, _target, recorded_env
from .store import Store

__all__ = [
    "ForkDiff",
    "ForkNode",
    "Response",
    "StandInRequest",
    "WhatIfResult",
    "WhatIfRow",
    "fork",
    "fork_diff",
    "lineage",
    "parent_stand_in",
    "what_if",
]

_SERVE_AS = "crashlab.replay.serve_as"
_OVERRIDE = "crashlab.fork.response_override"


# --- edits -----------------------------------------------------------------------------


@dataclass
class Response:
    """An LLM response to serve instead of calling the model: ``text`` and / or
    ``tool_calls`` (``[{"name": "lookup", "arguments": {...}}]``)."""

    text: str | None = None
    tool_calls: list[dict[str, Any]] = field(default_factory=list)

    @classmethod
    def coerce(cls, value: Any) -> Response:
        if isinstance(value, Response):
            return value
        if isinstance(value, str):
            return cls(text=value)
        if isinstance(value, Mapping):
            calls = value.get("tool_calls") or []
            return cls(text=value.get("text", value.get("content")), tool_calls=list(calls))
        raise ForkError(f"not an LLM response: {value!r} (a str, a dict or a Response)")

    def describe(self) -> str:
        parts = []
        if self.text is not None:
            t = " ".join(self.text.split())
            parts.append(json.dumps(t if len(t) <= 60 else t[:59] + "…", ensure_ascii=False))
        parts += [f"call {c.get('name')}()" for c in self.tool_calls]
        return " + ".join(parts) or '""'


_EDIT_KEYS = {
    "response",
    "tool_calls",
    "tool_result",
    "tool_error",
    "system",
    "system_append",
    "messages",
    "model",
    "params",
    "patch",
}


def _is_patch_like(value: Any) -> bool:
    if isinstance(value, PatchSet):
        return True
    if isinstance(value, Mapping):
        return "kind" in value or "patches" in value
    if isinstance(value, (list, tuple)):
        return all(_is_patch_like(v) or hasattr(v, "kind") for v in value)
    return hasattr(value, "kind") and hasattr(value, "describe")


def _parse_edit(edit: Any, source: Run, at: int) -> tuple[PatchSet, Response | None]:
    """``edit`` -> (request patches, LLM response override at the fork step)."""
    if edit is None:
        return PatchSet(), None
    step = next((s for s in source.steps if s.idx == at), None)
    kind = step.operation if step is not None else None
    if isinstance(edit, (str, Response)):  # "edit that step" with a plain value
        if kind == "execute_tool" and isinstance(edit, str):
            edit = {"tool_result": edit}
        else:
            edit = {"response": edit}
    if _is_patch_like(edit):
        return as_patchset(edit), None
    if not isinstance(edit, Mapping):
        raise ForkError(f"unsupported edit {edit!r}: a str, a dict, a Response or a patch")
    unknown = sorted(set(edit) - _EDIT_KEYS)
    if unknown:
        raise ForkError(f"unknown edit key(s) {unknown}; use {sorted(_EDIT_KEYS)}")
    patches = as_patchset(edit["patch"]) if edit.get("patch") is not None else PatchSet()
    response = None
    if "response" in edit or "tool_calls" in edit:
        if kind != "chat":
            raise ForkError(
                f"a response edit needs an LLM step: step {at} of {source.run_id} is "
                f"{kind or 'missing'}"
            )
        r = edit.get("response")
        response = Response.coerce(r) if r is not None else Response()
        if edit.get("tool_calls"):
            response.tool_calls = list(edit["tool_calls"])
    if "tool_result" in edit or "tool_error" in edit:
        if kind != "execute_tool":
            raise ForkError(
                f"a tool-result edit needs a tool step: step {at} of {source.run_id} is "
                f"{kind or 'missing'}"
            )
        patches = patches + ToolResultPatch(
            step=at, result=edit.get("tool_result"), error=edit.get("tool_error")
        )
    if edit.get("system") is not None:
        patches = patches + SystemPromptPatch(op="replace", text=str(edit["system"]))
    if edit.get("system_append") is not None:
        patches = patches + SystemPromptPatch(op="append", text=str(edit["system_append"]))
    msgs = edit.get("messages")
    if msgs is not None:
        if kind != "chat":
            raise ForkError(f"a message edit needs an LLM step: step {at} is {kind or 'missing'}")
        items = msgs.items() if isinstance(msgs, Mapping) else enumerate(msgs)
        for i, content in items:
            if content is not None:
                patches = patches + MessagePatch(step=at, index=int(i), content=content)
    if edit.get("model") is not None or edit.get("params"):
        patches = patches + ModelParamPatch(
            model=edit.get("model"), params=dict(edit.get("params") or {})
        )
    return patches, response


# --- synthetic responses ------------------------------------------------------------------


def _family(api: str) -> str | None:
    if api.startswith("anthropic"):
        return "anthropic"
    if api == "openai.responses":
        return "responses"
    if api.startswith(("openai.chat", "litellm")) or api == "openai.completions":
        return "chat"
    return None


def _raw_for(family: str, resp: Response, template: dict[str, Any] | None, n: int) -> dict:
    base = copy.deepcopy(template) if isinstance(template, dict) else {}
    calls = resp.tool_calls
    if family == "chat":
        msg: dict[str, Any] = {"role": "assistant", "content": resp.text}
        if calls:
            msg["tool_calls"] = [
                {
                    "id": c.get("id") or f"call_tt{n}_{i}",
                    "type": "function",
                    "function": {
                        "name": c["name"],
                        "arguments": json.dumps(c.get("arguments") or {}),
                    },
                }
                for i, c in enumerate(calls)
            ]
        base.update(
            choices=[
                {
                    "index": 0,
                    "message": msg,
                    "finish_reason": "tool_calls" if calls else "stop",
                    "logprobs": None,
                }
            ]
        )
        base.setdefault("id", f"chatcmpl-tt{n}")
        base.setdefault("object", "chat.completion")
        base.setdefault("created", 0)
        base.setdefault("model", "stand-in")
        return base
    if family == "anthropic":
        blocks: list[dict[str, Any]] = []
        if resp.text is not None:
            blocks.append({"type": "text", "text": resp.text})
        for i, c in enumerate(calls):
            blocks.append({
                "type": "tool_use", "id": c.get("id") or f"toolu_tt{n}_{i}",
                "name": c["name"], "input": c.get("arguments") or {},
            })  # fmt: skip
        base.update(content=blocks, stop_reason="tool_use" if calls else "end_turn")
        base["stop_sequence"] = None
        base.setdefault("id", f"msg_tt{n}")
        base.setdefault("type", "message")
        base.setdefault("role", "assistant")
        base.setdefault("model", "stand-in")
        base.setdefault("usage", {"input_tokens": 0, "output_tokens": 0})
        return base
    items: list[dict[str, Any]] = []
    if resp.text is not None:
        items.append({
            "type": "message", "id": f"msg_tt{n}", "role": "assistant", "status": "completed",
            "content": [{"type": "output_text", "text": resp.text, "annotations": []}],
        })  # fmt: skip
    for i, c in enumerate(calls):
        items.append({
            "type": "function_call", "id": f"fc_tt{n}_{i}",
            "call_id": c.get("id") or f"call_tt{n}_{i}", "name": c["name"],
            "arguments": json.dumps(c.get("arguments") or {}), "status": "completed",
        })  # fmt: skip
    base.update(output=items, status="completed")
    base.setdefault("id", f"resp_tt{n}")
    base.setdefault("object", "response")
    base.setdefault("model", "stand-in")
    return base


def _normalize(family: str, raw: dict[str, Any]) -> dict[str, Any]:
    from .capture import normalize as N

    fn = {
        "chat": N.normalize_openai_chat_response,
        "anthropic": N.normalize_anthropic_response,
        "responses": N.normalize_openai_responses_response,
    }[family]
    return fn(raw)[0]


@dataclass
class StandInRequest:
    """What a stand-in ``responder`` sees for one LLM call after the fork step."""

    step: int  # the step index this call gets in the child run
    api: str  # e.g. "openai.chat.completions"
    request: dict[str, Any]  # normalized: {"system", "messages", "tools", "params"}
    parent_step: Step | None  # the parent's step at the same index, if any


Responder = Callable[[StandInRequest], Any]


def parent_stand_in(req: StandInRequest) -> Any:
    """Built-in stand-in (``responder="parent"``): answer with the parent's recorded LLM
    response at the same step, so a fork runs fully offline. Raises :class:`ForkError`
    when the parent has no LLM step there."""
    p = req.parent_step
    if p is None or p.operation != "chat" or p.raw_response is None:
        raise ForkError(
            f"stand-in 'parent': the parent run has no recorded LLM response at step "
            f"{req.step}; pass a responder or fork live"
        )
    return p


class TimeTravelForker(Forker):
    """:class:`~crashlab.replay.engine.Forker` plus a response override at the fork step
    and an optional stand-in for the LLM calls after it."""

    def __init__(
        self,
        source: Run,
        *,
        response: Response | None = None,
        responder: Responder | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(source, **kwargs)
        self.response = response
        self.responder = responder
        self.response_served = False
        self.stand_in_calls = 0

    def prepare_run(self, run: Run) -> None:
        super().prepare_run(run)
        extra = []
        if self.response is not None:
            extra.append(f"response at step {self.at_step}: {self.response.describe()}")
        if self.responder is not None:
            extra.append("stand-in after the fork step")
        if extra:
            base = [] if not self.patches.patches else [run.patch_description or ""]
            run.patch_description = "; ".join(base + extra)
            run.tags.append("time-travel")

    def _template(self, api: str, idx: int) -> Step | None:
        chats = [s for s in self.source.steps if s.operation == "chat"]
        same = next((s for s in chats if s.idx == idx), None)
        if same is not None and same.attributes.get("crashlab.api") == api:
            return same
        return next((s for s in chats if s.attributes.get("crashlab.api") == api), None)

    def _synth(self, pending: Any, value: Any, how: str) -> Step:
        api = str(pending.attributes.get("crashlab.api") or "")
        if isinstance(value, Step):  # a recorded step served as-is (parent stand-in)
            src = value.model_copy(deep=True)
            src.attributes[_SERVE_AS] = "patched"
            src.attributes[_OVERRIDE] = how
            return src
        family = _family(api)
        if family is None:
            raise ForkError(
                f"step {pending.idx}: response edits support OpenAI chat / Responses, "
                f"LiteLLM and Anthropic calls, not {api or 'this provider'}"
            )
        resp = Response.coerce(value)
        tmpl = self._template(api, pending.idx)
        raw = _raw_for(family, resp, tmpl.raw_response if tmpl else None, pending.idx)
        norm = _normalize(family, raw)
        attrs = {
            k: v
            for k, v in (tmpl.attributes if tmpl else {}).items()
            if not k.startswith(("crashlab.stream.", "crashlab.replay.", "crashlab.fork."))
        }
        attrs["gen_ai.response.finish_reasons"] = norm.get("finish_reasons") or []
        attrs[_SERVE_AS] = "patched"
        attrs[_OVERRIDE] = how
        return Step(
            run_id=self.source.run_id,
            idx=pending.idx,
            span_id=f"tt{pending.idx:06d}",
            operation="chat",
            name=pending.name,
            attributes=attrs,
            request=pending.request,
            response=norm,
            raw_response=raw,
            request_hash=pending.request_hash,
        )

    def source_for(self, pending: Any) -> Step | None:
        live = super().source_for(pending)
        if pending.idx < self.at_step or pending.operation != "chat":
            return live
        if pending.idx == self.at_step and self.response is not None:
            with self._lock:
                self.response_served = True
            return self._synth(pending, self.response, "edit")
        if self.responder is None:
            return None
        req = StandInRequest(
            step=pending.idx,
            api=str(pending.attributes.get("crashlab.api") or ""),
            request=pending.request,
            parent_step=self.steps.get(pending.idx),
        )
        out = self.responder(req)
        if out is None:
            return None  # the responder passes: this call goes live
        with self._lock:
            self.stand_in_calls += 1
        return self._synth(pending, out, "stand-in")

    def finalize(self, run: Run, exc: BaseException | None) -> DivergenceError | None:
        from .models import Finding

        if self.response is not None and not self.response_served and self.divergence is None:
            self.flags.append(Finding(
                kind="fork", step=self.at_step, severity="warn",
                message=f"the response edit at step {self.at_step} was never served",
            ))  # fmt: skip
        return super().finalize(run, exc)


# --- fork ------------------------------------------------------------------------------------


def fork(
    run: Run | str = "last",
    at_step: int | None = None,
    *,
    at: int | None = None,
    edit: Any = None,
    patch: Any = None,
    responder: Responder | str | None = None,
    live: bool = True,
    fn: Callable[..., Any] | None = None,
    overrides: dict[str, Any] | None = None,
    client: Any = None,
    tools: ToolsMode = "cassette_if_match",
    allow_live_side_effects: bool = False,
    store_dir: str | os.PathLike[str] | None = None,
    raise_errors: bool = False,
) -> Run:
    """Fork ``run`` at step ``at`` (alias ``at_step``), apply ``edit`` there, continue.

    - Steps ``< at`` replay from the cassette (no network; a mismatch raises
      :class:`~crashlab.replay.DivergenceError`).
    - ``edit``: a str (the LLM response at an LLM step, the tool result at a tool step),
      a :class:`Response`, a dict with any of ``response``, ``tool_calls``,
      ``tool_result``, ``tool_error``, ``system``, ``system_append``, ``messages``
      (``{index: text}``), ``model``, ``params``, ``patch``; or patches (as ``patch=``).
    - After the fork step, LLM calls go **live** (``live=True``, the default) or to a
      stand-in: ``responder(StandInRequest) -> str | dict | Response | Step | None``
      (``None`` lets that call go live), or ``responder="parent"`` (the parent's recorded
      responses, see :func:`parent_stand_in`). ``live=False`` without a responder uses
      ``"parent"``.

    Returns the child run, stored and linked to its parent (``forked_from`` /
    ``fork_step``). Everything else is as in :func:`crashlab.replay.fork`.
    """
    if at is None:
        at = at_step
    elif at_step is not None and at_step != at:
        raise ForkError(f"pass the fork step once: at={at} and at_step={at_step} differ")
    if at is None:
        raise ForkError("pass the fork step: fork(run, at=N)")
    if not isinstance(at, int) or isinstance(at, bool):
        raise ForkError(f"the fork step must be an int, not {at!r}")
    if responder == "parent" or (responder is None and not live):
        responder = parent_stand_in
    elif isinstance(responder, str):
        raise ForkError(f"unknown stand-in {responder!r}: pass a function or 'parent'")
    store = Store(store_dir)
    source = _load_source(store, run)
    n = len(source.steps)
    if at < 0:
        at += n
    if not 0 <= at < max(n, 1):
        raise ForkError(f"fork step {at} is out of range: run {source.run_id} has {n} steps")
    patches, response = _parse_edit(edit, source, at)
    if patch is not None:
        patches = patches + as_patchset(patch)
    early = [s for s in patches.bound_steps() if s < at]
    if early:
        raise ForkError(
            f"patches target step(s) {early} before the fork step {at}; steps before the "
            "fork are replayed from the cassette and cannot be patched"
        )
    preview_patches(patches, source, fork_step=at)
    data = dict(overrides or {})
    if client is not None:
        data["client"] = client
    with recorded_env(source):
        target, args, kwargs = _target(source, fn, data, store)
    forker = TimeTravelForker(
        source,
        response=response,
        responder=responder,  # type: ignore[arg-type]
        at_step=at,
        patches=patches,
        tools=tools,
        allow_live_side_effects=allow_live_side_effects,
        store_dir=store.root,
    )
    error = _execute(forker, target, args, kwargs, offline=False)
    if forker.divergence is not None:
        raise forker.divergence from (
            error if error is not None and error is not forker.divergence else None
        )
    from .patch import PatchError

    if error is not None and (
        raise_errors or isinstance(error, (PatchError, ForkError, KeyboardInterrupt))
    ):
        raise error
    return store.load_run(forker.replay_run_id)  # type: ignore[arg-type]


# --- pass / fail ----------------------------------------------------------------------------


def passed(run: Run) -> bool:
    """A child passes when its checks pass; without checks, when it ended ``ok`` with no
    error-level finding."""
    if run.outcome != "unknown":
        return run.outcome == "pass"
    if run.status != "ok" or run.error is not None:
        return False
    return not any(
        f.kind != "fork" and f.rank >= SEVERITY_RANK["error"] for f in run.findings or []
    )


# --- what-if batches --------------------------------------------------------------------------


@dataclass
class WhatIfRow:
    label: str
    edit: Any
    run: Run | None = None
    error: str | None = None
    passed: bool = False

    def to_dict(self) -> dict[str, Any]:
        r = self.run
        return {
            "label": self.label,
            "run_id": r.run_id if r else None,
            "passed": self.passed,
            "status": r.status if r else "error",
            "outcome": r.outcome if r else None,
            "output": r.output if r else None,
            "edit": r.patch_description if r else None,
            "error": self.error
            or (f"{r.error.type}: {r.error.message}" if r and r.error else None),
        }


@dataclass
class WhatIfResult:
    parent: Run
    at: int
    rows: list[WhatIfRow]

    @property
    def passing(self) -> list[WhatIfRow]:
        return [r for r in self.rows if r.passed]

    @property
    def failing(self) -> list[WhatIfRow]:
        return [r for r in self.rows if not r.passed]

    def summary(self) -> str:
        ok = ", ".join(r.label for r in self.passing) or "none"
        return (
            f"what-if at step {self.at} of {self.parent.run_id}: "
            f"{len(self.passing)}/{len(self.rows)} pass ({ok})"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "parent": self.parent.run_id,
            "at": self.at,
            "passed": len(self.passing),
            "total": len(self.rows),
            "rows": [r.to_dict() for r in self.rows],
        }


def what_if(
    run: Run | str = "last",
    *,
    at: int,
    edits: Mapping[str, Any] | Iterable[Any],
    check: Callable[[Run], bool] | None = None,
    **fork_kwargs: Any,
) -> WhatIfResult:
    """Fork the same step once per edit and grade every child.

    ``edits``: ``{label: edit}`` or a list of edits (labelled ``edit-1`` ...); each edit
    is what :func:`fork` takes as ``edit=``. ``check(child) -> bool`` decides pass / fail
    (default: :func:`passed`). A fork that cannot run (prefix divergence, a bad edit) is
    a failing row with its error, not an exception. Every child gets the tag
    ``what-if:<parent run id>:<at>``.
    """
    store = Store(fork_kwargs.get("store_dir"))
    parent = _load_source(store, run)
    items = (
        list(edits.items())
        if isinstance(edits, Mapping)
        else [(f"edit-{i + 1}", e) for i, e in enumerate(edits)]
    )
    if not items:
        raise ForkError("what_if needs at least one edit")
    tag = f"what-if:{parent.run_id}:{at}"
    rows: list[WhatIfRow] = []
    for label, edit in items:
        row = WhatIfRow(label=str(label), edit=edit)
        try:
            child = fork(parent, at=at, edit=edit, **fork_kwargs)
        except (ReplayError, ValueError, TypeError) as exc:
            row.error = f"{type(exc).__name__}: {exc}"
            rows.append(row)
            continue
        if tag not in child.tags:
            child.tags = store.tag_run(child.run_id, [tag])
        row.run = child
        row.passed = bool(check(child)) if check is not None else passed(child)
        rows.append(row)
    return WhatIfResult(parent=parent, at=at, rows=rows)


# --- lineage ---------------------------------------------------------------------------------


@dataclass
class ForkNode:
    run_id: str
    name: str
    fork_step: int | None
    status: str
    outcome: str
    description: str | None
    children: list[ForkNode] = field(default_factory=list)

    def walk(self) -> Iterable[ForkNode]:
        yield self
        for c in self.children:
            yield from c.walk()

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "name": self.name,
            "fork_step": self.fork_step,
            "status": self.status,
            "outcome": self.outcome,
            "description": self.description,
            "children": [c.to_dict() for c in self.children],
        }


def lineage(
    run: Run | str = "last", *, store_dir: str | os.PathLike[str] | None = None
) -> ForkNode:
    """The fork tree that ``run`` belongs to, rooted at its oldest stored ancestor."""
    store = Store(store_dir)
    rid = run.run_id if isinstance(run, Run) else store.resolve_run_id(run)
    rows = {r["run_id"]: r for r in store.list_runs(limit=None)}
    if rid not in rows:
        rows[rid] = {"run_id": rid}
    seen = {rid}
    root = rid
    while True:
        parent = rows.get(root, {}).get("parent_run_id")
        if not parent or parent not in rows or parent in seen:
            break
        seen.add(parent)
        root = parent
    kids: dict[str, list[str]] = {}
    for r in sorted(rows.values(), key=lambda r: r["run_id"]):
        if r.get("parent_run_id"):
            kids.setdefault(r["parent_run_id"], []).append(r["run_id"])

    def node(run_id: str, depth: int = 0) -> ForkNode:
        r = rows.get(run_id, {})
        desc = None
        with contextlib.suppress(TypeError, ValueError, AttributeError):
            desc = json.loads(r.get("run_json") or "{}").get("patch_description")
        n = ForkNode(
            run_id=run_id,
            name=str(r.get("name") or ""),
            fork_step=r.get("fork_at"),
            status=str(r.get("status") or "?"),
            outcome=str(r.get("outcome") or "unknown"),
            description=desc,
        )
        if depth < 64:
            n.children = [node(c, depth + 1) for c in kids.get(run_id, []) if c != run_id]
        return n

    return node(root)


# --- diff against the parent ------------------------------------------------------------------


@dataclass
class ForkDiff:
    parent: Run
    child: Run
    diff: Any  # crashlab.compare.RunDiff
    regressions: list[str]
    improvements: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "parent": self.parent.run_id,
            "child": self.child.run_id,
            "fork_step": self.child.fork_step,
            "edit": self.child.patch_description,
            "outcome": {"parent": self.parent.outcome, "child": self.child.outcome},
            "passed": {"parent": passed(self.parent), "child": passed(self.child)},
            "regressions": self.regressions,
            "improvements": self.improvements,
            "diff": self.diff.to_dict(),
        }

    def markdown(self) -> str:
        from .diff_report import render_diff_markdown

        return render_diff_markdown(self.diff, self.parent, self.child)

    def html(self) -> str:
        from .diff_report import render_diff_html

        return render_diff_html(self.diff, self.parent, self.child)


def fork_diff(
    child: Run | str = "last",
    *,
    parent: Run | str | None = None,
    store_dir: str | os.PathLike[str] | None = None,
) -> ForkDiff:
    """Compare a fork with the run it was forked from (or ``parent``)."""
    from .compare import diff
    from .diff_report import improvements, regressions

    store = Store(store_dir)
    c = _load_source(store, child)
    if parent is None:
        if not c.forked_from:
            raise ForkError(f"run {c.run_id} is not a fork; pass parent=")
        parent = c.forked_from
    p = _load_source(store, parent)
    d = diff(p, c)
    return ForkDiff(
        parent=p,
        child=c,
        diff=d,
        regressions=regressions(d, p, c),
        improvements=improvements(d, p, c),
    )
