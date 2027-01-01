"""LCS-aligned run diff: ``crashlab.diff_runs(a, b)`` / ``crashlab diff A B --align lcs``.

``crashlab.diff`` (see :mod:`crashlab.compare`) aligns steps by index, so one extra or
missing step early in a run makes every later step look different. :func:`diff_runs`
aligns the two step sequences with :class:`difflib.SequenceMatcher` on
``(operation, name)`` (chat steps match on the operation only, so a model swap shows up as
a changed step rather than a removed plus an added one). The result lists matched,
changed, added (only in B) and removed (only in A) steps, the first divergence, changed
tool arguments / results, changed model outputs as a compact truncated text diff, step
error changes and run status / outcome / error changes, plus summary counts.
"""

from __future__ import annotations

import difflib
import html
import json
from dataclasses import dataclass, field
from typing import Any, Literal

from .compare import semantic_request, semantic_response
from .models import Run, Step
from .replay.divergence import diff_values

AlignedKind = Literal["same", "changed", "added", "removed"]

_MAX_DIFF_LINES = 24
_MAX_DIFF_CHARS = 1600


def _canon(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)


def _align_key(step: Step) -> tuple[str, str]:
    # a chat step is named after its model; align chat calls by position/kind only
    if step.operation == "chat":
        return ("chat", "")
    return (step.operation, step.name)


def _text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return json.dumps(value, indent=1, sort_keys=True, ensure_ascii=False, default=str)


def model_output_text(step: Step) -> str:
    """Readable model output of a chat step: text plus requested tool calls."""
    resp = step.response or {}
    parts: list[str] = []
    for m in resp.get("messages") or []:
        if not isinstance(m, dict):
            parts.append(_text(m))
            continue
        if "parts" in m:
            for p in m.get("parts") or []:
                if isinstance(p, dict) and p.get("type") == "text" and p.get("content"):
                    parts.append(str(p["content"]))
        elif m.get("content") not in (None, ""):
            parts.append(_text(m["content"]))
    for c in resp.get("tool_calls") or []:
        if isinstance(c, dict):
            args = c.get("arguments")
            if not isinstance(args, str):
                args = json.dumps(args, sort_keys=True, ensure_ascii=False, default=str)
            parts.append(f"-> {c.get('name')}({args})")
    reason = resp.get("finish_reason")
    if reason not in (None, "stop"):
        parts.append(f"[finish_reason={reason}]")
    return "\n".join(parts)


def _truncate(text: str, max_lines: int = _MAX_DIFF_LINES, max_chars: int = _MAX_DIFF_CHARS) -> str:
    lines = text.splitlines()
    truncated = False
    if len(lines) > max_lines:
        lines, truncated = lines[:max_lines], True
    out = "\n".join(lines)
    if len(out) > max_chars:
        out, truncated = out[:max_chars].rstrip() + " ...", True
    return out + "\n... (truncated)" if truncated else out


def text_diff(a: str, b: str, *, label_a: str = "A", label_b: str = "B") -> str:
    """Compact unified diff of two texts, truncated."""
    lines = list(
        difflib.unified_diff(
            a.splitlines(), b.splitlines(), fromfile=label_a, tofile=label_b, lineterm="", n=1
        )
    )
    return _truncate("\n".join(lines))


def _err(step: Step | None) -> dict[str, Any] | None:
    if step is None or step.error is None:
        return None
    return {"type": step.error.type, "message": step.error.message}


def _run_err(run: Run) -> dict[str, Any] | None:
    if run.error is None:
        return None
    return {"type": run.error.type, "message": run.error.message}


def _step_brief(step: Step) -> dict[str, Any]:
    if step.operation == "execute_tool":
        body: dict[str, Any] = {"args": step.args, "result": step.result}
    elif step.operation == "chat":
        body = {"output": model_output_text(step)}
    else:
        body = {"request": step.request, "response": step.response}
    err = _err(step)
    if err:
        body["error"] = err
    return body


@dataclass
class AlignedStep:
    """One row of the alignment: a matched pair, or a step only in A / only in B."""

    kind: AlignedKind
    a: Step | None
    b: Step | None
    changes: list[str] = field(default_factory=list)  # e.g. args, result, output, error
    diffs: dict[str, str] = field(default_factory=dict)  # change -> compact text diff

    @property
    def a_idx(self) -> int | None:
        return self.a.idx if self.a is not None else None

    @property
    def b_idx(self) -> int | None:
        return self.b.idx if self.b is not None else None

    @property
    def step(self) -> Step:
        s = self.a if self.a is not None else self.b
        assert s is not None
        return s

    @property
    def same(self) -> bool:
        return self.kind == "same"

    def label(self) -> str:
        s = self.step
        if self.a is not None and self.b is not None and self.a.name != self.b.name:
            return f"{s.operation} {self.a.name} -> {self.b.name}"
        return f"{s.operation} {s.name}"

    def describe(self) -> str:
        if self.kind == "same":
            return "same"
        if self.kind == "added":
            return "added in B"
        if self.kind == "removed":
            return "removed from A"
        return "changed (" + ", ".join(self.changes) + ")"

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "kind": self.kind,
            "a_idx": self.a_idx,
            "b_idx": self.b_idx,
            "operation": self.step.operation,
            "name": self.step.name,
            "changes": list(self.changes),
        }
        if self.a is not None and self.b is not None and self.a.name != self.b.name:
            out["name_b"] = self.b.name
        if self.diffs:
            out["diffs"] = dict(self.diffs)
        ea, eb = _err(self.a), _err(self.b)
        if self.kind != "same" and (ea or eb):
            out["error"] = {"a": ea, "b": eb}
        if self.kind == "added" and self.b is not None:
            out["b"] = _step_brief(self.b)
        if self.kind == "removed" and self.a is not None:
            out["a"] = _step_brief(self.a)
        return out


def compare_aligned(a: Step, b: Step) -> AlignedStep:
    """Compare two aligned steps (matched by the LCS alignment)."""
    changes: list[str] = []
    diffs: dict[str, str] = {}
    la, lb = f"A step {a.idx}", f"B step {b.idx}"
    if a.operation != b.operation or (a.name != b.name and a.operation != "chat"):
        changes.append("call")
    if a.operation == "chat" and b.operation == "chat" and a.name != b.name:
        changes.append("model")
        diffs["model"] = f"-{a.name}\n+{b.name}"
    if a.operation == "execute_tool" and b.operation == "execute_tool":
        args_a = semantic_request(a).get("args")
        args_b = semantic_request(b).get("args")
        if _canon(args_a) != _canon(args_b):
            changes.append("args")
            diffs["args"] = text_diff(_text(args_a), _text(args_b), label_a=la, label_b=lb)
        if _err(a) != _err(b):
            changes.append("error")
            diffs["error"] = text_diff(_text(_err(a)), _text(_err(b)), label_a=la, label_b=lb)
        elif _canon(a.result) != _canon(b.result):
            changes.append("result")
            diffs["result"] = text_diff(_text(a.result), _text(b.result), label_a=la, label_b=lb)
    else:
        req_a, req_b = semantic_request(a), semantic_request(b)
        if _canon(req_a) != _canon(req_b):
            changes.append("request")
            _, d = diff_values(req_a, req_b, fromfile=f"{la} request", tofile=f"{lb} request")
            diffs["request"] = _truncate(d)
        err_changed = _err(a) != _err(b)
        if err_changed:
            changes.append("error")
            diffs["error"] = text_diff(_text(_err(a)), _text(_err(b)), label_a=la, label_b=lb)
        res_a, res_b = semantic_response(a), semantic_response(b)
        if _canon(res_a) != _canon(res_b):
            if a.operation == "chat" and b.operation == "chat":
                out_a, out_b = model_output_text(a), model_output_text(b)
                if out_a != out_b:
                    changes.append("output")
                    diffs["output"] = text_diff(out_a, out_b, label_a=la, label_b=lb)
                elif not err_changed:
                    changes.append("output")
                    _, d = diff_values(res_a, res_b, fromfile=la, tofile=lb)
                    diffs["output"] = _truncate(d)
            elif not err_changed:
                changes.append("response")
                _, d = diff_values(res_a, res_b, fromfile=la, tofile=lb)
                diffs["response"] = _truncate(d)
    return AlignedStep("changed" if changes else "same", a, b, changes, diffs)


def align_steps(a: list[Step], b: list[Step]) -> list[AlignedStep]:
    """Align two step lists with difflib (LCS) on (operation, name)."""
    ka = [_align_key(s) for s in a]
    kb = [_align_key(s) for s in b]
    rows: list[AlignedStep] = []
    matcher = difflib.SequenceMatcher(None, ka, kb, autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            rows.extend(compare_aligned(a[i1 + k], b[j1 + k]) for k in range(i2 - i1))
        elif tag == "replace":
            n = min(i2 - i1, j2 - j1)
            rows.extend(compare_aligned(a[i1 + k], b[j1 + k]) for k in range(n))
            rows.extend(AlignedStep("removed", s, None) for s in a[i1 + n : i2])
            rows.extend(AlignedStep("added", None, s) for s in b[j1 + n : j2])
        elif tag == "delete":
            rows.extend(AlignedStep("removed", s, None) for s in a[i1:i2])
        else:  # insert
            rows.extend(AlignedStep("added", None, s) for s in b[j1:j2])
    return rows


@dataclass
class AlignedRunDiff:
    """Result of :func:`diff_runs`."""

    a: Run
    b: Run
    steps: list[AlignedStep]

    @property
    def counts(self) -> dict[str, int]:
        c = {"same": 0, "changed": 0, "added": 0, "removed": 0}
        for s in self.steps:
            c[s.kind] += 1
        c["a_steps"] = len(self.a.steps)
        c["b_steps"] = len(self.b.steps)
        return c

    @property
    def run_changes(self) -> dict[str, Any]:
        a, b = self.a, self.b
        return {
            "status": [a.status, b.status],
            "outcome": [a.outcome, b.outcome],
            "error": [_run_err(a), _run_err(b)],
            "output": [a.output, b.output],
            "status_changed": a.status != b.status,
            "outcome_changed": a.outcome != b.outcome,
            "error_changed": _run_err(a) != _run_err(b),
            "output_changed": _canon(a.output) != _canon(b.output),
        }

    @property
    def first_divergence(self) -> AlignedStep | None:
        return next((s for s in self.steps if not s.same), None)

    @property
    def identical(self) -> bool:
        rc = self.run_changes
        return self.first_divergence is None and not (
            rc["status_changed"] or rc["outcome_changed"] or rc["error_changed"]
        )

    def first_divergence_dict(self) -> dict[str, Any] | None:
        fd = self.first_divergence
        if fd is None:
            return None
        return {
            "position": self.steps.index(fd),
            **fd.to_dict(),
            "description": fd.describe(),
        }

    def summary(self) -> str:
        c = self.counts
        counts = (
            f"{c['same']} same, {c['changed']} changed, {c['added']} added, {c['removed']} removed"
        )
        fd = self.first_divergence
        rc = self.run_changes
        run_changed = rc["status_changed"] or rc["outcome_changed"] or rc["error_changed"]
        if fd is None:
            extra = "; run status/outcome/error changed" if run_changed else ""
            return f"all {len(self.steps)} aligned steps are the same ({counts}){extra}"
        where = []
        if fd.a_idx is not None:
            where.append(f"A step {fd.a_idx}")
        if fd.b_idx is not None:
            where.append(f"B step {fd.b_idx}")
        return f"first divergence at {' / '.join(where)}: {fd.label()} {fd.describe()}; {counts}"

    def to_dict(self) -> dict[str, Any]:
        """Machine-readable result (what ``crashlab diff --align lcs --json`` prints)."""
        return {
            "a": self.a.run_id,
            "b": self.b.run_id,
            "alignment": "lcs",
            "identical": self.identical,
            "first_divergence": self.first_divergence_dict(),
            "counts": self.counts,
            "run": self.run_changes,
            "summary": self.summary(),
            "steps": [s.to_dict() for s in self.steps],
        }


def _as_run(value: Run | str) -> Run:
    if isinstance(value, Run):
        return value
    from .store import load

    return load(value)


def diff_runs(a: Run | str, b: Run | str) -> AlignedRunDiff:
    """Compare two runs step by step with an LCS alignment on step kind and name.

    ``a`` and ``b`` are :class:`~crashlab.models.Run` objects or run ids / prefixes /
    ``"last"``. Returns an :class:`AlignedRunDiff`.
    """
    ra, rb = _as_run(a), _as_run(b)
    return AlignedRunDiff(ra, rb, align_steps(ra.steps, rb.steps))


# --- HTML ---------------------------------------------------------------------------------

_HTML_CSS = """
body{font-family:system-ui,sans-serif;margin:24px;color:#1f2328;background:#fff}
table{border-collapse:collapse;width:100%;margin:12px 0}
th,td{border:1px solid #d0d7de;padding:4px 8px;text-align:left;vertical-align:top;
font-size:13px}
th{background:#f6f8fa}
td.idx{text-align:right;color:#57606a;white-space:nowrap}
tr.same td.k{color:#1a7f37}tr.changed td.k{color:#9a6700}
tr.added td.k{color:#8250df}tr.removed td.k{color:#cf222e}
pre{background:#f6f8fa;border:1px solid #d0d7de;padding:8px;overflow:auto;font-size:12px}
.muted{color:#57606a}
"""


def _cell(step: Step | None) -> str:
    if step is None:
        return ""
    if step.operation == "execute_tool":
        body = f"{_text(step.args)} -> {_text(step.result) if step.response else ''}"
    elif step.operation == "chat":
        body = model_output_text(step)
    else:
        body = _text(step.response)
    if step.error:
        body += f" [{step.error.type.rsplit('.', 1)[-1]}: {step.error.message}]"
    if len(body) > 300:
        body = body[:300] + " ..."
    return html.escape(f"{step.operation} {step.name}: {body}")


def render_aligned_html(d: AlignedRunDiff) -> str:
    """Self-contained HTML report of an LCS-aligned diff."""
    e = html.escape
    rc = d.run_changes
    rows = []
    for s in d.steps:
        ai = "" if s.a_idx is None else s.a_idx
        bi = "" if s.b_idx is None else s.b_idx
        rows.append(
            f'<tr class="{s.kind}"><td class="idx">{ai}</td><td class="idx">{bi}</td>'
            f"<td>{_cell(s.a)}</td><td>{_cell(s.b)}</td>"
            f'<td class="k">{e(s.describe())}</td></tr>'
        )
    details = []
    for s in d.steps:
        if s.kind == "changed" and s.diffs:
            body = "\n\n".join(f"[{k}]\n{v}" for k, v in s.diffs.items())
            details.append(
                f"<h3>A step {s.a_idx} / B step {s.b_idx}: {e(s.label())}</h3><pre>{e(body)}</pre>"
            )
    fd = d.first_divergence_dict()
    if fd:
        first = f"A step {fd['a_idx']} / B step {fd['b_idx']}: {e(fd['description'])}"
    else:
        first = "none (all aligned steps are the same)"
    err = [v["type"] if v else "-" for v in rc["error"]]
    return f"""<!doctype html>
<html><head><meta charset="utf-8">
<title>crashlab diff {e(d.a.run_id)} vs {e(d.b.run_id)}</title>
<style>{_HTML_CSS}</style></head><body>
<h1>crashlab diff (LCS aligned)</h1>
<p>A <code>{e(d.a.run_id)}</code> ({e(d.a.name)}) vs B <code>{e(d.b.run_id)}</code>
({e(d.b.name)})</p>
<p><b>First divergence:</b> {first}</p>
<p><b>Summary:</b> {e(d.summary())}</p>
<table><tr><th></th><th>A</th><th>B</th></tr>
<tr><td>status</td><td>{e(rc["status"][0])}</td><td>{e(rc["status"][1])}</td></tr>
<tr><td>outcome</td><td>{e(rc["outcome"][0])}</td><td>{e(rc["outcome"][1])}</td></tr>
<tr><td>error</td><td>{e(err[0])}</td><td>{e(err[1])}</td></tr>
<tr><td>steps</td><td>{len(d.a.steps)}</td><td>{len(d.b.steps)}</td></tr></table>
<table><tr><th>A #</th><th>B #</th><th>A</th><th>B</th><th>change</th></tr>
{"".join(rows)}
</table>
{"".join(details)}
<p class="muted">Generated by crashlab diff --align lcs --html</p>
</body></html>
"""


__all__ = [
    "AlignedRunDiff",
    "AlignedStep",
    "align_steps",
    "compare_aligned",
    "diff_runs",
    "model_output_text",
    "render_aligned_html",
    "text_diff",
]
