"""First-class adapter for the OpenAI Agents SDK (``openai-agents``).

Zero hard dependency: this module never imports ``agents`` (it only looks at
``sys.modules`` and at attributes of the objects it is handed), so
``import crashlab.integrations.openai_agents`` is safe in a core-only environment and
tests can drive every hook with plain fake objects.

- :func:`wrap_openai_agent` instruments an ``Agent`` in place: its ``model`` (when it is a
  model object) records every ``get_response`` / ``stream_response`` call as a ``chat``
  step with the model name, token usage and tool calls; its function tools record
  ``execute_tool`` steps with arguments and results; handoff targets are wrapped too.
- :func:`wrap_openai_runner` wraps ``Runner`` (the class or an instance) so ``run``,
  ``run_sync`` and ``run_streamed`` run inside :class:`crashlab.record`.
- :class:`OpenAIAgentsAdapter` / :func:`openai_agents_processor` is a tracing processor
  for ``agents.add_trace_processor``. It extends
  :class:`~crashlab.integrations.frameworks.OpenAIAgentsTracingProcessor` with guardrail
  spans (a tripped guardrail is a failing step), tool calls on generation spans and
  richer Responses API ``response`` spans. :func:`instrument_openai_agents` registers it.

None of these double-record: a chat or tool step that a wrapped client
(:func:`crashlab.wrap`), :func:`crashlab.instrument` or ``@crashlab.tool`` already
recorded while the call ran is not recorded a second time, and the processor skips
generations and tool calls that :func:`wrap_openai_agent` recorded itself.
"""

from __future__ import annotations

import contextvars
import functools
import inspect
import sys
import threading
from contextlib import suppress
from typing import Any

from ..capture._steps import begin_step
from ..capture.agent import record
from ..capture.normalize import to_jsonable, tool_call_part
from ..context import current, current_agent
from .frameworks import (
    OpenAIAgentsTracingProcessor,
    _agent_name,
    _as_args,
    _attr,
    _last_idx,
    _live_steps,
    _new_ops,
    _span_data,
    _span_type,
    _split_system,
    _usage_attrs,
    _usage_payload,
    _warn,
)

_API = "openai.agents"
_MODEL_MARK = "__crashlab_oai_model__"
_TOOL_MARK = "__crashlab_oai_tool__"
_RUNNER_MARK = "__crashlab_oai_runner__"

# Depth of model calls currently recorded by a wrapped model (same task / thread).
_model_depth: contextvars.ContextVar[int] = contextvars.ContextVar(
    "crashlab_oai_model_depth", default=0
)

# id(tool) / id(handoff) -> (object, agent name). Agents that share one model object
# share its wrapper, so the calling agent is recognised from the tools and handoffs the
# SDK passes to each model call (the same objects as on the agent).
_owners: dict[int, tuple[Any, str]] = {}


def _is_divergence(exc: BaseException) -> bool:
    """A strict-replay mismatch must reach the caller, not be swallowed or recorded."""
    return any(c.__name__ == "DivergenceError" for c in type(exc).__mro__)


def model_call_active() -> bool:
    """True while a model wrapped by :func:`wrap_openai_agent` is answering."""
    return _model_depth.get() > 0


# ---------------------------------------------------------------------------
# conversion helpers
# ---------------------------------------------------------------------------


def _dump(value: Any) -> Any:
    if isinstance(value, dict | list | str | int | float | bool) or value is None:
        return value
    dump = getattr(value, "model_dump", None)
    if callable(dump):
        with suppress(Exception):
            return dump()
    return to_jsonable(value)


def _get(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _content_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        out = []
        for part in content:
            if isinstance(part, str):
                out.append(part)
                continue
            text = _get(part, "text")
            if isinstance(text, str):
                out.append(text)
            elif _get(part, "refusal"):
                out.append(str(_get(part, "refusal")))
        return "".join(out)
    return str(content)


def _msg(role: str, text: str) -> dict[str, Any]:
    return {"role": role, "parts": [{"type": "text", "content": text}] if text else []}


def input_messages(system: Any, items: Any) -> list[dict[str, Any]]:
    """Responses-API / chat input items -> crashlab messages (system prompt first)."""
    out: list[dict[str, Any]] = []
    if isinstance(system, str) and system:
        out.append(_msg("system", system))
    if isinstance(items, str):
        out.append(_msg("user", items))
        return out
    pending: list[dict[str, Any]] = []

    def flush() -> None:
        if pending:
            out.append({"role": "assistant", "parts": list(pending)})
            pending.clear()

    for raw in items or []:
        item = _dump(raw)
        typ = _get(item, "type")
        role = _get(item, "role")
        if typ == "function_call":
            pending.append(
                tool_call_part(_get(item, "call_id"), _get(item, "name"), _get(item, "arguments"))
            )
            continue
        flush()
        if typ == "function_call_output":
            output = _get(item, "output")
            out.append(
                {
                    "role": "tool",
                    "parts": [
                        {
                            "type": "tool_call_response",
                            "id": _get(item, "call_id"),
                            "result": output if isinstance(output, str) else to_jsonable(output),
                        }
                    ],
                }
            )
        elif typ == "reasoning":
            continue
        elif role:
            role = {"developer": "system"}.get(str(role), str(role))
            if role == "tool":
                out.append(
                    {
                        "role": "tool",
                        "parts": [
                            {
                                "type": "tool_call_response",
                                "id": _get(item, "tool_call_id"),
                                "result": _content_text(_get(item, "content")),
                            }
                        ],
                    }
                )
                continue
            msg = _msg(role, _content_text(_get(item, "content")))
            for tc in _get(item, "tool_calls") or []:
                fn = _get(tc, "function") or {}
                msg["parts"].append(
                    tool_call_part(_get(tc, "id"), _get(fn, "name"), _get(fn, "arguments"))
                )
            out.append(msg)
        elif isinstance(item, str):
            out.append(_msg("user", item))
    flush()
    return out


def _call(call_id: Any, name: Any, arguments: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    part = tool_call_part(call_id, name, arguments)
    call = {
        "id": part["id"],
        "type": "function",
        "name": part["name"],
        "arguments": part["arguments"],
    }
    return part, call


def output_message(items: Any) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Model output items -> (assistant message, tool calls)."""
    parts: list[dict[str, Any]] = []
    calls: list[dict[str, Any]] = []
    if isinstance(items, str):
        return _msg("assistant", items), calls
    for raw in items or []:
        item = _dump(raw)
        typ = _get(item, "type")
        if typ == "function_call":
            part, call = _call(
                _get(item, "call_id") or _get(item, "id"),
                _get(item, "name"),
                _get(item, "arguments"),
            )
            parts.append(part)
            calls.append(call)
        elif typ == "message" or _get(item, "role") == "assistant":
            text = _content_text(_get(item, "content"))
            if text:
                parts.append({"type": "text", "content": text})
        elif typ == "reasoning":
            text = _content_text(_get(item, "summary"))
            if text:
                parts.insert(0, {"type": "reasoning", "content": text})
        elif isinstance(item, str):
            parts.append({"type": "text", "content": item})
    return {"role": "assistant", "parts": parts}, calls


def generation_tool_calls(output: Any) -> list[dict[str, Any]]:
    """Tool calls in a generation span's ``output`` (chat completion dumps or items)."""
    calls: list[dict[str, Any]] = []
    for raw in output if isinstance(output, list) else [output]:
        item = _dump(raw)
        if not isinstance(item, dict):
            continue
        if item.get("type") == "function_call":
            calls.append(
                _call(
                    item.get("call_id") or item.get("id"), item.get("name"), item.get("arguments")
                )[1]
            )
        for choice in item.get("choices") or []:
            message = (choice or {}).get("message") or {}
            for tc in message.get("tool_calls") or []:
                fn = tc.get("function") or {}
                calls.append(_call(tc.get("id"), fn.get("name"), fn.get("arguments"))[1])
        for tc in item.get("tool_calls") or []:
            fn = tc.get("function") or {}
            calls.append(_call(tc.get("id"), fn.get("name"), fn.get("arguments"))[1])
    return calls


def _model_name(model: Any, agent: Any = None) -> str:
    for cand in (
        getattr(model, "model", None),
        getattr(agent, "model", None) if agent is not None else None,
    ):
        if isinstance(cand, str) and cand.strip():
            return cand.strip()
    return (type(model).__name__ if model is not None else "") or "llm"


def _other_recorded(ctx: Any, last_idx: int, op: str, name: str | None = None) -> bool:
    """An ``op`` step recorded since ``last_idx`` by something other than this adapter."""
    return any(
        s.attributes.get("crashlab.api") != _API and (name is None or s.name == name)
        for s in _new_ops(ctx, last_idx, op)
    )


def _settings_params(model_settings: Any) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key in ("temperature", "top_p", "max_tokens", "tool_choice", "parallel_tool_calls"):
        value = getattr(model_settings, key, None)
        if value is not None and isinstance(value, str | int | float | bool):
            out[key] = value
    return out


def _record_chat(
    *,
    model: str,
    messages: list[dict[str, Any]],
    output: Any = None,
    usage: Any = None,
    error: BaseException | None = None,
    params: dict[str, Any] | None = None,
    agent: str | None = None,
) -> None:
    system, rest = _split_system(messages)
    request: dict[str, Any] = {"messages": rest, "params": {"model": model, **(params or {})}}
    if system:
        request["system"] = system
    attrs: dict[str, Any] = {
        "gen_ai.request.model": model,
        "crashlab.api": _API,
        **_usage_attrs(usage),
    }
    if agent and current_agent() is None:
        attrs["gen_ai.agent.name"] = agent
    step = begin_step(
        "chat",
        model,
        request,
        attributes=attrs,
        hash_input={"model": model, "messages": rest, "system": system},
    )
    if step is not None:
        step.replay_source()  # strict replay: must match the recording
    if step is None:
        return
    if error is not None:
        step.fail(error)
        return
    reply, calls = output_message(output)
    payload: dict[str, Any] = {
        "messages": [reply],
        "tool_calls": calls,
        "finish_reason": "tool_calls" if calls else "stop",
        "model": model,
    }
    usage_payload = _usage_payload(usage)
    if usage_payload:
        payload["usage"] = usage_payload
    step.finish(payload)


def _safe_chat(**kwargs: Any) -> None:
    try:
        _record_chat(**kwargs)
    except Exception as exc:  # recording must never break the agent
        if _is_divergence(exc):
            raise
        _warn("OpenAI Agents model wrapper", exc)


def _safe_tool(
    name: str,
    args_json: Any,
    *,
    result: Any = None,
    error: BaseException | None = None,
    agent: str | None = None,
) -> None:
    try:
        args = _as_args(args_json)
        attrs: dict[str, Any] = {
            "gen_ai.tool.name": name,
            "gen_ai.tool.type": "function",
            "crashlab.api": _API,
        }
        if agent and current_agent() is None:
            attrs["gen_ai.agent.name"] = agent
        step = begin_step(
            "execute_tool",
            name,
            {"args": args},
            attributes=attrs,
            hash_input={"tool": name, "args": args},
        )
        if step is not None:
            step.replay_source()  # strict replay: must match the recording
        if step is None:
            return
        if error is not None:
            step.fail(error, is_tool_error=True)
            return
        step.finish({"result": to_jsonable(result)})
    except Exception as exc:
        if _is_divergence(exc):
            raise
        _warn("OpenAI Agents tool wrapper", exc)


# ---------------------------------------------------------------------------
# model wrapper
# ---------------------------------------------------------------------------

_CALL_NAMES = ("system_instructions", "input", "model_settings")


def _bind(args: tuple[Any, ...], kwargs: dict[str, Any]) -> dict[str, Any]:
    bound = dict(zip(_CALL_NAMES, args, strict=False))
    bound.update({k: v for k, v in kwargs.items() if k in _CALL_NAMES})
    return bound


def _remember_owner(obj: Any, agent: str | None) -> None:
    if agent and obj is not None:
        if len(_owners) > 4096:
            _owners.clear()
        _owners[id(obj)] = (obj, agent)


def _calling_agent(tools: Any, handoffs: Any) -> str | None:
    """Agent that owns the tools / handoffs of a model call, if exactly one is known."""
    names: set[str] = set()
    for obj in [*(tools or []), *(handoffs or [])]:
        hit = _owners.get(id(obj))
        if hit is not None and hit[0] is obj:
            names.add(hit[1])
    return names.pop() if len(names) == 1 else None


def _call_lists(args: tuple[Any, ...], kwargs: dict[str, Any]) -> tuple[Any, Any]:
    tools = kwargs.get("tools", args[3] if len(args) > 3 else None)
    handoffs = kwargs.get("handoffs", args[5] if len(args) > 5 else None)
    return tools, handoffs


def _wrap_model(model: Any, agent_name: str | None, agent: Any = None) -> None:
    if model is None or isinstance(model, str) or getattr(model, _MODEL_MARK, False):
        return
    name = _model_name(model, agent)

    def chat_kwargs(call: dict[str, Any], who: str | None = None) -> dict[str, Any]:
        return {
            "model": name,
            "messages": input_messages(call.get("system_instructions"), call.get("input")),
            "params": _settings_params(call.get("model_settings")),
            "agent": who or agent_name,
        }

    orig_get = getattr(model, "get_response", None)
    if callable(orig_get):

        @functools.wraps(orig_get)
        async def get_response(*args: Any, **kwargs: Any) -> Any:
            ctx = current()
            if ctx is None:
                return await orig_get(*args, **kwargs)
            call = _bind(args, kwargs)
            who = _calling_agent(*_call_lists(args, kwargs))
            last_idx = _last_idx(ctx)
            token = _model_depth.set(_model_depth.get() + 1)
            try:
                try:
                    response = await orig_get(*args, **kwargs)
                except Exception as exc:
                    if _is_divergence(exc):
                        raise
                    if not _other_recorded(ctx, last_idx, "chat"):
                        _safe_chat(**chat_kwargs(call, who), error=exc)
                    raise
            finally:
                _model_depth.reset(token)
            if not _other_recorded(ctx, last_idx, "chat"):
                _safe_chat(
                    **chat_kwargs(call, who),
                    output=getattr(response, "output", None),
                    usage=getattr(response, "usage", None),
                )
            return response

        with suppress(Exception):
            model.get_response = get_response

    orig_stream = getattr(model, "stream_response", None)
    if callable(orig_stream):

        @functools.wraps(orig_stream)
        async def stream_response(*args: Any, **kwargs: Any) -> Any:
            ctx = current()
            if ctx is None:
                async for event in orig_stream(*args, **kwargs):
                    yield event
                return
            call = _bind(args, kwargs)
            who = _calling_agent(*_call_lists(args, kwargs))
            last_idx = _last_idx(ctx)
            final: Any = None
            items: list[Any] = []
            token = _model_depth.set(_model_depth.get() + 1)
            try:
                try:
                    async for event in orig_stream(*args, **kwargs):
                        etype = getattr(event, "type", None)
                        if etype == "response.completed":
                            final = getattr(event, "response", None)
                        elif etype == "response.output_item.done":
                            items.append(getattr(event, "item", None))
                        yield event
                except Exception as exc:
                    if _is_divergence(exc):
                        raise
                    if not _other_recorded(ctx, last_idx, "chat"):
                        _safe_chat(**chat_kwargs(call, who), error=exc)
                    raise
                if not _other_recorded(ctx, last_idx, "chat"):
                    output = getattr(final, "output", None) if final is not None else items
                    usage = getattr(final, "usage", None) if final is not None else None
                    _safe_chat(**chat_kwargs(call, who), output=output, usage=usage)
            finally:
                _model_depth.reset(token)

        with suppress(Exception):
            model.stream_response = stream_response

    with suppress(Exception):
        setattr(model, _MODEL_MARK, True)


# ---------------------------------------------------------------------------
# tool wrapper
# ---------------------------------------------------------------------------


def _wrap_tool(tool: Any, agent_name: str | None) -> None:
    """Record calls of a function tool.

    The SDK's ``on_invoke_tool`` catches tool exceptions and returns an error message to
    the model, so when it exposes the inner implementation (``_invoke_tool_impl``) that
    implementation is wrapped instead: it sees the exception before it is handled.
    """
    outer = getattr(tool, "on_invoke_tool", None)
    if not callable(outer):
        return
    inner = getattr(outer, "_invoke_tool_impl", None)
    target_is_inner = callable(inner)
    orig = inner if target_is_inner else outer
    if getattr(orig, _TOOL_MARK, False) or getattr(outer, _TOOL_MARK, False):
        return
    if not (
        inspect.iscoroutinefunction(orig)
        or inspect.iscoroutinefunction(getattr(orig, "__call__", None))  # noqa: B004
    ):
        return
    name = _agent_name(getattr(tool, "name", None)) or "tool"

    @functools.wraps(orig)
    async def invoke(ctx_arg: Any, args_json: Any, *rest: Any, **kwargs: Any) -> Any:
        ctx = current()
        if ctx is None:
            return await orig(ctx_arg, args_json, *rest, **kwargs)
        last_idx = _last_idx(ctx)
        try:
            result = await orig(ctx_arg, args_json, *rest, **kwargs)
        except Exception as exc:
            if _is_divergence(exc):
                raise
            if not _other_recorded(ctx, last_idx, "execute_tool", name):
                _safe_tool(name, args_json, error=exc, agent=agent_name)
            raise
        if not _other_recorded(ctx, last_idx, "execute_tool", name):
            _safe_tool(name, args_json, result=result, agent=agent_name)
        return result

    setattr(invoke, _TOOL_MARK, True)
    with suppress(Exception):
        if target_is_inner:
            outer._invoke_tool_impl = invoke
        else:
            tool.on_invoke_tool = invoke


# ---------------------------------------------------------------------------
# public API
# ---------------------------------------------------------------------------


def _is_agent(obj: Any) -> bool:
    return (
        obj is not None
        and hasattr(obj, "tools")
        and hasattr(obj, "name")
        and not hasattr(obj, "on_invoke_handoff")
    )


def wrap_openai_agent(agent: Any, *, name: str | None = None, _seen: set[int] | None = None) -> Any:
    """Instrument an OpenAI Agents SDK ``Agent`` in place and return it.

    - ``agent.model``, when it is a model object (not a model-name string), records each
      ``get_response`` / ``stream_response`` as a ``chat`` step: model, input messages,
      output, tool calls and token usage. A model error is a failing step.
    - each function tool in ``agent.tools`` records an ``execute_tool`` step with its
      arguments and result; a tool that raises is a failing tool step.
    - agents reachable through ``agent.handoffs`` are wrapped too, so steps after a
      handoff carry the next agent's ``gen_ai.agent.name``.

    Steps already recorded by ``crashlab.wrap`` / ``crashlab.instrument`` /
    ``@crashlab.tool`` are not recorded twice. Idempotent. Nothing is recorded unless a
    ``crashlab.record()`` run is active (see :func:`wrap_openai_runner`). Combine with
    :func:`instrument_openai_agents` to also record handoffs and guardrail trips, which
    only the SDK's tracing sees. ``agents`` is not imported.
    """
    if agent is None:
        raise TypeError("wrap_openai_agent(): agent is required")
    seen = _seen if _seen is not None else set()
    if id(agent) in seen:
        return agent
    seen.add(id(agent))
    label = _agent_name(getattr(agent, "name", None), name)
    model = getattr(agent, "model", None)
    if model is not None and not isinstance(model, str):
        _wrap_model(model, label, agent)
    for tool in getattr(agent, "tools", None) or []:
        if not getattr(tool, "_is_agent_tool", False):
            _remember_owner(tool, label)
            _wrap_tool(tool, label)
    for h in getattr(agent, "handoffs", None) or []:
        _remember_owner(h, label)
        if _is_agent(h):
            wrap_openai_agent(h, _seen=seen)
        else:
            _wrap_handoff(h, seen)
    return agent


def _wrap_handoff(h: Any, seen: set[int]) -> None:
    """A ``Handoff`` object hides its target agent; wrap the target when it resolves."""
    orig = getattr(h, "on_invoke_handoff", None)
    if not callable(orig) or getattr(orig, _TOOL_MARK, False):
        return
    if not inspect.iscoroutinefunction(orig):
        return

    @functools.wraps(orig)
    async def on_invoke_handoff(*args: Any, **kwargs: Any) -> Any:
        target = await orig(*args, **kwargs)
        with suppress(Exception):
            if _is_agent(target):
                wrap_openai_agent(target, _seen=set(seen))
        return target

    setattr(on_invoke_handoff, _TOOL_MARK, True)
    with suppress(Exception):
        h.on_invoke_handoff = on_invoke_handoff


class _ResponseView:
    """Fill a Responses API ``response`` span's model / output from ``span_data.response``."""

    def __init__(self, data: Any) -> None:
        self._data = data

    def __getattr__(self, key: str) -> Any:
        data = self._data
        value = data.get(key) if isinstance(data, dict) else getattr(data, key, None)
        if value is not None or key not in {"model", "output"}:
            return value
        response = _attr(data, "response")
        if response is None:
            return None
        if key == "model":
            return _attr(response, "model")
        output = _attr(response, "output")
        if isinstance(output, list):
            return [_dump(item) for item in output]
        return output


class OpenAIAgentsAdapter(OpenAIAgentsTracingProcessor):
    """Tracing processor for ``agents.add_trace_processor`` with guardrail support.

    Records what :class:`OpenAIAgentsTracingProcessor` records (agent, generation,
    function and handoff spans, attributed with ``gen_ai.agent.name``) plus:

    - ``guardrail`` spans: a tripped guardrail is a failing ``custom`` step named
      ``guardrail:<name>``; a guardrail that passed is an ordinary step.
    - tool calls requested by the model, on the generation ``chat`` step
      (``response.tool_calls``).
    - Responses API ``response`` spans: model and output read from ``span_data.response``.

    Generation spans are skipped while a model wrapped by :func:`wrap_openai_agent` is
    answering (that wrapper records the call with full input and output), and function
    spans are skipped when the tool wrapper already recorded the call.
    """

    def __init__(
        self,
        *,
        name: str | None = None,
        auto_record: bool = True,
        record_guardrails: bool = True,
    ) -> None:
        super().__init__(name=name, auto_record=auto_record)
        self.record_guardrails = record_guardrails
        self._wrapped_model_spans: set[str] = set()

    def on_span_start(self, span: Any) -> None:
        super().on_span_start(span)
        try:
            if _span_type(_span_data(span)) in {"generation", "response"} and model_call_active():
                with self._lock:
                    self._wrapped_model_spans.add(self._span_key(span))
        except Exception as exc:
            if _is_divergence(exc):
                raise
            _warn("OpenAI Agents adapter on_span_start", exc)

    def _on_span_end(self, span: Any) -> None:
        data = _span_data(span)
        typ = _span_type(data)
        key = self._span_key(span)
        with self._lock:
            wrapped = key in self._wrapped_model_spans
            self._wrapped_model_spans.discard(key)
        if typ in {"generation", "response"} and wrapped:
            with self._lock:
                self._pending.pop(key, None)
            return
        if typ == "guardrail":
            with self._lock:
                pending = self._pending.pop(key, None)
            try:
                if self.record_guardrails:
                    self._record_guardrail(span, data, pending)
            except Exception as exc:
                if _is_divergence(exc):
                    raise
                _warn("OpenAI Agents adapter guardrail", exc)
            return
        super()._on_span_end(span)

    def _record_guardrail(self, span: Any, data: Any, pending: dict[str, Any] | None) -> None:
        ctx = current()
        if ctx is None:
            return
        gname = _agent_name(_attr(data, "name")) or "guardrail"
        triggered = bool(_attr(data, "triggered", default=False))
        label = f"guardrail:{gname}"
        last_idx = pending["last_idx"] if pending is not None else _last_idx(ctx)
        if any(s.name == label and s.idx > last_idx for s in _live_steps(ctx)):
            return
        request = {"guardrail": gname}
        attrs: dict[str, Any] = {
            "crashlab.api": _API,
            "crashlab.guardrail.name": gname,
            "crashlab.guardrail.triggered": triggered,
        }
        scoped = current_agent()
        if scoped:
            attrs["gen_ai.agent.name"] = scoped
        step = begin_step("custom", label, request, attributes=attrs, hash_input=request)
        if step is not None:
            step.replay_source()  # strict replay: must match the recording
        if pending is not None:
            self._stamp(step, pending["started_at"], pending["t0"])
        if step is None:
            return
        exc = self._span_error(span)
        if triggered:
            step.fail(RuntimeError(f"guardrail {gname!r} triggered"))
            return
        if exc is not None:
            step.fail(exc)
            return
        step.finish({"result": {"guardrail": gname, "triggered": False}})

    def _record_function(
        self, span: Any, data: Any, last_idx: int, started_at: Any, t0: float | None
    ) -> None:
        ctx = current()
        if ctx is not None:
            fname = _agent_name(_attr(data, "name"), "tool") or "tool"
            if any(
                s.attributes.get("crashlab.api") == _API
                for s in _new_ops(ctx, last_idx, "execute_tool")
                if s.name == fname
            ):
                return
        super()._record_function(span, data, last_idx, started_at, t0)

    def _record_generation(
        self,
        span: Any,
        data: Any,
        typ: str,
        last_idx: int,
        started_at: Any,
        t0: float | None,
    ) -> None:
        ctx = current()
        if ctx is None:
            return
        if typ == "response":
            data = _ResponseView(data)
        super()._record_generation(span, data, typ, last_idx, started_at, t0)


def openai_agents_processor(
    *, name: str | None = None, auto_record: bool = True, record_guardrails: bool = True
) -> OpenAIAgentsAdapter:
    """Return an :class:`OpenAIAgentsAdapter` for ``agents.add_trace_processor(...)``."""
    return OpenAIAgentsAdapter(
        name=name, auto_record=auto_record, record_guardrails=record_guardrails
    )


_installed: dict[str, Any] = {}
_install_lock = threading.Lock()


def instrument_openai_agents(
    *, name: str | None = None, auto_record: bool = True
) -> OpenAIAgentsAdapter | None:
    """Register a crashlab tracing processor with the OpenAI Agents SDK.

    Calls ``agents.add_trace_processor`` once (later calls return the same processor).
    Returns ``None`` when the ``agents`` package is not installed. Records handoffs
    (``from -> to``, attributed to the agent that handed off), guardrail trips (failing
    steps) and, for agents whose model is a model-name string, LLM generations.
    """
    mod = sys.modules.get("agents")
    if mod is None:
        try:
            import agents as mod  # type: ignore[no-redef]
        except Exception:
            return None
    add = getattr(mod, "add_trace_processor", None)
    if not callable(add):
        tracing = sys.modules.get("agents.tracing") or getattr(mod, "tracing", None)
        add = getattr(tracing, "add_trace_processor", None)
    if not callable(add):
        return None
    with _install_lock:
        proc = _installed.get("processor")
        if proc is None:
            proc = openai_agents_processor(name=name, auto_record=auto_record)
            add(proc)
            _installed["processor"] = proc
    return proc


def _runner_input(args: tuple[Any, ...], kwargs: dict[str, Any]) -> dict[str, Any]:
    agent = args[0] if args else kwargs.get("starting_agent")
    inp = args[1] if len(args) > 1 else kwargs.get("input")
    return {
        "agent": _agent_name(getattr(agent, "name", None)),
        "input": to_jsonable(inp) if isinstance(inp, str | list | dict) else None,
    }


def _prepare_start(args: tuple[Any, ...], kwargs: dict[str, Any], wrap_agents: bool) -> None:
    if not wrap_agents:
        return
    agent = args[0] if args else kwargs.get("starting_agent")
    if agent is not None:
        with suppress(Exception):
            wrap_openai_agent(agent)
    model = getattr(kwargs.get("run_config"), "model", None)
    if model is not None and not isinstance(model, str):
        with suppress(Exception):
            _wrap_model(model, _agent_name(getattr(agent, "name", None)), agent)


def _set_output(run: Any, result: Any) -> None:
    with suppress(Exception):
        out = getattr(result, "final_output", None)
        if out is not None and run is not None and run.output is None:
            run.output = to_jsonable(out)


class _StreamProxy:
    """Keeps the crashlab record opened by ``run_streamed`` open until the stream ends."""

    def __init__(self, inner: Any, rec: Any) -> None:
        object.__setattr__(self, "_inner", inner)
        object.__setattr__(self, "_rec", rec)
        object.__setattr__(self, "_closed", False)

    def __getattr__(self, name: str) -> Any:
        return getattr(object.__getattribute__(self, "_inner"), name)

    def __setattr__(self, name: str, value: Any) -> None:
        setattr(object.__getattribute__(self, "_inner"), name, value)

    def _close(self, exc: BaseException | None = None) -> None:
        if object.__getattribute__(self, "_closed"):
            return
        object.__setattr__(self, "_closed", True)
        rec = object.__getattribute__(self, "_rec")
        inner = object.__getattribute__(self, "_inner")
        with suppress(Exception):
            if rec.ctx is not None and rec.ctx.run.output is None:
                out = getattr(inner, "final_output", None)
                if out is not None:
                    rec.ctx.run.output = to_jsonable(out)
        if exc is None or isinstance(exc, GeneratorExit):
            rec.__exit__(None, None, None)
        else:
            rec.__exit__(type(exc), exc, exc.__traceback__)

    async def stream_events(self) -> Any:
        inner = object.__getattribute__(self, "_inner")
        try:
            async for event in inner.stream_events():
                yield event
        except BaseException as exc:
            self._close(exc)
            raise
        self._close(None)

    def __del__(self) -> None:
        with suppress(Exception):
            self._close(None)


def wrap_openai_runner(
    runner: Any, *, name: str | None = None, wrap_agents: bool = True, trace: bool = True
) -> Any:
    """Wrap ``Runner`` (the class or an instance) so its runs are crashlab runs.

    ``run`` / ``run_sync`` execute inside ``crashlab.record(name)`` unless a run is
    already active; the run output is the result's ``final_output``, and an exception
    (for example a guardrail tripwire) marks the run as failed. ``run_streamed`` opens a
    record that closes when ``stream_events()`` finishes (or fails). With ``wrap_agents``
    (default) the starting agent is passed through :func:`wrap_openai_agent` first; with
    ``trace`` (default) :func:`instrument_openai_agents` registers the tracing processor.
    Returns the runner. Idempotent.
    """
    if runner is None:
        raise TypeError("wrap_openai_runner(): runner is required")
    if getattr(runner, _RUNNER_MARK, False):
        return runner
    if trace:
        instrument_openai_agents(name=name)

    def label_for(args: tuple[Any, ...], kwargs: dict[str, Any]) -> str:
        agent = args[0] if args else kwargs.get("starting_agent")
        return name or _agent_name(getattr(agent, "name", None)) or "openai-agents"

    orig_sync = getattr(runner, "run_sync", None)
    if callable(orig_sync):

        @functools.wraps(orig_sync)
        def run_sync(*args: Any, **kwargs: Any) -> Any:
            _prepare_start(args, kwargs, wrap_agents)
            if current() is not None:
                return orig_sync(*args, **kwargs)
            with record(label_for(args, kwargs), input=_runner_input(args, kwargs)) as run:
                result = orig_sync(*args, **kwargs)
                _set_output(run, result)
                return result

        with suppress(Exception):
            runner.run_sync = run_sync

    orig_run = getattr(runner, "run", None)
    if callable(orig_run) and inspect.iscoroutinefunction(orig_run):

        @functools.wraps(orig_run)
        async def run(*args: Any, **kwargs: Any) -> Any:
            _prepare_start(args, kwargs, wrap_agents)
            if current() is not None:
                return await orig_run(*args, **kwargs)
            with record(label_for(args, kwargs), input=_runner_input(args, kwargs)) as run_:
                result = await orig_run(*args, **kwargs)
                _set_output(run_, result)
                return result

        with suppress(Exception):
            runner.run = run

    orig_streamed = getattr(runner, "run_streamed", None)
    if callable(orig_streamed):

        @functools.wraps(orig_streamed)
        def run_streamed(*args: Any, **kwargs: Any) -> Any:
            _prepare_start(args, kwargs, wrap_agents)
            if current() is not None:
                return orig_streamed(*args, **kwargs)
            rec = record(label_for(args, kwargs), input=_runner_input(args, kwargs))
            rec.__enter__()
            try:
                result = orig_streamed(*args, **kwargs)
            except BaseException as exc:
                rec.__exit__(type(exc), exc, exc.__traceback__)
                raise
            return _StreamProxy(result, rec)

        with suppress(Exception):
            runner.run_streamed = run_streamed

    with suppress(Exception):
        setattr(runner, _RUNNER_MARK, True)
    return runner


__all__ = [
    "OpenAIAgentsAdapter",
    "instrument_openai_agents",
    "openai_agents_processor",
    "wrap_openai_agent",
    "wrap_openai_runner",
]
