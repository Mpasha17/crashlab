"""Strict replay and convenience wrappers for the LangChain / LangGraph adapter.

A callback cannot stop a model call, so on its own the callback handler only observes
calls: during replay the model would still be called for real. This module patches the
places LangChain actually calls the model or runs the tool, before that happens:

- BaseChatModel._generate_with_cache / _agenerate_with_cache (invoke / ainvoke)
- BaseChatModel._stream / _astream (stream / astream)
- BaseLLM._generate / _agenerate (non-chat LLMs)
- BaseTool._run / _arun

During replay, when the next recorded step is one the callback handler recorded
(crashlab.api == "langchain.callback"), the hook rebuilds the request exactly as the
handler would, matches it strictly against the cassette (DivergenceError on a
mismatch), records the step as served and returns the recorded output without calling
the model or tool. Steps recorded by crashlab.wrap() / @crashlab.tool are left to those
wrappers, which serve them as before.

The patches are inert outside a replaying / forking run. LangChain is imported only
when it is installed.
"""

from __future__ import annotations

import contextvars
import functools
from typing import Any

from ..capture._steps import begin_step
from ..context import current

_API = "langchain.callback"
_PATCHED: dict[tuple[type, str], Any] = {}
_STREAM_PATCHERS: dict[tuple[type, str], Any] = {}
_INSTRUMENTED: dict[str, Any] = {}

_CURRENT_LLM_RUN: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "crashlab_langchain_llm_run", default=None
)


def _lc() -> Any:
    from . import langchain

    return langchain


def note_llm_start(run_id: Any) -> None:
    _CURRENT_LLM_RUN.set(str(run_id))


def _handler_for(run_id: str | None) -> tuple[Any, dict[str, Any]] | None:
    if run_id is None:
        return None
    lc = _lc()
    handler = lc._PENDING_OWNERS.get(run_id)
    if handler is None:
        return None
    pending = handler._pending.get(run_id)
    if pending is None:
        return None
    return handler, pending


class _RecordedName:
    def __init__(self, name: str) -> None:
        self.llm_output = {"model_name": name}


def _llm_request(pending: dict[str, Any], response: Any = None) -> tuple[str, dict[str, Any]]:
    lc = _lc()
    inv = pending.get("invocation_params")
    model = lc._model_of(pending.get("serialized"), inv, response)
    if pending.get("messages") is not None:
        msgs = [lc._as_message(m) for m in pending["messages"]]
        system, messages = lc._split_system(msgs)
    else:
        system, messages = (
            None,
            [
                {"role": "user", "parts": [{"type": "text", "content": p}]}
                for p in pending.get("prompts") or []
            ],
        )
    request = {
        "system": system,
        "messages": messages,
        "tools": lc._tools(inv),
        "params": lc._params(inv, model),
    }
    return model, request


def _next_source(ctx: Any) -> Any:
    """The recorded step the next call should reproduce, or None when it runs live."""
    rp = getattr(ctx, "replayer", None)
    if rp is None:
        return None
    idx = ctx.steps_started
    at_step = getattr(rp, "at_step", None)
    if getattr(rp, "mode", "replay") == "fork" and at_step is not None and idx >= at_step:
        return None  # a fork runs live from its fork step on
    return rp.steps.get(idx)


def _ours(src: Any, operation: str) -> bool:
    return (
        src is not None
        and src.operation == operation
        and (src.attributes or {}).get("crashlab.api") == _API
    )


def _raise_recorded(src: Any) -> None:
    from ..replay.rebuild import rebuild_exception

    raise rebuild_exception(src.error)


def _serve_chat(run_id: str | None) -> tuple[bool, Any]:
    """(True, recorded step) when this model call was served from the cassette."""
    ctx = current()
    if ctx is None:
        return False, None
    src = _next_source(ctx)
    if not _ours(src, "chat"):
        return False, None
    found = _handler_for(run_id)
    if found is None:
        return False, None
    handler, pending = found
    if pending.get("kind") != "llm":
        return False, None
    model, request = _llm_request(pending)
    # the recorded model name can come from the response (llm_output.model_name)
    if src.name != model:
        alt, _ = _llm_request(pending, _RecordedName(src.name))
        if alt == src.name:
            model = alt
            request["params"] = {**request["params"], "model": model}
    attrs = handler._attrs(
        {
            "gen_ai.request.model": model,
            "gen_ai.provider.name": "langchain",
            "crashlab.api": _API,
        },
        pending,
    )
    step = begin_step("chat", model, request, attributes=attrs)
    if step is None:
        return False, None
    matched = step.replay_source()  # raises DivergenceError on a mismatch
    served = matched if matched is not None else src
    step.finish_from(served)
    _lc()._SERVED.add(str(run_id))
    return True, served


def _serve_tool(run_id: str | None) -> tuple[bool, Any]:
    ctx = current()
    if ctx is None:
        return False, None
    src = _next_source(ctx)
    if not _ours(src, "execute_tool"):
        return False, None
    found = _handler_for(run_id)
    if found is None:
        return False, None
    handler, pending = found
    if pending.get("kind") != "tool":
        return False, None
    name = pending.get("name") or "tool"
    args = pending.get("args") or {}
    attrs = handler._attrs(
        {"gen_ai.tool.name": name, "gen_ai.tool.type": "function", "crashlab.api": _API},
        pending,
    )
    step = begin_step(
        "execute_tool", name, {"args": args}, attributes=attrs,
        hash_input={"tool": name, "args": args},
    )  # fmt: skip
    if step is None:
        return False, None
    matched = step.replay_source()
    served = matched if matched is not None else src
    step.finish_from(served)
    _lc()._SERVED.add(str(run_id))
    return True, served


def _message_from(src: Any) -> Any:
    from langchain_core.messages import AIMessage

    resp = src.response or {}
    msgs = resp.get("messages") or []
    text = ""
    if msgs:
        parts = msgs[0].get("parts") or []
        text = "".join(
            str(p.get("content", "")) for p in parts if isinstance(p, dict) and "content" in p
        )
    tool_calls = []
    for i, call in enumerate(resp.get("tool_calls") or []):
        args = call.get("arguments")
        tool_calls.append(
            {
                "name": call.get("name"),
                "args": args if isinstance(args, dict) else {},
                "id": call.get("id") or f"call_{i}",
                "type": "tool_call",
            }
        )
    kwargs: dict[str, Any] = {"content": text}
    if tool_calls:
        kwargs["tool_calls"] = tool_calls
    usage = resp.get("usage")
    if isinstance(usage, dict):
        inp = usage.get("prompt_tokens", usage.get("input_tokens"))
        out = usage.get("completion_tokens", usage.get("output_tokens"))
        if isinstance(inp, int) and isinstance(out, int):
            kwargs["usage_metadata"] = {
                "input_tokens": inp,
                "output_tokens": out,
                "total_tokens": usage.get("total_tokens", inp + out),
            }
    return AIMessage(**kwargs)


def _chat_result(src: Any) -> Any:
    from langchain_core.outputs import ChatGeneration, ChatResult

    msg = _message_from(src)
    llm_output: dict[str, Any] = {}
    resp = src.response or {}
    if isinstance(resp.get("usage"), dict):
        llm_output["token_usage"] = resp["usage"]
    if resp.get("model"):
        llm_output["model_name"] = resp["model"]
    info = {"finish_reason": resp["finish_reason"]} if resp.get("finish_reason") else None
    return ChatResult(
        generations=[ChatGeneration(message=msg, generation_info=info)],
        llm_output=llm_output or None,
    )


def _llm_result_text(src: Any) -> str:
    resp = src.response or {}
    msgs = resp.get("messages") or []
    if not msgs:
        return ""
    return "".join(
        str(p.get("content", ""))
        for p in (msgs[0].get("parts") or [])
        if isinstance(p, dict) and "content" in p
    )


def _replaying() -> bool:
    ctx = current()
    return ctx is not None and getattr(ctx, "replayer", None) is not None


def _run_id_of(run_manager: Any) -> str | None:
    rid = getattr(run_manager, "run_id", None)
    if rid is not None:
        return str(rid)
    return _CURRENT_LLM_RUN.get()


def _tool_run_id(kwargs: dict[str, Any]) -> str | None:
    rm = kwargs.get("run_manager")
    rid = getattr(rm, "run_id", None)
    if rid is not None:
        return str(rid)
    # _run usually does not get the run manager: the tool call in progress is the most
    # recent pending tool start on a handler
    lc = _lc()
    for key, handler in reversed(list(lc._PENDING_OWNERS.items())):
        pending = handler._pending.get(key)
        if pending is not None and pending.get("kind") == "tool":
            return key
    return None


def _patch(cls: type, name: str, make: Any) -> None:
    orig = getattr(cls, name, None)
    if orig is None or (cls, name) in _PATCHED:
        return
    _PATCHED[(cls, name)] = orig
    setattr(cls, name, make(orig))


def _patch_streaming_subclasses(base: type) -> None:
    todo = list(base.__subclasses__())
    seen: set[type] = set()
    while todo:
        cls = todo.pop()
        if cls in seen:
            continue
        seen.add(cls)
        todo.extend(cls.__subclasses__())
        for name in ("_stream", "_astream"):
            if name in vars(cls) and (base, name) in _STREAM_PATCHERS:
                _patch(cls, name, _STREAM_PATCHERS[(base, name)])


_SUBCLASS_PATCHERS: list[tuple[type, str, Any]] = []


def _patch_other_subclasses() -> None:
    """Non-chat LLMs and custom tools implement generation / execution on subclasses."""
    for base, name, make in _SUBCLASS_PATCHERS:
        todo = [base]
        seen: set[type] = set()
        while todo:
            cls = todo.pop()
            if cls in seen:
                continue
            seen.add(cls)
            todo.extend(cls.__subclasses__())
            if name in vars(cls):
                _patch(cls, name, make)


def install_replay_hooks() -> bool:
    """Patch LangChain's model / tool call sites so replay can serve recorded outputs.

    Returns False when langchain_core is not installed. Idempotent.
    """
    try:
        from langchain_core.language_models.chat_models import BaseChatModel
        from langchain_core.tools.base import BaseTool
    except ImportError:
        return False
    if _PATCHED:
        _patch_streaming_subclasses(BaseChatModel)  # subclasses imported since last time
        _patch_other_subclasses()
        return True

    def gen(orig: Any) -> Any:
        @functools.wraps(orig)
        def wrapper(self: Any, messages: Any, *args: Any, **kwargs: Any) -> Any:
            if _replaying():
                rm = kwargs.get("run_manager")
                if rm is None and len(args) >= 2:
                    rm = args[1]
                served, src = _serve_chat(_run_id_of(rm))
                if served:
                    if src.error is not None:
                        _raise_recorded(src)
                    return _chat_result(src)
            return orig(self, messages, *args, **kwargs)

        return wrapper

    def agen(orig: Any) -> Any:
        @functools.wraps(orig)
        async def wrapper(self: Any, messages: Any, *args: Any, **kwargs: Any) -> Any:
            if _replaying():
                rm = kwargs.get("run_manager")
                if rm is None and len(args) >= 2:
                    rm = args[1]
                served, src = _serve_chat(_run_id_of(rm))
                if served:
                    if src.error is not None:
                        _raise_recorded(src)
                    return _chat_result(src)
            return await orig(self, messages, *args, **kwargs)

        return wrapper

    def _chunk(src: Any) -> Any:
        from langchain_core.messages import AIMessageChunk
        from langchain_core.outputs import ChatGenerationChunk

        msg = _message_from(src)
        return ChatGenerationChunk(
            message=AIMessageChunk(content=msg.content, tool_calls=msg.tool_calls)
        )

    def stream(orig: Any) -> Any:
        @functools.wraps(orig)
        def wrapper(self: Any, messages: Any, *args: Any, **kwargs: Any) -> Any:
            if _replaying():
                served, src = _serve_chat(_run_id_of(kwargs.get("run_manager")))
                if served:
                    if src.error is not None:
                        _raise_recorded(src)
                    yield _chunk(src)
                    return
            yield from orig(self, messages, *args, **kwargs)

        return wrapper

    def astream(orig: Any) -> Any:
        @functools.wraps(orig)
        async def wrapper(self: Any, messages: Any, *args: Any, **kwargs: Any) -> Any:
            if _replaying():
                served, src = _serve_chat(_run_id_of(kwargs.get("run_manager")))
                if served:
                    if src.error is not None:
                        _raise_recorded(src)
                    yield _chunk(src)
                    return
            async for chunk in orig(self, messages, *args, **kwargs):
                yield chunk

        return wrapper

    def llm_gen(orig: Any) -> Any:
        @functools.wraps(orig)
        def wrapper(self: Any, prompts: Any, *args: Any, **kwargs: Any) -> Any:
            if _replaying():
                served, src = _serve_chat(_run_id_of(kwargs.get("run_manager")))
                if served:
                    if src.error is not None:
                        _raise_recorded(src)
                    from langchain_core.outputs import Generation, LLMResult

                    return LLMResult(generations=[[Generation(text=_llm_result_text(src))]])
            return orig(self, prompts, *args, **kwargs)

        return wrapper

    def allm_gen(orig: Any) -> Any:
        @functools.wraps(orig)
        async def wrapper(self: Any, prompts: Any, *args: Any, **kwargs: Any) -> Any:
            if _replaying():
                served, src = _serve_chat(_run_id_of(kwargs.get("run_manager")))
                if served:
                    if src.error is not None:
                        _raise_recorded(src)
                    from langchain_core.outputs import Generation, LLMResult

                    return LLMResult(generations=[[Generation(text=_llm_result_text(src))]])
            return await orig(self, prompts, *args, **kwargs)

        return wrapper

    def tool_run(orig: Any) -> Any:
        @functools.wraps(orig)
        def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
            if _replaying():
                served, src = _serve_tool(_tool_run_id(kwargs))
                if served:
                    if src.error is not None:
                        _raise_recorded(src)
                    return (src.response or {}).get("result")
            return orig(self, *args, **kwargs)

        return wrapper

    def atool_run(orig: Any) -> Any:
        @functools.wraps(orig)
        async def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
            if _replaying():
                served, src = _serve_tool(_tool_run_id(kwargs))
                if served:
                    if src.error is not None:
                        _raise_recorded(src)
                    return (src.response or {}).get("result")
            return await orig(self, *args, **kwargs)

        return wrapper

    _patch(BaseChatModel, "_generate_with_cache", gen)
    _patch(BaseChatModel, "_agenerate_with_cache", agen)
    # Not BaseChatModel._stream itself: LangChain decides whether a model streams with
    # `type(self)._stream == BaseChatModel._stream`. Patch the subclasses that stream.
    _STREAM_PATCHERS[(BaseChatModel, "_stream")] = stream
    _STREAM_PATCHERS[(BaseChatModel, "_astream")] = astream
    _patch_streaming_subclasses(BaseChatModel)
    try:
        from langchain_core.language_models.llms import BaseLLM

        _SUBCLASS_PATCHERS.append((BaseLLM, "_generate", llm_gen))
        _SUBCLASS_PATCHERS.append((BaseLLM, "_agenerate", allm_gen))
    except ImportError:
        pass
    _SUBCLASS_PATCHERS.append((BaseTool, "_run", tool_run))
    _SUBCLASS_PATCHERS.append((BaseTool, "_arun", atool_run))
    _patch_other_subclasses()
    return True


def uninstall_replay_hooks() -> None:
    for (cls, name), orig in list(_PATCHED.items()):
        setattr(cls, name, orig)
    _PATCHED.clear()
    _SUBCLASS_PATCHERS.clear()


# ---------------------------------------------------------------------------
# wrappers
# ---------------------------------------------------------------------------


def _is_handler(cb: Any) -> bool:
    return isinstance(cb, _lc().CrashlabCallbackHandler)


def with_handler(config: Any, handler: Any) -> dict[str, Any]:
    """A copy of config whose callbacks include handler (once)."""
    cfg = dict(config or {})
    cbs = cfg.get("callbacks")
    if cbs is None:
        cfg["callbacks"] = [handler]
    elif isinstance(cbs, list):
        if not any(_is_handler(c) for c in cbs):
            cfg["callbacks"] = [*cbs, handler]
    else:  # a callback manager
        handlers = list(getattr(cbs, "handlers", []) or [])
        if not any(_is_handler(h) for h in handlers):
            try:
                cbs = cbs.copy()
                cbs.add_handler(handler, True)
            except Exception:
                pass
        cfg["callbacks"] = cbs
    return cfg


class LangChainCrashlabWrapper:
    """A LangChain runnable / LangGraph with the crashlab callback attached.

    Returned by wrap_langgraph. invoke, ainvoke, stream, astream, batch, abatch,
    astream_events and astream_log add the handler to config["callbacks"]; every other
    attribute is forwarded.
    """

    _METHODS = (
        "invoke", "ainvoke", "stream", "astream", "batch", "abatch",
        "astream_events", "astream_log", "stream_events",
    )  # fmt: skip

    def __init__(self, inner: Any, handler: Any) -> None:
        object.__setattr__(self, "_crashlab_inner", inner)
        object.__setattr__(self, "_crashlab_handler", handler)
        install_replay_hooks()

    @property
    def crashlab_handler(self) -> Any:
        return self._crashlab_handler

    def __getattr__(self, name: str) -> Any:
        inner = object.__getattribute__(self, "_crashlab_inner")
        attr = getattr(inner, name)
        if name in LangChainCrashlabWrapper._METHODS and callable(attr):
            handler = object.__getattribute__(self, "_crashlab_handler")

            @functools.wraps(attr)
            def call(*args: Any, **kwargs: Any) -> Any:
                if "config" in kwargs:
                    kwargs["config"] = with_handler(kwargs["config"], handler)
                elif len(args) >= 2:
                    args = (args[0], with_handler(args[1], handler), *args[2:])
                else:
                    kwargs["config"] = with_handler(None, handler)
                return attr(*args, **kwargs)

            return call
        return attr

    def __setattr__(self, name: str, value: Any) -> None:
        setattr(object.__getattribute__(self, "_crashlab_inner"), name, value)

    def __repr__(self) -> str:
        inner = object.__getattribute__(self, "_crashlab_inner")
        return "LangChainCrashlabWrapper(" + repr(inner) + ")"


def wrap_langgraph(graph: Any, *, handler: Any = None) -> Any:
    """Attach a CrashlabCallbackHandler to a compiled LangGraph (or any LangChain
    runnable).

    invoke / ainvoke / stream / astream (and batch) pass the handler in
    config["callbacks"], keeping callbacks you pass yourself. Also installs the replay
    hooks, so crashlab.replay serves the recorded model and tool outputs.
    """
    if isinstance(graph, LangChainCrashlabWrapper):
        return graph
    install_replay_hooks()
    return LangChainCrashlabWrapper(graph, handler or _lc().CrashlabCallbackHandler())


wrap_langchain = wrap_langgraph


def instrument_langchain(*, handler: Any = None) -> Any:
    """Attach the crashlab callback to every LangChain / LangGraph call in this process.

    Uses LangChain's callback configure hook, so models, tools, chains and graphs are
    recorded without passing callbacks. Returns the handler. Undo with
    uninstrument_langchain.
    """
    from langchain_core.tracers.context import register_configure_hook

    lc = _lc()
    install_replay_hooks()
    if "var" not in _INSTRUMENTED:
        var: contextvars.ContextVar[Any] = contextvars.ContextVar(
            "crashlab_langchain", default=None
        )
        register_configure_hook(var, True, lc.CrashlabCallbackHandler)
        _INSTRUMENTED["var"] = var
    h = handler or _INSTRUMENTED.get("handler") or lc.CrashlabCallbackHandler()
    _INSTRUMENTED["handler"] = h
    _INSTRUMENTED["var"].set(h)
    return h


def uninstrument_langchain() -> None:
    """Stop attaching the crashlab callback globally (installed patches stay, inert)."""
    var = _INSTRUMENTED.get("var")
    if var is not None:
        var.set(None)


__all__ = [
    "LangChainCrashlabWrapper",
    "install_replay_hooks",
    "instrument_langchain",
    "uninstrument_langchain",
    "uninstall_replay_hooks",
    "wrap_langchain",
    "wrap_langgraph",
]
