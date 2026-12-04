"""Record (and replay) LLM calls made through raw ``httpx`` clients.

``crashlab.wrap_httpx(client)`` patches ``client.send`` of an ``httpx.Client`` or
``httpx.AsyncClient`` so POSTs to known LLM endpoints are recorded as normal ``chat`` steps:
OpenAI-compatible ``/chat/completions`` and ``/responses`` (OpenAI, Groq, OpenRouter, vLLM,
Ollama ...), Anthropic ``/v1/messages`` and Gemini ``:generateContent`` /
``:streamGenerateContent``. Everything else passes through untouched. In replay mode the
recorded response is served from the cassette through the same client with no network call.

``httpx`` is never imported at module import time. Auth headers and URL query strings
(``?key=...``) are never recorded; only the JSON body is.
"""

from __future__ import annotations

import json
import re
import threading
from dataclasses import replace
from typing import Any
from urllib.parse import unquote

from ._chat import ChatAdapter, ChatCall, _apply_llm_fault
from .genai import GENAI

__all__ = ["wrap_httpx", "unwrap_httpx", "is_httpx_client", "patch_httpx", "unpatch_httpx"]

_MARK = "_crashlab_httpx"
_GEMINI_PATH = re.compile(r"/models/([^/:]+):(generateContent|streamGenerateContent)$")


class HTTPStatusError(Exception):
    """Recorded for an LLM call that answered with an HTTP error status (4xx / 5xx)."""

    def __init__(self, status_code: int, body: Any) -> None:
        super().__init__(f"HTTP {status_code}")
        self.status_code = status_code
        self.body = body


def is_httpx_client(obj: Any) -> bool:
    mro = type(obj).__mro__
    return any(
        c.__module__.split(".")[0] == "httpx" and c.__name__ in ("Client", "AsyncClient")
        for c in mro
    )


# --- route table -----------------------------------------------------------------------


def _route(path: str, body: Any) -> dict[str, Any] | None:
    """Return ``{"adapter", "kwargs", "stream", "gemini"}`` for an LLM request, else None."""
    if not isinstance(body, dict):
        return None
    clean = path.split("?", 1)[0].rstrip("/")
    m = _GEMINI_PATH.search(clean)
    if m and isinstance(body.get("contents"), list):
        config: dict[str, Any] = dict(body.get("generationConfig") or {})
        for key in ("systemInstruction", "tools", "toolConfig", "safetySettings"):
            if body.get(key) is not None:
                config[key] = body[key]
        sysi = config.get("systemInstruction")
        if isinstance(sysi, dict) and isinstance(sysi.get("parts"), list):
            config["systemInstruction"] = "\n\n".join(
                str(p["text"]) for p in sysi["parts"] if isinstance(p, dict) and p.get("text")
            )
        kwargs = {"model": unquote(m.group(1)), "contents": body["contents"], "config": config}
        return {
            "adapter": GENAI,
            "kwargs": kwargs,
            "stream": m.group(2) == "streamGenerateContent",
            "gemini": True,
        }
    from ..proxy import _route_for

    route = _route_for(clean)
    if route is None or "model" not in body or not ("messages" in body or "input" in body):
        return None
    adapter = ChatAdapter(
        provider=route["provider"],
        api=route["api"],
        normalize_request=route["normalize_request"],
        normalize_response=route["normalize_response"],
        new_assembler=route["assembler"],
    )
    return {
        "adapter": adapter,
        "kwargs": dict(body),
        "stream": body.get("stream") is True,
        "gemini": False,
        "route": route,
    }


# --- SSE / replay payloads -------------------------------------------------------------


def _events(body: bytes, gemini: bool) -> list[dict[str, Any]]:
    from ..proxy import _parse_sse

    text = body.lstrip()
    if gemini and text[:1] == b"[":  # streamGenerateContent without ?alt=sse: a JSON array
        try:
            arr = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return []
        return [e for e in arr if isinstance(e, dict)] if isinstance(arr, list) else []
    return _parse_sse(body.replace(b"\r\n", b"\n"))


def _camel_gemini(raw: dict[str, Any]) -> dict[str, Any]:
    """Recorded (possibly snake_case, stream-assembled) Gemini response -> REST JSON."""
    out: dict[str, Any] = {}
    for key, value in raw.items():
        if key in ("text", "function_calls"):
            continue  # computed SDK properties added by the normalizer
        out[
            {
                "usage_metadata": "usageMetadata",
                "model_version": "modelVersion",
                "response_id": "responseId",
                "prompt_feedback": "promptFeedback",
            }.get(key, key)
        ] = value
    cands = []
    for cand in out.get("candidates") or []:
        cand = dict(cand)
        if "finish_reason" in cand:
            cand["finishReason"] = cand.pop("finish_reason")
        content = dict(cand.get("content") or {})
        parts = []
        for part in content.get("parts") or []:
            part = dict(part)
            if "function_call" in part:
                part["functionCall"] = part.pop("function_call")
            parts.append(part)
        content["parts"] = parts
        cand["content"] = content
        cands.append(cand)
    if cands:
        out["candidates"] = cands
    usage = out.get("usageMetadata")
    if isinstance(usage, dict):
        out["usageMetadata"] = {
            {
                "prompt_token_count": "promptTokenCount",
                "candidates_token_count": "candidatesTokenCount",
                "total_token_count": "totalTokenCount",
            }.get(k, k): v
            for k, v in usage.items()
        }
    return out


def _replay_payload(info: dict[str, Any], raw: dict[str, Any], stream: bool) -> tuple[bytes, str]:
    if info["gemini"]:
        rest = _camel_gemini(raw)
        if stream:
            return b"data: " + json.dumps(rest).encode() + b"\r\n\r\n", "text/event-stream"
        return json.dumps(rest).encode(), "application/json"
    if stream:
        from ..proxy import _sse_from_raw

        return _sse_from_raw(info["route"], raw), "text/event-stream"
    return json.dumps(raw).encode(), "application/json"


def _assembled(info: dict[str, Any], body: bytes, streamed: bool) -> tuple[Any, Any]:
    """Return ``(assembler_or_None, dict_or_None)`` from a response body."""
    adapter: ChatAdapter = info["adapter"]
    if streamed:
        asm = adapter.new_assembler()
        for ev in _events(body, info["gemini"]):
            asm.add(ev)
        return asm, None
    try:
        obj = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None, None
    return None, obj if isinstance(obj, dict) else None


# --- shared record / replay steps ------------------------------------------------------


class _Pending:
    def __init__(self, info: dict[str, Any], call: ChatCall, request: Any) -> None:
        self.info, self.call, self.request = info, call, request


def _begin(request: Any, agent: str | None) -> _Pending | None:
    if request.method.upper() != "POST":
        return None
    try:
        raw = request.content
        body = json.loads(raw.decode("utf-8")) if raw else None
    except Exception:  # noqa: BLE001 - streaming upload / not JSON: not an LLM call we know
        return None
    info = _route(request.url.path, body)
    if info is None:
        return None
    if agent:
        info["adapter"] = replace(info["adapter"], agent=agent)
    call = ChatCall(info["adapter"], info["kwargs"], server=request.url.host, stream=info["stream"])
    return _Pending(info, call, request)


def _replayed(p: _Pending) -> Any:
    """An ``httpx.Response`` rebuilt from the cassette, or None when not replaying."""
    import httpx

    src = p.call.replay_source()
    if src is None:
        return None
    p.call.pending.finish_from(src)  # type: ignore[union-attr]
    raw = src.raw_response if isinstance(src.raw_response, dict) else {}
    status = src.attributes.get("crashlab.httpx.status")
    if src.error is not None and not isinstance(status, int):
        from ..replay import rebuild as R

        raise R.rebuild_exception(src.error)
    if isinstance(status, int) and status >= 400:
        return httpx.Response(status, json=raw, request=p.request)
    content, ctype = _replay_payload(p.info, raw, p.call.stream)
    return httpx.Response(200, content=content, headers={"content-type": ctype}, request=p.request)


def _finish_body(p: _Pending, status: int, body: bytes, *, complete: bool = True) -> None:
    call = p.call
    if not call.active:
        return
    if status >= 400:
        try:
            err = json.loads(body.decode("utf-8"))
        except Exception:  # noqa: BLE001
            err = body.decode("utf-8", "replace")[:2000]
        call.pending.fail(  # type: ignore[union-attr]
            HTTPStatusError(status, err),
            raw_response=err if isinstance(err, dict) else None,
            attributes={"crashlab.httpx.status": status},
        )
        return
    if call.stream:
        asm, _ = _assembled(p.info, body, True)
        call.finish_stream(asm, complete=complete)
        return
    _, obj = _assembled(p.info, body, False)
    if obj is None:
        call.pending.finish(None, raw_response=None)  # type: ignore[union-attr]
        return
    call.finish(obj)


class _SyncTee:
    def __init__(self, inner: Any, p: _Pending, status: int) -> None:
        self._inner, self._p, self._status, self._buf, self._done = inner, p, status, [], False

    def __iter__(self) -> Any:
        try:
            for chunk in self._inner:
                self._buf.append(chunk)
                yield chunk
        except BaseException as exc:  # noqa: BLE001
            self._finish(error=exc)
            raise
        self._finish()

    def _finish(self, error: BaseException | None = None) -> None:
        if self._done:
            return
        self._done = True
        if error is not None and self._p.call.active:
            self._p.call.fail(error)
        else:
            _finish_body(self._p, self._status, b"".join(self._buf), complete=error is None)

    def close(self) -> None:
        try:
            if hasattr(self._inner, "close"):
                self._inner.close()
        finally:
            self._finish_incomplete()

    def _finish_incomplete(self) -> None:
        if not self._done:
            self._done = True
            _finish_body(self._p, self._status, b"".join(self._buf), complete=False)


class _AsyncTee(_SyncTee):
    async def __aiter__(self) -> Any:  # type: ignore[override]
        try:
            async for chunk in self._inner:
                self._buf.append(chunk)
                yield chunk
        except BaseException as exc:  # noqa: BLE001
            self._finish(error=exc)
            raise
        self._finish()

    async def aclose(self) -> None:  # type: ignore[override]
        try:
            if hasattr(self._inner, "aclose"):
                await self._inner.aclose()
        finally:
            self._finish_incomplete()


def _after(p: _Pending, response: Any, *, is_async: bool) -> Any:
    status = response.status_code
    if hasattr(response, "_content"):  # already read (non-streaming send)
        _finish_body(p, status, response.content)
        return response
    # sent with stream=True: tee the body so the step finishes when the caller is done reading
    response.stream = (_AsyncTee if is_async else _SyncTee)(response.stream, p, status)
    return response


# --- wrapping ---------------------------------------------------------------------------


def wrap_httpx(client: Any, *, agent: str | None = None) -> Any:
    """Record LLM calls made through an ``httpx.Client`` / ``httpx.AsyncClient`` (in place).

    Returns ``client`` itself. Idempotent. See the module docstring for the endpoints.
    """
    if agent is not None and (not isinstance(agent, str) or not agent.strip()):
        raise ValueError("crashlab.wrap_httpx(): agent= must be a non-empty string")
    if not is_httpx_client(client):
        raise TypeError(
            f"crashlab.wrap_httpx(): expected an httpx.Client or httpx.AsyncClient, got "
            f"{type(client).__module__}.{type(client).__qualname__}"
        )
    existing = client.__dict__.get(_MARK)
    if existing is not None:
        if agent is not None and existing[1] != agent:
            unwrap_httpx(client)
        else:
            return client
    orig = client.send
    is_async = _is_async_client(client)

    if is_async:

        async def send(request: Any, *args: Any, **kwargs: Any) -> Any:
            p = _begin(request, agent)
            if p is None:
                return await orig(request, *args, **kwargs)
            src = _replayed(p)
            if src is not None:
                return src
            _apply_llm_fault(p.call)
            try:
                response = await orig(request, *args, **kwargs)
            except BaseException as exc:  # noqa: BLE001
                p.call.fail(exc)
                raise
            return _after(p, response, is_async=True)

    else:

        def send(request: Any, *args: Any, **kwargs: Any) -> Any:  # type: ignore[misc]
            p = _begin(request, agent)
            if p is None:
                return orig(request, *args, **kwargs)
            src = _replayed(p)
            if src is not None:
                return src
            _apply_llm_fault(p.call)
            try:
                response = orig(request, *args, **kwargs)
            except BaseException as exc:  # noqa: BLE001
                p.call.fail(exc)
                raise
            return _after(p, response, is_async=False)

    client.send = send
    client.__dict__[_MARK] = (orig, agent)
    return client


def _is_async_client(client: Any) -> bool:
    return any(
        c.__module__.split(".")[0] == "httpx" and c.__name__ == "AsyncClient"
        for c in type(client).__mro__
    )


def unwrap_httpx(client: Any) -> Any:
    """Undo :func:`wrap_httpx` on ``client`` (no-op if it was not wrapped)."""
    if client.__dict__.pop(_MARK, None) is not None:
        client.__dict__.pop("send", None)
    return client


# --- crashlab.instrument(httpx=True) ---------------------------------------------------

_lock = threading.RLock()
_count = 0
_origs: dict[Any, Any] = {}
_agents: list[str | None] = []


def patch_httpx(agent: str | None = None) -> bool:
    """Wrap every ``httpx.Client`` / ``AsyncClient`` constructed from now on (refcounted).

    Clients created inside the OpenAI / Anthropic SDKs are skipped (those SDKs are recorded
    by their own wrappers); plain ``httpx`` clients, and ``google-genai`` ones, are not.
    """
    global _count
    try:
        import httpx
    except ImportError:
        return False
    with _lock:
        _agents.append(agent)
        _count += 1
        if _count > 1:
            return True
        for cls in (httpx.Client, httpx.AsyncClient):
            orig = cls.__init__
            _origs[cls] = orig

            def make(orig: Any) -> Any:
                def __init__(self: Any, *a: Any, **kw: Any) -> None:
                    orig(self, *a, **kw)
                    mod = type(self).__module__.split(".")[0]
                    if mod not in ("openai", "anthropic"):
                        wrap_httpx(self, agent=_agents[-1] if _agents else None)

                __init__.__crashlab_httpx_init__ = True  # type: ignore[attr-defined]
                return __init__

            cls.__init__ = make(orig)  # type: ignore[method-assign]
    return True


def unpatch_httpx() -> None:
    global _count
    with _lock:
        if _count <= 0:
            return
        _count -= 1
        if _agents:
            _agents.pop()
        if _count == 0:
            for cls, orig in _origs.items():
                cls.__init__ = orig  # type: ignore[method-assign]
            _origs.clear()
