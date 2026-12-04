"""Raw ``httpx`` capture: ``crashlab.wrap_httpx`` / ``instrument(httpx=True)``."""

from __future__ import annotations

import json
import sys

import pytest

import crashlab

httpx = pytest.importorskip("httpx")

OPENAI_OK = {
    "id": "chatcmpl-1",
    "object": "chat.completion",
    "model": "llama-3.1-8b",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "hello groq"},
            "finish_reason": "stop",
        }
    ],
    "usage": {"prompt_tokens": 12, "completion_tokens": 3, "total_tokens": 15},
}
GEMINI_OK = {
    "candidates": [
        {
            "content": {"role": "model", "parts": [{"text": "hi from gemini"}]},
            "finishReason": "STOP",
        }
    ],
    "usageMetadata": {"promptTokenCount": 7, "candidatesTokenCount": 4, "totalTokenCount": 11},
    "modelVersion": "gemini-2.5-flash",
}


def _sse(events: list[dict], done: bool = True) -> bytes:
    if not done:
        return b"".join(b"data: " + json.dumps(e).encode() + b"\r\n\r\n" for e in events)
    return (
        b"".join(b"data: " + json.dumps(e).encode() + b"\n\n" for e in events) + b"data: [DONE]\n\n"
    )


class Net:
    """MockTransport handler that counts calls (replay must make none)."""

    def __init__(self, handler) -> None:
        self.calls: list[httpx.Request] = []
        self.handler = handler

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.calls.append(request)
        return self.handler(request)


def _chat_handler(request: httpx.Request) -> httpx.Response:
    body = json.loads(request.content)
    if body.get("stream"):
        chunks = [
            {
                "id": "c1",
                "object": "chat.completion.chunk",
                "model": "m",
                "choices": [{"index": 0, "delta": {"role": "assistant", "content": "str"}}],
            },
            {
                "id": "c1",
                "object": "chat.completion.chunk",
                "model": "m",
                "choices": [{"index": 0, "delta": {"content": "eam"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
            },
        ]
        return httpx.Response(
            200, content=_sse(chunks), headers={"content-type": "text/event-stream"}
        )
    return httpx.Response(200, json=OPENAI_OK)


def test_httpx_not_imported_at_top_level():
    code = "import sys, crashlab; crashlab.wrap_httpx; assert 'httpx' not in sys.modules"
    import subprocess

    env = {"PYTHONPATH": "src", "PATH": ""}
    import os

    env = {**os.environ, "PYTHONPATH": "src"}
    subprocess.run([sys.executable, "-c", code], check=True, env=env)


def test_sync_record_then_strict_replay_without_network():
    net = Net(_chat_handler)
    client = crashlab.wrap_httpx(httpx.Client(transport=httpx.MockTransport(net)))
    assert crashlab.wrap_httpx(client) is client

    @crashlab.agent(name="raw-groq")
    def run(q: str = "hi") -> str:
        r = client.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": "Bearer sk-secret-123"},
            json={"model": "llama-3.1-8b", "messages": [{"role": "user", "content": q}]},
        )
        return r.json()["choices"][0]["message"]["content"]

    assert run() == "hello groq"
    rec = crashlab.load("last")
    step = rec.chat_steps()[0]
    assert step.name == "llama-3.1-8b"
    assert step.attributes["gen_ai.usage.input_tokens"] == 12
    assert step.attributes["server.address"] == "api.groq.com"
    assert "sk-secret-123" not in json.dumps(rec.model_dump(mode="json"), default=str)
    assert len(net.calls) == 1

    assert crashlab.replay(rec, fn=run).output == "hello groq"
    assert len(net.calls) == 1  # replay served from the cassette


def test_non_llm_requests_pass_through_unrecorded():
    net = Net(lambda r: httpx.Response(200, json={"ok": True}))
    client = crashlab.wrap_httpx(httpx.Client(transport=httpx.MockTransport(net)))
    with crashlab.record("plain"):
        client.post("https://example.com/messages", json={"text": "x"})
        client.get("https://example.com/v1/chat/completions")
    assert crashlab.load("last").chat_steps() == []


def test_http_error_recorded_and_replayed_as_status():
    net = Net(lambda r: httpx.Response(429, json={"error": {"message": "rate limit"}}))
    client = crashlab.wrap_httpx(httpx.Client(transport=httpx.MockTransport(net)))

    @crashlab.agent(name="raw-429")
    def run() -> int:
        return client.post(
            "https://api.groq.com/openai/v1/chat/completions",
            json={"model": "m", "messages": [{"role": "user", "content": "x"}]},
        ).status_code

    assert run() == 429
    rec = crashlab.load("last")
    assert rec.chat_steps()[0].error is not None
    assert rec.chat_steps()[0].error.status_code == 429
    assert crashlab.replay(rec, fn=run).output == 429
    assert len(net.calls) == 1


def test_sync_streaming_sse_record_and_replay():
    net = Net(_chat_handler)
    client = crashlab.wrap_httpx(httpx.Client(transport=httpx.MockTransport(net)))

    @crashlab.agent(name="raw-stream")
    def run() -> str:
        out = ""
        with client.stream(
            "POST",
            "https://api.groq.com/openai/v1/chat/completions",
            json={"model": "m", "stream": True, "messages": [{"role": "user", "content": "x"}]},
        ) as resp:
            for line in resp.iter_lines():
                if line.startswith("data:") and "[DONE]" not in line:
                    delta = json.loads(line[5:])["choices"][0]["delta"]
                    out += delta.get("content") or ""
        return out

    assert run() == "stream"
    step = crashlab.load("last").chat_steps()[0]
    assert step.attributes["crashlab.stream"] is True
    assert step.response["messages"][0]["parts"][0]["content"] == "stream"
    assert step.attributes["gen_ai.usage.output_tokens"] == 2
    assert crashlab.replay(crashlab.load("last"), fn=run).output == "stream"
    assert len(net.calls) == 1


def test_streamed_body_read_by_post():
    """``client.post`` with ``stream: true`` reads the whole SSE body up front."""
    net = Net(_chat_handler)
    client = crashlab.wrap_httpx(httpx.Client(transport=httpx.MockTransport(net)))
    with crashlab.record("post-stream"):
        r = client.post(
            "https://x.test/v1/chat/completions",
            json={"model": "m", "stream": True, "messages": [{"role": "user", "content": "x"}]},
        )
    assert "data:" in r.text
    step = crashlab.load("last").chat_steps()[0]
    assert step.response["messages"][0]["parts"][0]["content"] == "stream"


async def test_async_record_stream_and_replay():
    net = Net(_chat_handler)
    client = crashlab.wrap_httpx(httpx.AsyncClient(transport=httpx.MockTransport(net)))

    @crashlab.agent(name="raw-async")
    async def run() -> str:
        r = await client.post(
            "https://api.groq.com/openai/v1/chat/completions",
            json={"model": "m", "messages": [{"role": "user", "content": "x"}]},
        )
        text = r.json()["choices"][0]["message"]["content"]
        async with client.stream(
            "POST",
            "https://api.groq.com/openai/v1/chat/completions",
            json={"model": "m", "stream": True, "messages": [{"role": "user", "content": "y"}]},
        ) as resp:
            body = (await resp.aread()).decode()
        return text + "|" + str(body.count("data:"))

    first = await run()
    assert first == "hello groq|3"
    rec = crashlab.load("last")
    steps = rec.chat_steps()
    assert len(steps) == 2 and steps[1].attributes["crashlab.stream"] is True
    assert steps[1].response["messages"][0]["parts"][0]["content"] == "stream"
    assert len(net.calls) == 2


def test_async_replay_without_network():
    import asyncio

    net = Net(_chat_handler)
    client = crashlab.wrap_httpx(httpx.AsyncClient(transport=httpx.MockTransport(net)))

    @crashlab.agent(name="raw-async-r")
    async def run() -> str:
        r = await client.post(
            "https://api.groq.com/openai/v1/chat/completions",
            json={"model": "m", "messages": [{"role": "user", "content": "x"}]},
        )
        return r.json()["choices"][0]["message"]["content"]

    assert asyncio.run(run()) == "hello groq"
    out = crashlab.replay(crashlab.load("last"), fn=run).output
    assert out == "hello groq"
    assert len(net.calls) == 1


def _gemini_handler(request: httpx.Request) -> httpx.Response:
    if request.url.path.endswith(":streamGenerateContent"):
        events = [
            {"candidates": [{"content": {"role": "model", "parts": [{"text": "hel"}]}}]},
            {
                "candidates": [
                    {
                        "content": {"role": "model", "parts": [{"text": "lo"}]},
                        "finishReason": "STOP",
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 3,
                    "candidatesTokenCount": 2,
                    "totalTokenCount": 5,
                },
            },
        ]
        return httpx.Response(
            200, content=_sse(events, done=False), headers={"content-type": "text/event-stream"}
        )
    return httpx.Response(200, json=GEMINI_OK)


GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash"


def test_gemini_generate_content_record_and_replay():
    net = Net(_gemini_handler)
    client = crashlab.wrap_httpx(httpx.Client(transport=httpx.MockTransport(net)))

    @crashlab.agent(name="raw-gemini")
    def run() -> str:
        r = client.post(
            f"{GEMINI_URL}:generateContent?key=AIza-secret-key",
            json={
                "systemInstruction": {"parts": [{"text": "be brief"}]},
                "contents": [{"role": "user", "parts": [{"text": "hello"}]}],
                "generationConfig": {"temperature": 0.2},
            },
        )
        return r.json()["candidates"][0]["content"]["parts"][0]["text"]

    assert run() == "hi from gemini"
    rec = crashlab.load("last")
    step = rec.chat_steps()[0]
    assert step.name == "gemini-2.5-flash"
    assert step.request["system"] == "be brief"
    assert step.attributes["gen_ai.usage.input_tokens"] == 7
    assert step.attributes["gen_ai.request.temperature"] == 0.2
    assert "AIza-secret-key" not in json.dumps(rec.model_dump(mode="json"), default=str)
    assert crashlab.replay(rec, fn=run).output == "hi from gemini"
    assert len(net.calls) == 1


def test_gemini_stream_record_and_replay():
    net = Net(_gemini_handler)
    client = crashlab.wrap_httpx(httpx.Client(transport=httpx.MockTransport(net)))

    @crashlab.agent(name="raw-gemini-s")
    def run() -> str:
        text = ""
        with client.stream(
            "POST",
            f"{GEMINI_URL}:streamGenerateContent?alt=sse",
            json={"contents": [{"role": "user", "parts": [{"text": "hello"}]}]},
        ) as resp:
            for line in resp.iter_lines():
                if line.startswith("data:"):
                    ev = json.loads(line[5:])
                    text += ev["candidates"][0]["content"]["parts"][0]["text"]
        return text

    assert run() == "hello"
    step = crashlab.load("last").chat_steps()[0]
    assert step.attributes["crashlab.stream"] is True
    assert step.attributes["gen_ai.usage.output_tokens"] == 2
    assert crashlab.replay(crashlab.load("last"), fn=run).output == "hello"
    assert len(net.calls) == 1


def test_anthropic_messages_route():
    resp = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-x",
        "content": [{"type": "text", "text": "ant hi"}],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 4, "output_tokens": 2},
    }
    net = Net(lambda r: httpx.Response(200, json=resp))
    client = crashlab.wrap_httpx(httpx.Client(transport=httpx.MockTransport(net)))
    with crashlab.record("raw-ant"):
        client.post(
            "https://api.anthropic.com/v1/messages",
            json={
                "model": "claude-x",
                "max_tokens": 10,
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
    step = crashlab.load("last").chat_steps()[0]
    assert step.attributes["gen_ai.provider.name"] == "anthropic"
    assert step.attributes["gen_ai.usage.output_tokens"] == 2


def test_wrap_dispatches_httpx_and_agent_label_and_unwrap():
    from crashlab.capture.httpx_client import unwrap_httpx

    net = Net(_chat_handler)
    client = crashlab.wrap(httpx.Client(transport=httpx.MockTransport(net)), agent="planner")
    with crashlab.record("labelled"):
        client.post(
            "https://x.test/v1/chat/completions",
            json={"model": "m", "messages": [{"role": "user", "content": "x"}]},
        )
    assert crashlab.load("last").chat_steps()[0].attributes["gen_ai.agent.name"] == "planner"
    unwrap_httpx(client)
    with crashlab.record("unwrapped"):
        client.post(
            "https://x.test/v1/chat/completions",
            json={"model": "m", "messages": [{"role": "user", "content": "x"}]},
        )
    assert crashlab.load("last").chat_steps() == []


def test_wrap_httpx_rejects_non_clients():
    with pytest.raises(TypeError, match="httpx"):
        crashlab.wrap_httpx(object())


def test_instrument_httpx_patches_new_clients_and_restores():
    orig = httpx.Client.__init__
    net = Net(_chat_handler)
    with crashlab.instrument(["litellm"], httpx=True):
        client = httpx.Client(transport=httpx.MockTransport(net))
        with crashlab.record("auto-httpx"):
            client.post(
                "https://x.test/v1/chat/completions",
                json={"model": "m", "messages": [{"role": "user", "content": "x"}]},
            )
        assert len(crashlab.load("last").chat_steps()) == 1
    assert httpx.Client.__init__ is orig
    later = httpx.Client(transport=httpx.MockTransport(net))
    assert _MARK not in later.__dict__


_MARK = "_crashlab_httpx"
