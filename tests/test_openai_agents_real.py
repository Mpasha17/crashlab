"""OpenAI Agents SDK adapter against the real ``openai-agents`` package (fake model, no network).

Skipped when ``openai-agents`` is not installed (for example in the minimum-dependency CI job).
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest

agents = pytest.importorskip("agents")

import crashlab  # noqa: E402
from crashlab.integrations import openai_agents as oa  # noqa: E402
from crashlab.integrations import wrap_openai_agent, wrap_openai_runner  # noqa: E402


def _items():
    from openai.types.responses import (
        ResponseFunctionToolCall,
        ResponseOutputMessage,
        ResponseOutputText,
    )

    def fcall(name: str, args: dict[str, Any], cid: str) -> Any:
        return ResponseFunctionToolCall(
            type="function_call", name=name, arguments=json.dumps(args), call_id=cid
        )

    def amsg(text: str) -> Any:
        return ResponseOutputMessage(
            id="m_" + text[:4].replace(" ", "_"),
            type="message",
            role="assistant",
            status="completed",
            content=[ResponseOutputText(type="output_text", text=text, annotations=[])],
        )

    return fcall, amsg


class CannedModel(agents.Model):
    """Returns scripted outputs; emits generation spans like the SDK's own models do."""

    model = "canned-model"

    def __init__(self, script: list[Any]) -> None:
        self.script = list(script)

    def _response(self) -> Any:
        from agents.usage import Usage

        return agents.ModelResponse(
            output=self.script.pop(0),
            usage=Usage(requests=1, input_tokens=10, output_tokens=5, total_tokens=15),
            response_id=None,
        )

    async def get_response(self, *args: Any, **kwargs: Any) -> Any:
        from agents.tracing import generation_span

        with generation_span():
            return self._response()

    async def stream_response(self, *args: Any, **kwargs: Any) -> Any:
        from agents.tracing import generation_span
        from openai.types.responses import Response, ResponseCompletedEvent

        with generation_span():
            resp = self._response()
        response = Response(
            id="resp_1",
            created_at=0,
            model="canned-model",
            object="response",
            output=resp.output,
            parallel_tool_calls=True,
            tool_choice="auto",
            tools=[],
            usage={
                "input_tokens": 10,
                "output_tokens": 5,
                "total_tokens": 15,
                "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
                "output_tokens_details": {"reasoning_tokens": 0},
            },
        )
        yield ResponseCompletedEvent(
            type="response.completed", response=response, sequence_number=0
        )


def _handoff_script() -> list[Any]:
    fcall, amsg = _items()
    return [
        [fcall("transfer_to_billing", {}, "h1")],
        [fcall("get_price", {"item": "tea"}, "c1")],
        [amsg("tea is $3")],
    ]


def _build(script: list[Any], *, guard: bool = False) -> Any:
    from agents import Agent, GuardrailFunctionOutput, handoff, input_guardrail

    model = CannedModel(script)

    @agents.function_tool
    def get_price(item: str) -> str:
        """Return the price of an item."""
        return f"{item}: $3"

    billing = Agent(name="Billing", instructions="billing", model=model, tools=[get_price])
    triage = Agent(name="Triage", instructions="triage", model=model, handoffs=[handoff(billing)])
    if guard:

        @input_guardrail(name="no_secrets")
        def no_secrets(ctx: Any, agent: Any, inp: Any) -> Any:
            return GuardrailFunctionOutput(output_info={}, tripwire_triggered="secret" in str(inp))

        triage.input_guardrails = [no_secrets]
    return triage


@pytest.fixture
def runner():
    from agents import Runner

    saved = {k: Runner.__dict__.get(k) for k in ("run", "run_sync", "run_streamed")}
    mark = Runner.__dict__.get(oa._RUNNER_MARK)
    installed = dict(oa._installed)
    r = Runner()
    wrap_openai_runner(r)
    try:
        yield r
    finally:
        for k, v in saved.items():
            if v is None:
                if k in Runner.__dict__:
                    delattr(Runner, k)
            else:
                setattr(Runner, k, v)
        if mark is None and oa._RUNNER_MARK in Runner.__dict__:
            delattr(Runner, oa._RUNNER_MARK)
        oa._installed.clear()
        oa._installed.update(installed)


def _steps(src: Any) -> list[tuple[str, str, str | None]]:
    return [(s.operation, s.name, s.agent) for s in src.steps]


def _drive(runner: Any, method: str, agent: Any, text: str) -> Any:
    cfg = agents.RunConfig(tracing_disabled=False)
    if method == "sync":
        return runner.run_sync(agent, text, run_config=cfg).final_output
    if method == "run":
        return asyncio.run(runner.run(agent, text, run_config=cfg)).final_output

    async def go() -> Any:
        res = runner.run_streamed(agent, text, run_config=cfg)
        async for _ in res.stream_events():
            pass
        return res.final_output

    return asyncio.run(go())


EXPECTED = [
    ("chat", "canned-model", "Triage"),
    ("custom", "Triage -> Billing", "Triage"),
    ("invoke_agent", "Triage", "Triage"),
    ("chat", "canned-model", "Billing"),
    ("execute_tool", "get_price", "Billing"),
    ("chat", "canned-model", "Billing"),
    ("invoke_agent", "Billing", "Billing"),
]


@pytest.mark.parametrize("method", ["sync", "run", "streamed"])
def test_real_runner_records_handoff_tool_and_generations_once(runner, method):
    assert _drive(runner, method, _build(_handoff_script()), "price of tea?") == "tea is $3"
    src = crashlab.load("last")
    assert src.status == "ok"
    assert src.output == "tea is $3"
    assert _steps(src) == EXPECTED  # no generation or tool call recorded twice
    chats = [s for s in src.steps if s.operation == "chat"]
    assert all(s.attributes["gen_ai.usage.input_tokens"] == 10 for s in chats)
    assert [c["name"] for c in chats[0].response["tool_calls"]] == ["transfer_to_billing"]
    assert [c["name"] for c in chats[1].response["tool_calls"]] == ["get_price"]
    tool = next(s for s in src.steps if s.operation == "execute_tool")
    assert tool.request["args"] == {"item": "tea"}
    assert tool.result == "tea: $3"
    assert src.usage.input_tokens == 30

    run_id = src.run_id
    replayed = crashlab.replay(
        run_id, fn=lambda: _drive(runner, method, _build(_handoff_script()), "price of tea?")
    )
    assert replayed.status == "ok"


def test_real_input_guardrail_trip_is_failing_step(runner):
    _, amsg = _items()
    with pytest.raises(agents.InputGuardrailTripwireTriggered):
        runner.run_sync(_build([[amsg("hi")]], guard=True), "my secret")
    src = crashlab.load("last")
    assert src.status == "error"
    g = next(s for s in src.steps if s.name == "guardrail:no_secrets")
    assert g.error is not None
    assert g.agent == "Triage"


def test_real_shared_model_attributes_chats_after_handoff():
    agent = wrap_openai_agent(_build(_handoff_script()))
    with crashlab.record("shared-model"):
        from agents import Runner

        Runner.run_sync(agent, "price of tea?", run_config=agents.RunConfig(tracing_disabled=True))
    src = crashlab.load("last")
    assert [(s.operation, s.agent) for s in src.steps] == [
        ("chat", "Triage"),
        ("chat", "Billing"),
        ("execute_tool", "Billing"),
        ("chat", "Billing"),
    ]
