"""crashlab.integrations.openai_agents: duck-typed fakes only, no ``agents`` import."""

from __future__ import annotations

import asyncio
import sys
from typing import Any

import pytest

import crashlab
from crashlab.integrations import (
    openai_agents_processor,
    wrap_openai_agent,
    wrap_openai_runner,
)


def test_import_does_not_need_agents():
    import importlib

    before = "agents" in sys.modules
    import crashlab.integrations.openai_agents as mod

    importlib.reload(mod)
    if not before:
        assert "agents" not in sys.modules
    assert callable(mod.wrap_openai_agent)


# ---------------------------------------------------------------------------
# fakes shaped like openai-agents objects
# ---------------------------------------------------------------------------


class Obj:
    def __init__(self, **kw: Any) -> None:
        self.__dict__.update(kw)

    def model_dump(self) -> dict[str, Any]:
        return dict(self.__dict__)


class Usage:
    def __init__(self, i: int, o: int) -> None:
        self.input_tokens = i
        self.output_tokens = o
        self.total_tokens = i + o


class FakeModel:
    model = "fake-gpt"

    def __init__(self, outputs: list[Any], error: Exception | None = None) -> None:
        self.outputs = list(outputs)
        self.error = error

    async def get_response(self, system_instructions, input, *a, **k):
        if self.error is not None:
            raise self.error
        return Obj(output=self.outputs.pop(0), usage=Usage(3, 4))

    async def stream_response(self, system_instructions, input, *a, **k):
        out = self.outputs.pop(0)
        yield Obj(type="response.output_item.done", item=out[0])
        yield Obj(type="response.completed", response=Obj(output=out, usage=Usage(1, 2)))


class FakeTool:
    def __init__(self, name: str, fn: Any) -> None:
        self.name = name

        async def on_invoke_tool(ctx: Any, args: str) -> Any:
            import json

            return fn(**json.loads(args))

        self.on_invoke_tool = on_invoke_tool


class FakeAgent:
    def __init__(self, name: str, model: Any = None, tools: Any = None, handoffs: Any = None):
        self.name = name
        self.model = model
        self.tools = tools or []
        self.handoffs = handoffs or []


def fcall(name: str, args: str, cid: str = "c1") -> Obj:
    return Obj(type="function_call", name=name, arguments=args, call_id=cid)


def amsg(text: str) -> Obj:
    return Obj(type="message", role="assistant", content=[Obj(type="output_text", text=text)])


def _run_model(model: Any, system: str, items: Any) -> Any:
    return asyncio.run(model.get_response(system, items, None))


def test_wrap_agent_records_generation_with_tool_calls_and_tool_result():
    model = FakeModel(
        [[fcall("get_price", '{"item": "tea"}')], [amsg("tea is $3")]],
    )
    tool = FakeTool("get_price", lambda item: f"{item}: $3")
    agent = wrap_openai_agent(FakeAgent("Triage", model, [tool]))
    assert wrap_openai_agent(agent) is agent  # idempotent
    with crashlab.record("oai"):
        _run_model(model, "sell", [{"role": "user", "content": "price?"}])
        asyncio.run(tool.on_invoke_tool(None, '{"item": "tea"}'))
        _run_model(
            model,
            "sell",
            [
                {"role": "user", "content": "price?"},
                {"type": "function_call", "call_id": "c1", "name": "get_price", "arguments": "{}"},
                {"type": "function_call_output", "call_id": "c1", "output": "tea: $3"},
            ],
        )
    src = crashlab.load("last")
    assert [s.operation for s in src.steps] == ["chat", "execute_tool", "chat"]
    first = src.steps[0]
    assert first.name == "fake-gpt"
    assert first.request["system"] == "sell"
    assert first.request["messages"][0]["role"] == "user"
    assert first.response["tool_calls"][0]["name"] == "get_price"
    assert first.response["tool_calls"][0]["arguments"] == {"item": "tea"}
    assert first.response["finish_reason"] == "tool_calls"
    assert first.attributes["gen_ai.usage.input_tokens"] == 3
    assert first.agent == "Triage"
    t = src.steps[1]
    assert t.request["args"] == {"item": "tea"}
    assert t.result == "tea: $3"
    assert t.agent == "Triage"
    second = src.steps[2]
    assert second.request["messages"][-1]["role"] == "tool"
    assert second.response["messages"][0]["parts"][0]["content"] == "tea is $3"
    assert src.usage.input_tokens == 6


def test_wrap_agent_records_streamed_generation():
    model = FakeModel([[amsg("streamed")]])
    wrap_openai_agent(FakeAgent("S", model))

    async def consume() -> None:
        async for _ in model.stream_response(None, "hi"):
            pass

    with crashlab.record("stream"):
        asyncio.run(consume())
    src = crashlab.load("last")
    assert src.steps[0].operation == "chat"
    assert src.steps[0].response["messages"][0]["parts"][0]["content"] == "streamed"
    assert src.steps[0].attributes["gen_ai.usage.output_tokens"] == 2


def test_wrap_agent_records_model_and_tool_errors_as_failing_steps():
    model = FakeModel([], error=RuntimeError("provider down"))

    def boom(**kw: Any) -> Any:
        raise ValueError("kaboom")

    tool = FakeTool("boom", boom)
    wrap_openai_agent(FakeAgent("E", model, [tool]))
    with crashlab.record("errs"):
        with pytest.raises(RuntimeError):
            _run_model(model, None, "x")
        with pytest.raises(ValueError):
            asyncio.run(tool.on_invoke_tool(None, "{}"))
    src = crashlab.load("last")
    assert src.steps[0].operation == "chat" and src.steps[0].error is not None
    assert src.steps[1].operation == "execute_tool" and src.steps[1].error is not None
    assert src.steps[1].error.is_tool_error


def test_wrap_agent_outside_record_records_nothing_and_handoffs_wrapped():
    sub_model = FakeModel([[amsg("billing")]])
    sub = FakeAgent("Billing", sub_model)
    model = FakeModel([[amsg("x")]])
    wrap_openai_agent(FakeAgent("Triage", model, handoffs=[sub]))
    _run_model(model, None, "x")
    with crashlab.record("handoff-target"):
        _run_model(sub_model, None, "x")
    src = crashlab.load("last")
    assert len(src.steps) == 1
    assert src.steps[0].agent == "Billing"


def test_wrap_agent_does_not_duplicate_crashlab_tool():
    @crashlab.tool()
    def get_price(item: str) -> str:
        return item

    tool = FakeTool("get_price", lambda item: get_price(item=item))
    wrap_openai_agent(FakeAgent("T", None, [tool]))
    with crashlab.record("dup"):
        asyncio.run(tool.on_invoke_tool(None, '{"item": "tea"}'))
    src = crashlab.load("last")
    assert [s.operation for s in src.steps] == ["execute_tool"]


def test_wrap_agent_string_model_is_left_alone():
    agent = FakeAgent("T", "gpt-4o-mini")
    assert wrap_openai_agent(agent).model == "gpt-4o-mini"
    with pytest.raises(TypeError):
        wrap_openai_agent(None)


# ---------------------------------------------------------------------------
# tracing processor
# ---------------------------------------------------------------------------


class SpanData:
    def __init__(self, typ: str, **kw: Any) -> None:
        self.type = typ
        self.__dict__.update(kw)


class Span:
    def __init__(self, typ: str, span_id: str, error: Any = None, **kw: Any) -> None:
        self.span_id = span_id
        self.error = error
        self.span_data = SpanData(typ, **kw)


def _span(proc: Any, span: Span) -> None:
    proc.on_span_start(span)
    proc.on_span_end(span)


def test_processor_guardrail_trip_is_failing_step_and_pass_is_ok():
    proc = openai_agents_processor()
    assert type(proc).__name__ == "OpenAIAgentsAdapter"
    with crashlab.record("guard"):
        _span(proc, Span("agent", "a", name="G"))
        proc.on_span_start(Span("agent", "a", name="G"))
        _span(proc, Span("guardrail", "g0", name="polite", triggered=False))
        _span(proc, Span("guardrail", "g1", name="no_bad", triggered=True))
        proc.on_span_end(Span("agent", "a", name="G"))
    src = crashlab.load("last")
    ok = next(s for s in src.steps if s.name == "guardrail:polite")
    bad = next(s for s in src.steps if s.name == "guardrail:no_bad")
    assert ok.error is None
    assert bad.error is not None and "no_bad" in bad.error.message
    assert bad.attributes["crashlab.guardrail.triggered"] is True
    assert bad.agent == "G"


def test_processor_generation_tool_calls_and_response_span():
    proc = openai_agents_processor()
    with crashlab.record("gen"):
        _span(
            proc,
            Span(
                "generation",
                "g",
                model="gpt-x",
                input=[{"role": "user", "content": "price?"}],
                output=[
                    {
                        "choices": [
                            {
                                "message": {
                                    "role": "assistant",
                                    "tool_calls": [
                                        {
                                            "id": "c1",
                                            "function": {
                                                "name": "get_price",
                                                "arguments": '{"item": "tea"}',
                                            },
                                        }
                                    ],
                                }
                            }
                        ]
                    }
                ],
                usage={"input_tokens": 1, "output_tokens": 2},
            ),
        )
        _span(
            proc,
            Span(
                "response",
                "r",
                input=[{"role": "user", "content": "hi"}],
                response=Obj(
                    model="resp-model",
                    output=[Obj(type="function_call", name="lookup", arguments="{}", call_id="c2")],
                ),
                usage={"input_tokens": 5, "output_tokens": 6},
            ),
        )
        _span(proc, Span("handoff", "h", from_agent="Triage", to_agent="Billing"))
    src = crashlab.load("last")
    gen, resp, handoff = src.steps
    assert gen.response["tool_calls"][0]["name"] == "get_price"
    assert gen.response["finish_reason"] == "tool_calls"
    assert resp.name == "resp-model"
    assert resp.response["tool_calls"][0]["name"] == "lookup"
    assert resp.attributes["gen_ai.usage.input_tokens"] == 5
    assert handoff.attributes["crashlab.handoff.to"] == "Billing"


def test_processor_skips_generation_recorded_by_wrapped_model():
    proc = openai_agents_processor()
    model = FakeModel([[amsg("from wrapper")]])
    wrap_openai_agent(FakeAgent("T", model))

    async def go() -> None:
        proc.on_span_start(Span("generation", "g", model=None))
        await model.get_response(None, "hi")
        proc.on_span_end(Span("generation", "g", model=None))

    with crashlab.record("skip"):
        asyncio.run(go())
    src = crashlab.load("last")
    assert [s.operation for s in src.steps] == ["chat"]
    assert src.steps[0].response["messages"][0]["parts"][0]["content"] == "from wrapper"


def test_processor_skips_tool_recorded_by_wrapped_tool():
    proc = openai_agents_processor()
    tool = FakeTool("get_price", lambda item: "ok")
    wrap_openai_agent(FakeAgent("T", None, [tool]))

    async def go() -> None:
        proc.on_span_start(Span("function", "f", name="get_price"))
        await tool.on_invoke_tool(None, '{"item": "tea"}')
        proc.on_span_end(
            Span("function", "f", name="get_price", input='{"item": "tea"}', output="span")
        )

    with crashlab.record("skip-tool"):
        asyncio.run(go())
    src = crashlab.load("last")
    assert [s.operation for s in src.steps] == ["execute_tool"]
    assert src.steps[0].result == "ok"


# ---------------------------------------------------------------------------
# runner wrapper
# ---------------------------------------------------------------------------


class FakeRunner:
    def run_sync(self, agent: Any, inp: Any, **kw: Any) -> Any:
        _run_model(agent.model, None, inp)
        return Obj(final_output="done")

    async def run(self, agent: Any, inp: Any, **kw: Any) -> Any:
        await agent.model.get_response(None, inp)
        return Obj(final_output="async done")

    def run_streamed(self, agent: Any, inp: Any, **kw: Any) -> Any:
        model = agent.model

        class Result:
            final_output = "stream done"

            async def stream_events(self):
                async for _ in model.stream_response(None, inp):
                    yield Obj(type="raw")

        return Result()


def test_wrap_runner_records_runs():
    runner = wrap_openai_runner(FakeRunner(), trace=False)
    assert wrap_openai_runner(runner, trace=False) is runner
    model = FakeModel([[amsg("a")]])
    runner.run_sync(FakeAgent("R", model), "hi")
    src = crashlab.load("last")
    assert src.name == "R"
    assert src.output == "done"
    assert [s.operation for s in src.steps] == ["chat"]

    asyncio.run(runner.run(FakeAgent("R", FakeModel([[amsg("b")]])), "hi"))
    assert crashlab.load("last").output == "async done"

    async def consume() -> None:
        res = runner.run_streamed(FakeAgent("R", FakeModel([[amsg("c")]])), "hi")
        async for _ in res.stream_events():
            pass
        assert res.final_output == "stream done"

    asyncio.run(consume())
    src = crashlab.load("last")
    assert src.output == "stream done"
    assert [s.operation for s in src.steps] == ["chat"]
    assert src.status == "ok"


def test_wrap_runner_inside_existing_record_does_not_nest():
    runner = wrap_openai_runner(FakeRunner(), trace=False)
    with crashlab.record("outer"):
        runner.run_sync(FakeAgent("R", FakeModel([[amsg("a")]])), "hi")
    src = crashlab.load("last")
    assert src.name == "outer"
    assert len(src.steps) == 1
