"""LangChain / LangGraph adapter against the real langchain-core and langgraph.

Skipped when langchain-core (or langgraph) is not installed.
"""

from __future__ import annotations

import asyncio
from typing import Annotated, Any, TypedDict

import pytest

import crashlab

lc_messages = pytest.importorskip("langchain_core.messages")
fake = pytest.importorskip("langchain_core.language_models.fake_chat_models")
lc_tools = pytest.importorskip("langchain_core.tools")

from langchain_core.runnables import RunnableConfig  # noqa: E402

from crashlab.integrations import (  # noqa: E402
    crashlab_callback,
    instrument_langchain,
    wrap_langgraph,
)
from crashlab.integrations.langchain import CrashlabCallbackHandler  # noqa: E402
from crashlab.integrations.langchain_replay import uninstrument_langchain  # noqa: E402

TOOL_CALLS = {"n": 0}
MODEL_CALLS = {"n": 0}


@lc_tools.tool
def lookup(key: str) -> str:
    """Look a key up."""
    TOOL_CALLS["n"] += 1
    if key == "bad":
        raise ValueError("tool broke")
    return "v:" + key


class State(TypedDict):
    messages: Annotated[list, pytest.importorskip("langgraph.graph.message").add_messages]


def _graph(key: str = "a", reply: str = "done", asynchronous: bool = False) -> Any:
    graph_mod = pytest.importorskip("langgraph.graph")
    tool_node = pytest.importorskip("langgraph.prebuilt").ToolNode
    llm = fake.GenericFakeChatModel(
        messages=iter(
            [
                lc_messages.AIMessage(
                    content="",
                    tool_calls=[{"name": "lookup", "args": {"key": key}, "id": "c1"}],
                ),
                lc_messages.AIMessage(content=reply),
            ]
        )
    )

    def agent(state: State) -> dict:
        MODEL_CALLS["n"] += 1
        return {"messages": [llm.invoke(state["messages"])]}

    async def aagent(state: State, config: RunnableConfig) -> dict:
        # Forward the config explicitly: older LangGraph versions (used on Python 3.10)
        # do not propagate callbacks to calls inside async nodes.
        MODEL_CALLS["n"] += 1
        return {"messages": [await llm.ainvoke(state["messages"], config=config)]}

    def route(state: State) -> str:
        return "tools" if state["messages"][-1].tool_calls else graph_mod.END

    g = graph_mod.StateGraph(State)
    g.add_node("agent", aagent if asynchronous else agent)
    g.add_node("tools", tool_node([lookup], handle_tool_errors=False))
    g.add_edge(graph_mod.START, "agent")
    g.add_conditional_edges("agent", route)
    g.add_edge("tools", "agent")
    return g.compile()


def _reset() -> None:
    TOOL_CALLS["n"] = 0
    MODEL_CALLS["n"] = 0


def test_handler_is_a_real_callback_handler():
    from langchain_core.callbacks import BaseCallbackHandler

    assert isinstance(crashlab_callback(), BaseCallbackHandler)
    assert isinstance(crashlab_callback(), CrashlabCallbackHandler)


def test_wrap_langgraph_records_nodes_tools_and_nesting():
    _reset()
    app = wrap_langgraph(_graph())
    with crashlab.record("lg-real") as run:
        out = app.invoke({"messages": [("user", "hi")]})
        run.output = out["messages"][-1].content
    steps = crashlab.load(run.run_id).steps
    assert [s.operation for s in steps] == ["chat", "execute_tool", "chat"]
    assert [s.agent for s in steps] == ["agent", "tools", "agent"]
    assert steps[1].result == "v:a"
    assert steps[0].response["tool_calls"][0]["name"] == "lookup"
    for s in steps:
        assert s.attributes["crashlab.langchain.run_id"]
        assert s.attributes["crashlab.langchain.parent_run_id"]
    assert steps[0].attributes["crashlab.langchain.node"] == "agent"
    assert steps[1].attributes["crashlab.langchain.node"] == "tools"
    # the tool call is nested under the tools node, which is nested under the graph
    assert (
        steps[1].attributes["crashlab.langchain.parent_run_id"]
        != (steps[0].attributes["crashlab.langchain.parent_run_id"])
    )


def test_wrap_keeps_user_callbacks_and_positional_config():
    seen: list[str] = []
    from langchain_core.callbacks import BaseCallbackHandler

    class Mine(BaseCallbackHandler):
        def on_chat_model_start(self, *a: Any, **k: Any) -> None:
            seen.append("mine")

    app = wrap_langgraph(_graph())
    with crashlab.record("lg-cbs") as run:
        app.invoke({"messages": [("user", "hi")]}, {"callbacks": [Mine()]})
        run.output = "done"
    assert seen
    assert len(crashlab.load(run.run_id).steps) == 3


@crashlab.agent(name="lg-replay")
def _run_graph(q: str) -> str:
    app = wrap_langgraph(_graph())
    return app.invoke({"messages": [("user", q)]})["messages"][-1].content


def test_strict_replay_serves_recorded_outputs_without_calling_model_or_tool():
    _reset()
    assert _run_graph("hi") == "done"
    src = crashlab.load("last")
    _reset()
    replayed = crashlab.replay(src)
    assert replayed.status == "ok"
    assert [s.source for s in replayed.steps] == ["cassette"] * 3
    assert TOOL_CALLS["n"] == 0


def test_strict_replay_detects_a_changed_prompt():
    _run_graph("hi")
    src = crashlab.load("last")
    with pytest.raises(crashlab.DivergenceError):
        crashlab.replay(src, overrides={"q": "changed"})


def test_tool_error_is_recorded_and_replayed():
    def run(q: str) -> str:
        try:
            wrap_langgraph(_graph(key="bad")).invoke({"messages": [("user", q)]})
        except ValueError as exc:
            return f"ERR {exc}"
        return "no error"

    with crashlab.record("lg-err"):
        assert run("hi") == "ERR tool broke"
    src = crashlab.load("last")
    assert src.steps[1].error is not None and src.steps[1].error.is_tool_error

    def again() -> None:
        with crashlab.record("lg-err"):
            run("hi")

    replayed = crashlab.replay(src, fn=again)
    assert replayed.status == src.status
    assert replayed.steps[1].error is not None


def test_stream_and_async_paths_record_and_replay():
    pytest.importorskip("langgraph")

    async def arun(q: str) -> str:
        app = wrap_langgraph(_graph(asynchronous=True))
        return (await app.ainvoke({"messages": [("user", q)]}))["messages"][-1].content

    def run_async() -> None:
        with crashlab.record("lg-async") as run:
            run.output = asyncio.run(arun("hi"))

    run_async()
    src = crashlab.load("last")
    assert [s.agent for s in src.steps] == ["agent", "tools", "agent"]
    assert crashlab.replay(src, fn=run_async).status == "ok"

    def run_stream() -> None:
        with crashlab.record("lg-stream") as run:
            app = wrap_langgraph(_graph())
            chunks = list(app.stream({"messages": [("user", "hi")]}, stream_mode="values"))
            run.output = chunks[-1]["messages"][-1].content

    run_stream()
    src = crashlab.load("last")
    assert len(src.steps) == 3
    assert crashlab.replay(src, fn=run_stream).status == "ok"


def test_model_stream_is_recorded_and_replayed():
    def go() -> None:
        with crashlab.record("lc-stream") as run:
            llm = fake.FakeListChatModel(responses=["streamed answer"])
            run.output = "".join(
                c.content for c in llm.stream("hi", config={"callbacks": [crashlab_callback()]})
            )

    go()
    src = crashlab.load("last")
    assert src.steps[0].response["messages"][0]["parts"][0]["content"] == "streamed answer"
    assert crashlab.replay(src, fn=go).status == "ok"


def test_instrument_langchain_records_without_passing_callbacks():
    instrument_langchain()
    try:
        llm = fake.FakeListChatModel(responses=["hello"])
        with crashlab.record("lc-instr") as run:
            llm.invoke("hi")
            run.output = "hello"
        steps = crashlab.load(run.run_id).steps
        assert len(steps) == 1 and steps[0].attributes["crashlab.api"] == "langchain.callback"
    finally:
        uninstrument_langchain()
    with crashlab.record("lc-uninstr") as run:
        fake.FakeListChatModel(responses=["hello"]).invoke("hi")
    assert crashlab.load(run.run_id).steps == []


def test_chat_model_token_usage_is_recorded():
    handler = crashlab_callback()
    llm = fake.GenericFakeChatModel(
        messages=iter(
            [
                lc_messages.AIMessage(
                    content="ok",
                    usage_metadata={"input_tokens": 4, "output_tokens": 2, "total_tokens": 6},
                )
            ]
        )
    )
    with crashlab.record("lc-usage") as run:
        llm.invoke("hi", config={"callbacks": [handler]})
    step = crashlab.load(run.run_id).steps[0]
    assert step.response["messages"][0]["parts"][0]["content"] == "ok"
    assert step.attributes["gen_ai.usage.input_tokens"] == 4
    assert step.attributes["gen_ai.usage.output_tokens"] == 2
    assert step.attributes["crashlab.usage.total_tokens"] == 6
    assert step.response["usage"]["total_tokens"] == 6


def test_non_chat_llm_and_custom_tool_replay():
    from langchain_core.language_models.fake import FakeListLLM
    from langchain_core.tools import BaseTool

    calls = []

    class MyTool(BaseTool):
        name: str = "custom"
        description: str = "custom tool"

        def _run(self, text: str) -> str:
            calls.append("tool")
            return text.upper()

    llm = FakeListLLM(responses=["completion"])
    my_tool = MyTool()

    def go() -> None:
        with crashlab.record("lc-plain") as run:
            a = wrap_langgraph(llm).invoke("hello")
            b = wrap_langgraph(my_tool).invoke({"text": "abc"})
            run.output = [a, b]

    go()
    src = crashlab.load("last")
    assert [s.operation for s in src.steps] == ["chat", "execute_tool"]
    replayed = crashlab.replay(src, fn=go)
    assert replayed.status == "ok"
    assert [s.source for s in replayed.steps] == ["cassette", "cassette"]
    assert calls == ["tool"]
