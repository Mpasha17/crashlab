# LangChain / LangGraph adapter

`crashlab.integrations` has a callback handler for LangChain and LangGraph, plus two
helpers that attach it for you. LangChain is optional: nothing is imported until you use
the adapter, and `import crashlab` works without it.

```bash
pip install "crashlab[langchain]"   # langchain-core; add langgraph for graphs
```

## Record a graph

```python
import crashlab
from crashlab.integrations import wrap_langgraph

app = wrap_langgraph(graph.compile())

@crashlab.agent(name="support")
def run(msg: str) -> str:
    out = app.invoke({"messages": [("user", msg)]})
    return out["messages"][-1].content
```

`wrap_langgraph(graph)` (also available as `wrap_langchain`) returns a wrapper around a
compiled graph, chain or any LangChain runnable. Its `invoke`, `ainvoke`, `stream`,
`astream`, `batch` and `abatch` add the crashlab handler to `config["callbacks"]` and
keep any callbacks you pass yourself. Every other attribute goes to the wrapped object.

To pass the handler yourself:

```python
from crashlab.integrations import crashlab_callback

graph.invoke(inputs, config={"callbacks": [crashlab_callback()]})
```

To record every LangChain call in the process without passing callbacks:

```python
from crashlab.integrations import instrument_langchain, uninstrument_langchain

instrument_langchain()
# ... run chains / graphs ...
uninstrument_langchain()
```

## What gets recorded

| LangChain event | crashlab step |
|---|---|
| chat model / LLM start → end | `chat`: messages or prompts, output text, tool calls, model name, token usage |
| chat model / LLM error | `chat` step with the error |
| tool start → end | `execute_tool`: tool name, input, output |
| tool error | `execute_tool` step with the error (`is_tool_error`) |

Chain and graph-node boundaries are stored as metadata on the steps inside them:

- `crashlab.langchain.run_id` and `crashlab.langchain.parent_run_id`: LangChain's run
  tree, so each call points at the chain or node that made it.
- `crashlab.langchain.node`: the LangGraph node (`metadata["langgraph_node"]`).
- `crashlab.langchain.chain`: the named chains / nodes around the call, outermost first.
- `crashlab.langchain.graph_step`: LangGraph's superstep number, when present.

The node name (or a non-generic chain name) also becomes the step's agent
(`step.agent`), so `crashlab show` and the viewer group steps by node. LangChain
internals such as `RunnableSequence` are not used as names.

If the underlying OpenAI / Anthropic client is wrapped with `crashlab.wrap()`, or a tool
is decorated with `@crashlab.tool`, that call is already a step and the handler does not
record it twice.

## Replay

A callback can only watch a call, not stop it. So the adapter also patches the places
LangChain calls the model or runs the tool (`BaseChatModel._generate_with_cache`,
`_stream` and their async versions, `BaseLLM._generate`, and the tool `_run` methods).
The patches do nothing while recording. During `crashlab.replay`, when the next recorded
step is one the handler recorded, the hook rebuilds the request, checks it strictly
against the recording, and returns the recorded output without calling the model or the
tool. A changed prompt or a missing call raises `DivergenceError`, as for other adapters.

This works for `invoke`, `ainvoke`, `stream` and `astream`, sync and async, including
tool errors and model errors.

Steps recorded by `crashlab.wrap()` on the provider client are still served by that
wrapper, so the older setup (wrapped client plus handler for node labels) replays as
before.

## Limits

- Replay serves chat models, non-chat LLMs and LangChain tools including custom
  `BaseTool` subclasses. Retrievers, and tools that are plain callables rather than
  LangChain tools, run live on replay.
- A streamed reply is replayed as one chunk with the full recorded text and tool calls.
- A tool result is replayed as the recorded JSON value. If the tool returned a
  `ToolMessage`, replay returns its content.
- In a fork, calls from the fork step on run live, as usual.
- On older LangGraph versions, such as langgraph 1.2 with langchain-core 1.7 on
  Python 3.10, callbacks are not automatically passed to calls inside async nodes.
  Give the node a `config: RunnableConfig` parameter and pass it on to the model or
  tool, or use `instrument_langchain()`.
- Verified with `langchain-core` 1.9.8 and `langgraph` 1.3.6, using
  `FakeListChatModel`, `GenericFakeChatModel` and a small `StateGraph`.

See also [integrations.md](integrations.md) and the live notes in
[examples/integrations/langgraph.md](../examples/integrations/langgraph.md).
