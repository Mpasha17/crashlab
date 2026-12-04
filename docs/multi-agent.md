# Multi-agent runs

A multi-agent app (a triage agent handing off to a specialist, a supervisor with
workers, sub-agents fanned out with `asyncio.gather`) is recorded as **one run** when
it runs inside one `@crashlab.agent` / `crashlab.record(...)`. Two things make such a
run debuggable:

1. **Which agent made each step.** Steps carry the OpenTelemetry GenAI attribute
   `gen_ai.agent.name`, read back as `step.agent`.
2. **Which chat step asked for each tool call**, even when sub-agents interleave.

## Labelling steps with the agent

One client per agent (OpenAI Agents SDK `OpenAIChatCompletionsModel`, and other
frameworks that take a client per agent, or your own loop):

```python
raw = AsyncOpenAI(...)
triage_model = OpenAIChatCompletionsModel(model=m, openai_client=crashlab.wrap(raw, agent="triage"))
refunds_model = OpenAIChatCompletionsModel(model=m, openai_client=crashlab.wrap(raw, agent="refunds"))
```

One client shared by several agents (LangGraph nodes, hand-written supervisors):

```python
def researcher_node(state):
    with crashlab.agent_scope("researcher"):
        return {"notes": llm.invoke(state["messages"])}
```

Rules:

- `wrap(client, agent=...)` labels every call that client makes; it wins over a scope.
  Re-wrapping an already wrapped client with another name wraps the original client
  again; `with_options()` / `copy()` keep the name.
- `agent_scope(name)` labels every step recorded inside the block (LLM calls, tools,
  custom spans). It nests (innermost wins) and works around `await` and in
  `asyncio.gather` tasks started inside it.
- A tool step with no scope takes the agent of the chat step that requested it.
- A nested `@crashlab.agent` (recorded as an `invoke_agent` step) labels the steps
  made inside it with its own name.
- The litellm module is patched process-wide, so `wrap(litellm, agent=...)` is refused;
  use `agent_scope`.

Using the labels:

```python
@crashlab.check("support")
def only_refunds_agent_refunds(run):
    assert not run.tool_calls("issue_refund", agent="triage"), "triage issued a refund"

run.agents                      # ["triage", "refunds"], in order of first appearance
run.chat_steps(agent="refunds")
```

`crashlab show` prints an `agents  triage → refunds` row and `@agent` next to each
labelled step; `crashlab show last --agent refunds` lists only that agent's steps
(combines with `--tools`, `--llm`, `--errors`). The diagnoser's view of the run names
the agent of each labelled step, so a diagnosis can say which agent went wrong.

Labels are metadata only: request hashes, replay, fork and export are unchanged, and
runs recorded by 0.0.3 (no labels) load and replay as before (`step.agent` is `None`).

## Concurrent sub-agents

When sub-agents run concurrently in one run, their chat and tool steps interleave.
Each `@crashlab.tool` step is linked to the chat step whose response requested it
through `gen_ai.tool.call.id`, and `run.caller_chat(idx)`, `run.describe_step(idx)`
and the heuristic diagnoser use that link (falling back to the nearest earlier chat
step when a recording has no call id). Before this, a slower sub-agent's tool step lost
its call id and was attributed to the other sub-agent's chat step.

## Runtime checks per agent

In a labelled run, `step_repetition` compares replies and requests within one agent:
a writer that repeats the researcher's answer is a hand-over, not "the same reply 2
times in a row". Repeated tool calls are still counted across agents (two agents
placing the same order is a duplicate). Unlabelled runs behave as before.

## Agents used as tools

A sub-agent called from inside a tool (PydanticAI agent delegation, OpenAI Agents SDK
`agent.as_tool()`, your own `delegate()` tool) records its steps nested under that tool
step. A strict replay serves the tool from the cassette without running the sub-agent,
and copies the sub-agent's recorded steps into the replay (`source="cassette"`,
attribute `crashlab.replay.served_inside` = the tool step), so checks, usage and
exported tests see the same steps as the recording.

A served tool result keeps its types: pydantic models and dataclasses, also inside a
plain dict / list (Haystack's `AgentTool` returns `{"messages": [ChatMessage, ...]}`),
come back as those types, so the framework's code that reads `messages[-1].text`
works the same on replay. Each is rebuilt from its recorded fields with pydantic; a
type that cannot be imported or rebuilt (or a recording made before this) is served
as the recorded JSON. To record the delegation itself as a tool step, wrap the
framework tool's function, e.g. Haystack: `tool.function =
crashlab.tool(name="research")(tool.function)`.

Tools that take a framework context (PydanticAI `ctx: RunContext[...]`) work: the
context is not recorded as a tool argument. Leave out other per-run arguments with
`@crashlab.tool(ignore_args=("request_id",))`.

## Budgets per agent

`within_budget(run, agent="researcher", max_llm_calls=4)` checks one agent's steps
only; see [budgets-and-flakes.md](budgets-and-flakes.md).

## Handoffs

When one agent hands the conversation to another (OpenAI Agents SDK handoffs,
`transfer_to_refunds`; LlamaIndex AgentWorkflow `handoff`), the next agent's first
request answers the previous agent's handoff tool call. crashlab reads that from the
recording: `run.handoffs()` returns
`Handoff(from_agent="triage", to_agent="refunds", step=1, via_step=0,
tool="transfer_to_refunds", call_id=...)`, `crashlab show` prints a `handoffs` row
(`triage → refunds at step 1 (transfer_to_refunds, step 0)`) and marks the step
`⇢ from triage`, `crashlab show --json` adds a `handoffs` list when there are any, and
the diagnoser's view notes `(handoff from triage (transfer_to_refunds at step 0))`.
Agents called as tools (`as_tool`, smolagents managed agents, Haystack sub-agents,
PydanticAI delegation) start a fresh conversation and are not handoffs: they show as
the tool call and the sub-agent's labelled steps. Needs agent labels; works on runs
recorded before it existed.

## Fork patches for one agent

Prompt-level patches (system prompt, model, temperature, tools, tool choice, any patch
that applies to every LLM call from the fork step on) take `agent=` to edit only that
agent's calls:

```python
branch = crashlab.fork(run, at_step=0, patch=crashlab.SystemPromptPatch(
    op="append", agent="orchestrator",
    text="Copy dates exactly as the research tool gives them.",
))
```

or `{"kind": "system_prompt", "op": "append", "agent": "orchestrator", "text": "..."}`
in a `--patch` file. The agent of a forked call is the one it is recorded under
(`wrap(client, agent=...)`, `agent_scope`, `@crashlab.agent`). The fork is refused
before anything runs when the run has no LLM call of that agent from the fork step on
(a typo, or an agent that only ran earlier); the error lists the run's agents. Patch
descriptions end with `[agent orchestrator]`. Use the agent name, not an instance
label (`researcher#2`); step-bound patches (tool results, messages) already name their
step and do not take `agent=`. Two agents that share one wrapped client and no
`agent_scope` cannot be told apart, as when recording.

## The same agent running twice at once

When one agent runs twice in parallel (a manager calls `researcher.as_tool()` for two
topics at once), both runs carry the label `researcher`. crashlab tells them apart from
their conversations: each chat request that extends an earlier request of that agent
continues it (the one whose tool calls it answers). If two conversations of one agent
interleave, `crashlab show`, the diagnoser's view and `run.agent_labels` call them
`researcher#1` / `researcher#2` (numbered by first step); tool steps follow the chat
that requested them. Filter with `run.chat_steps(agent="researcher#2")`,
`run.tool_calls(agent="researcher#2")` or `crashlab show --agent "researcher#2"`; the
plain name still matches every instance. `run.agents` lists names only. An agent called
again later (not at the same time) keeps its plain name. This is inferred after the
fact, so it also works on runs recorded before it existed; it needs requests that carry
the conversation (concurrent agents that send only the latest message are not split).

## Diagnosing a multi-agent run

The diagnoser's view tags each step with its agent (`[agent: critic]`). The
`--heuristic` diagnoser uses the labels too: a failing check whose message quotes a
reply (`assert ..., out[:200]`) blames the chat step that first wrote that text and names
its agent, so a sub-agent that invented a fact is blamed rather than the orchestrator
that repeated it, and an orchestrator that changed a correct fact is blamed rather than
the lookup that returned it. Quotes name the field they came from (a critic's reply
"APPROVE" is `response.text`, not its system prompt that also says "reply APPROVE").

## Runs in other processes

A worker started as a subprocess, or a service the orchestrator calls, records its own
run. Link it to the run that started it:

```python
import os, subprocess
import crashlab

with crashlab.record("orchestrator", input={"task": task}) as run:
    # CRASHLAB_PARENT_RUN, CRASHLAB_TRACE_ID and CRASHLAB_DIR for the child
    subprocess.run(["python", "worker.py"], env={**os.environ, **crashlab.child_env()})
```

Any run the worker records (`crashlab.record`, `@crashlab.agent`) reads
`$CRASHLAB_PARENT_RUN` / `$CRASHLAB_TRACE_ID` and links itself. Across HTTP or a queue,
send the two ids yourself and pass them explicitly:

```python
with crashlab.record("worker", parent=msg["parent_run"], trace=msg["trace"]) as run: ...
```

`record(parent=run)` also takes a `Run`. A linked run has `run.parent_run` and
`run.trace_id` (the root run's id; an unlinked run is its own trace).
`crashlab show PARENT` lists the child runs; `crashlab show CHILD` shows its parent and
trace; `crashlab ls --trace RUN` and `crashlab search --trace RUN` list every run of the
trace of any run in it. `Store().child_runs(run_id)` and
`Store().list_runs(trace=...)` do the same in Python.

- The link is stored in `run.env["link"]`, so the run format is unchanged (0.0.3 reads
  linked runs) and runs recorded before have no link.
- `child_env()` sets `CRASHLAB_DIR` to the parent's store so `show` finds the children;
  drop it if the worker should record elsewhere (the link is kept, `show` just cannot
  list children from another store).
- Every run recorded by a process started with these variables links to that parent
  (a long-lived worker handling many tasks links them all). Replays and forks are not
  linked; they point to their source run (`replay of` / `forked from`).
- Bad values in the variables are ignored with a warning; the worker is still recorded.

## Not covered

- Runs in other processes are separate runs, linked rather than merged (see "Runs in
  other processes"): no step of the worker shows in the parent's step table, and a
  replay or fork of the parent does not re-run or replay the workers.
- Handoffs are shown, not recorded as extra steps (see "Handoffs"), so step numbers and
  replay are unchanged. A handoff that passes no conversation (the next agent starts
  from scratch) looks like any other agent change in `crashlab show`; `crashlab agents` does report it,
  see "Multi-agent debugging" below.

## Multi-agent debugging

When several agents share one task (a triage agent that hands over to a refunds agent, a
manager that delegates to researchers) the failure is often *between* the agents: a handoff
nobody picked up, two agents bouncing the work back and forth, a sub-agent that never got the
order number. crashlab rebuilds the **agent graph** from the recording, runs five
`multiagent.*` checks on it, and ranks which agent most likely **introduced** the error.

```bash
crashlab agents last            # tree of agents, handoffs, per-agent cost, findings
crashlab agents last --mermaid  # the same graph as a Mermaid diagram (or --dot)
crashlab blame last             # who first went wrong, and who only inherited the damage
```

### Where the graph comes from

Nothing to change for the common frameworks: the adapters already label every step with
`gen_ai.agent.name`, and crashlab works out the edges from the recording (so it also works on
runs you recorded earlier):

| Edge | Built from |
| --- | --- |
| **handoff** | an agent's next request answers another agent's tool call (OpenAI Agents SDK `transfer_to_*`, LlamaIndex `handoff`); the SDK's declared handoff spans (`crashlab.handoff.from` / `.to`); a `transfer_to_*` / `handoff_to_*` / `delegate_to_*` tool call, even when the target never picked it up |
| **delegation** | an `invoke_agent` step (a nested `@crashlab.agent`, `with crashlab.agent("x")`, an adapter's agent span), or an agent called as a tool (smolagents managed agents, OpenAI Agents `as_tool`, `ask_<agent>` tools) |

Each edge carries **the message passed on** (the call's arguments, or what the receiver saw
first) and, for delegations, **what came back**. Each node (agent) has its steps, LLM and tool
calls, tokens, cost and errors. Traces ingested from OTLP / OpenInference keep their agent
labels but not who called whom, so those runs show nodes with few or no edges.

### Label sub-agents yourself

```python
import crashlab

@crashlab.agent(name="support")
def support(message: str) -> str:
    with crashlab.agent("researcher", message="find order A100") as span:
        order = lookup_order("A100")          # recorded as a step of "researcher"
        span.result = order
    with crashlab.agent("writer"):
        return draft_reply(order)             # delegations nest: writer inside support

@crashlab.agent("helper")                     # also a decorator
def helper() -> str: ...
```

`crashlab.agent("name")` (a string) labels everything recorded inside, like
`crashlab.agent_scope`, and in a recorded run adds an `invoke_agent` step so the block is an
edge of the enclosing agent, with its `message`, `span.result` and any exception. It works
with `with` and `async with`. `@crashlab.agent` and `@crashlab.agent(name=...)` are unchanged.
Replaying a run recorded before you added a block reports a divergence, as for any new step.

### `crashlab agents`

```bash
crashlab agents RUN                 # Rich tree + per-agent table + findings
crashlab agents RUN --json          # graph (nodes, edges) and findings
crashlab agents RUN --mermaid       # paste into a README or a PR
crashlab agents RUN --dot          # Graphviz: pipe it to `dot -Tsvg`
crashlab agents RUN --strict        # exit 1 when there are findings (CI)
```

The tree shows each handoff / delegation with its message and a status (`ok`, `error`,
`no result`, `dropped`); agents nothing connects to are listed as *not connected*. Exit 0
(1 with `--strict` and findings), 2 if the run does not exist.

### The five checks

They are ordinary runtime checks (they run while recording, on `crashlab check`, and in
`crashlab agents`), and need agent labels on the steps. Runs with fewer than two agents never
fire them.

| Finding | Fires when |
| --- | --- |
| `multiagent.ping_pong` | the same cycle of handoffs repeats (A→B→A→B; or A→B→C→A→B→C): `error` at 2 repeats, `critical` at 4 (the circuit breaker stops the run when it is on). |
| `multiagent.dropped_handoff` | an agent handed off to one that never ran afterwards (or is not a known agent), or a delegation failed or returned nothing. |
| `multiagent.context_lost` | facts the sender had (ids such as `order A100`, emails, phones, dates, amounts, names, counts) are missing from the receiver's first request and from the message passed. A handoff that carries the whole conversation passes. `error` when an id, email, phone, date or amount is lost, else `warn`. |
| `multiagent.runaway_agent` | a sub-agent has `factor`× (default 3) the steps (and at least `min_steps`, default 6), or the cost, of the median of its siblings. The entry agent is never compared. |
| `multiagent.orphan_agent` | an agent ran but nothing handed work to it, in a run that has handoffs or delegations (`info`). |

```toml
[tool.crashlab.checks.multiagent.ping_pong]
min_repeats = 2        # times a cycle must repeat
max_cycle = 3          # longest cycle, in handoffs

[tool.crashlab.checks.multiagent.context_lost]
ignore_kinds = ["name"]   # email, phone, id, name, date, money, count

[tool.crashlab.checks.multiagent.runaway_agent]
factor = 3.0
min_steps = 6
min_cost_usd = 0.001

[tool.crashlab.checks.multiagent.orphan_agent]
enabled = false
```

`multiagent = false` turns all five off; a section set to `false` turns that one off.
Heuristics are English-centric; each finding quotes the step it is based on.

### `crashlab blame`

```bash
crashlab blame RUN          # ranked table; --json for scripts
```

For a failed run, blame takes each agent's **first faulty step**: its first recorded error (a
sub-agent's wrapper span only as a fallback), the step of an error-level finding of the run,
or a `multiagent.*` finding attributed to it (a sender that lost context or dropped a handoff
is blamed, not the receiver). Then it follows the edges:

* the sender faulted earlier than the receiver: the receiver's fault is **propagated**;
* a parent's fault is the call into a sub-agent that itself failed: the parent's fault is
  **propagated** from the child.

The remaining agents are **root causes**, ranked by how much damage follows from them
(`share` sums to 100%). Exit 0 when there is something to blame or nothing failed, 1 when the
run failed but no agent can be blamed, 2 if the run does not exist. From Python:

```python
import crashlab
from crashlab import multiagent

run = crashlab.load("last")
graph = multiagent.build_graph(run)            # graph.nodes, graph.edges, graph.mermaid()
for found in multiagent.analyze(run, graph):   # found.finding, found.agent
    print(found.finding.kind, found.finding.message)
report = multiagent.blame(run, graph)          # report.ranking[0].agent
```

Blame is a lead, not a verdict: it works from what was recorded, and an agent that fails
silently (a wrong answer, no error) only shows up through a check or a rubric that flags it.
