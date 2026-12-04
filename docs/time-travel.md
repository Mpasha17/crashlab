# Time-travel debugging

Go back to step N of a recorded run, change what happened there, and let the agent carry
on from that point. `crashlab fork` re-runs a recording up to a step and patches the
*requests* from there on. Time travel also edits the step *itself*:

| At the fork step you can change... | Python `edit=` | CLI |
| --- | --- | --- |
| the LLM reply (text and/or tool calls) | `"text"`, `{"response": ..., "tool_calls": [...]}` | `--set-response TEXT` |
| the tool result | `"text"` at a tool step, `{"tool_result": ...}`, `{"tool_error": ...}` | `--set-tool-result JSON` |
| the system prompt | `{"system": ...}`, `{"system_append": ...}` | `--system-replace`, `--system-append` |
| a message of the request | `{"messages": {0: "new text"}}` | `--message STEP INDEX TEXT` |
| the model / sampling params | `{"model": ..., "params": {...}}` | `--model`, `--param K=V` |
| anything a [patch](debugging.md) can do | `{"patch": ...}` or `patch=` | `--patch FILE` |

How the child run is built:

1. **Steps before N** replay from the parent's cassette. Nothing touches the network, and
   a changed request raises `DivergenceError`, just as `crashlab replay` does.
2. **Step N** gets the edit. An edited LLM reply is turned into a real provider response
   object (OpenAI Chat Completions, OpenAI Responses, LiteLLM or Anthropic, streamed or
   not), so the agent code handles it exactly like a reply from the model.
3. **After step N**, by default, the run goes **live**: the agent's real client, and tools
   as `crashlab fork` runs them. Side-effect tools never run live unless you allow it. A
   **stand-in** can answer the LLM calls instead:
   - `responder="parent"`, `live=False` or `--stand-in parent` serves the parent's
     recorded replies step for step, so the fork is fully offline.
   - A function `responder(req) -> str | dict | Response | None` decides per call.
     Returning `None` lets that call go live.

The child is a normal stored run, linked to its parent by `forked_from` and `fork_step`
and tagged `fork` and `time-travel`. That means `crashlab show`, `crashlab diff` and
`crashlab export-test` all work on it.

## Python

```python
import crashlab
from crashlab import timetravel

# "what if the model had refused at step 2?" (no API call: the reply is served)
child = crashlab.fork("last", at=2, edit="Sorry, I can't refund that order.")
print(child.output, child.forked_from, child.fork_step)

# make the model call a different tool at step 0, then run live
child = crashlab.fork(
    "last", at=0,
    edit={"tool_calls": [{"name": "get_order", "arguments": {"id": "A18"}}]},
)

# break the tool at step 1 and replay the rest offline with the parent's replies
child = crashlab.fork("last", at=1, edit={"tool_result": "<html>502</html>"}, live=False)

# a custom stand-in for every LLM call after the fork step
def responder(req):
    return None if req.step < 4 else "stand-in reply"

child = crashlab.fork("last", at=1, edit={"system_append": "Be brief."}, responder=responder)

# compare with the parent (crashlab.compare + crashlab.diff_report under the hood)
d = timetravel.fork_diff(child)
print(d.diff.summary(), d.regressions, d.improvements)
```

`crashlab.fork` still accepts the original `crashlab.fork(run, at_step=N, patch=...)` call.
`at=` and `edit=` are additions to it.

### What-if batches

You can fork the same step once per edit and see which children pass:

```python
batch = crashlab.what_if("last", at=1, edits={
    "empty": {"tool_result": {}},
    "html": {"tool_result": "<html>502 Bad Gateway</html>"},
    "timeout": {"tool_error": "TimeoutError: upstream took 30s"},
}, live=False)
print(batch.summary())        # what-if at step 1 of 01J...: 1/3 pass (empty)
for row in batch.failing:
    print(row.label, row.run.run_id if row.run else row.error)
```

A child **passes** when its `@crashlab.check` oracles pass. If the run has no checks, it
passes when it ended `ok` with no error-level finding. Pass `check=lambda run: ...` to
decide for yourself. If a fork cannot run at all (a prefix divergence or a bad edit), it
becomes a failing row with its error; the rest of the batch still runs. Every child is
tagged `what-if:<parent>:<step>`.

### Lineage

`timetravel.lineage(run)` returns the fork tree that a run belongs to. The tree is rooted
at the oldest stored ancestor; each node carries `run_id`, `fork_step`, `outcome` and a
description of its edit. Forks of forks nest.

## CLI

```bash
# edit the LLM reply at step 2 (served, no API call), go live after it
crashlab fork last --at 2 --set-response "Sorry, I can't refund that." --live

# edit a tool result and keep everything offline
crashlab fork last --at 1 --set-tool-result '{"status": 502}' --stand-in parent --json

# a what-if batch: repeat the flag; prints a pass/fail table (or --json)
crashlab fork last --at 1 --set-tool-result '{}' --set-tool-result '"<html>502</html>"' --stand-in parent

# a stand-in function: module:function, called with a StandInRequest
crashlab fork last --at 1 --set-tool-result '{}' --stand-in mypkg.stubs:responder

# the fork lineage as a tree, and a fork compared with its parent
crashlab fork tree last
crashlab fork diff last --json
```

`--set-tool-result` takes JSON. A value that does not parse as JSON is used as a plain
string. All the existing `crashlab fork` patch flags (`--patch`, `--system-append`,
`--model`, ...) still apply, and `--dry-run` prints the planned edits without forking.

Exit codes: `1` means the replayed prefix diverged, or the run was not found. `2` means
the edit or the fork step is invalid (for example `--set-response` at a tool step, or
`fork diff` on a run that is not a fork).
