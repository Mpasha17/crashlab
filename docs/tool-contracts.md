# Tool contracts and tool mocking

Agents break at the tool boundary: an upstream API renames a field, a tool starts
returning an HTML error page, the model calls a tool with an argument it never used
before, a dependency gets three times slower. crashlab infers a **contract** for every
tool from your recorded runs and tells you when a later run drifts from it. The same
contracts (or a recorded run) can stand in for the real tools in tests with
`crashlab.mock_tools`, with latency, errors and malformed output on demand.

```bash
crashlab contracts infer              # write .crashlab/contracts.json from recorded runs
crashlab contracts show get_order     # schemas, latency, error rate, examples of one tool
crashlab contracts check last         # does the last run follow the contracts?
crashlab contracts check --fail-on-drift --json   # CI: exit 1 on drift
```

## What a contract holds

For each tool seen in the runs:

| field | meaning |
| --- | --- |
| `arguments` | JSON schema of the arguments (a key is `required` if every call had it) |
| `result` | JSON schema of the result shape of successful calls |
| `latency_ms` | `min`, `p50`, `p95`, `max`, `mean` of live calls |
| `calls`, `errors`, `error_rate` | how often the tool ran and raised |
| `side_effects` | whether the tool was declared `side_effects=True` |
| `examples` | up to three example arguments and results (cut to a small size) |

Contracts are built from live and recorded tool steps only. Steps served by
`mock_tools` and strict-replay copies are ignored, so a mock never changes a contract.

```python
import crashlab

book = crashlab.infer_contracts()                 # the current store -> .crashlab/contracts.json
book = crashlab.infer_contracts(name="refund-bot", limit=50, examples=False)
book = crashlab.infer_contracts(crashlab.load("last"), path="contracts.toml")
print(book.tools["get_order"].result)
```

`infer_contracts(source=None, *, name=None, limit=200, path=None, write=True, examples=True)`
takes a `Store`, a `Run` or a list of runs. A file ending in `.toml` is written as TOML
(TOML has no `null`, so `null` example values are left out); everything else is JSON. Read
the examples before you commit the file: they are real recorded values. Use
`--no-examples` / `examples=False` to leave them out.

## Checking a run

```python
import crashlab

run = crashlab.load("last")
for finding in crashlab.check_contracts(run, ".crashlab/contracts.json"):
    print(finding.kind, finding.severity, finding.message)
```

| finding | fires when |
| --- | --- |
| `contracts.argument_drift` | a call has a new argument (warn) or misses a required one / has the wrong type (error) |
| `contracts.result_drift` | the result lost a key or changed type (error), or gained a key (warn): the upstream API changed |
| `contracts.unknown_tool` | a tool the contracts never saw was called (new, renamed or mistyped by the model) |
| `contracts.latency_regression` | a live call took more than 3x the recorded p95 and at least 200 ms more |

Repeats of the same drift in one run are one finding listing every step, each with a
verbatim quote of the arguments or result.

These are registered runtime checks like the `memory.*` ones: once a contracts file
exists (`<store>/contracts.json`, `contracts.toml`, or the path you configure) they run
while you record and in `crashlab check`, and appear in `run.findings`. With no file they
do nothing. Configure under `[tool.crashlab.checks.contracts]`:

```toml
[tool.crashlab.checks.contracts]
path = "tests/contracts.json"     # default: <store>/contracts.json
ignore_tools = ["poll_job"]       # never checked

[tool.crashlab.checks.contracts.latency_regression]
factor = 2.0                      # slower than factor x p95 ...
min_delta_ms = 100                # ... and this many ms over p95
min_calls = 5                     # contracts from fewer calls have no reliable p95

[tool.crashlab.checks.contracts.unknown_tool]
enabled = false                   # argument_drift / result_drift / latency_regression too
```

`crashlab contracts check` is the same comparison for one stored run, with
`--fail-on-drift` for CI and `--json` for tools. It exits 0 unless you pass
`--fail-on-drift` and there are findings (1); 2 when the run or the contracts file is
missing.

## Mocking tools

`crashlab.mock_tools` answers `@crashlab.tool` calls without running the tool, in a
`with` block or as a decorator. The agent code does not change.

```python
import crashlab

with crashlab.mock_tools({"get_order": {"id": "A17", "total": 40.0}}) as mocks:
    answer = run_agent("Refund order A17")
assert mocks.calls_for("get_order")[0].args == {"order_id": "A17"}
```

Where a result comes from, first match wins:

1. **The mapping.** A value is returned as it is (copied per call); a callable is called
   with the tool's keyword arguments; `crashlab.mock_tools.Responses(a, b)` serves `a`,
   then `b`, then `b` again; an exception (instance or class) is raised. `"*"` is the
   fallback for every other tool.
2. **A recorded run**, `from_run=run`: results (and recorded errors) of that run, matched
   by identical arguments, otherwise the next unused call of the tool, otherwise the last.
3. **A contract**, `contracts=book` (a `Contracts` or a path): a value generated from the
   tool's result schema, different for each call and repeatable with `seed=`.

A tool none of these covers runs for real, or raises `UnmockedToolError` with
`strict=True`.

```python
import crashlab

run = crashlab.load("last")
book = crashlab.infer_contracts(write=False)

with crashlab.mock_tools(from_run=run, strict=True):
    run_agent("Refund order A17")             # every tool answers from the recording

with crashlab.mock_tools({"refund": {"ok": True}}, contracts=book, seed=1):
    run_agent("Refund order B2")              # get_order is generated from its contract
```

### Faults

Fault options reuse `crashlab.faults` (the same rules and trigger options) and apply to
every mocked call:

```python
import crashlab

mocks = {"get_order": {"id": "A17", "total": 40.0}}
crashlab.mock_tools(mocks, latency=0.5)                    # sleep 0.5 s per call
crashlab.mock_tools(mocks, error=503)                      # raise an HTTP 503 style error
crashlab.mock_tools(mocks, error=TimeoutError("slow"))     # or any exception / message
crashlab.mock_tools(mocks, error=500, error_rate=0.3, seed=7)   # 30% of calls, repeatable
crashlab.mock_tools(mocks, malformed="truncated")          # cut-off JSON; also html_502,
                                                           # empty, schema_drift, True
crashlab.mock_tools(mocks, faults=[crashlab.faults.tool_error("get_order", on_calls=[2])])
```

A mocked call made while a run is recorded is a normal `execute_tool` step with
`crashlab.tool.mock` (and `crashlab.fault` when a fault fired), so `crashlab show` and the
runtime checks see what the agent saw. Strict `crashlab.replay` still serves the cassette
and never uses mocks; in a `crashlab.fork` a mock answers the calls the fork makes live,
including side-effect tools that would otherwise be blocked. Mocks stack: the innermost
one that covers a tool answers it.

A mocked call still goes through `crashlab.guard()`. The mock answers instead of the
tool, but the call is checked first against the same policy as a real one: the tool
allowlist and denylist, `validate_tool_args` (also `"repair"`, which hands the model the
argument error), `max_tool_calls` and the other limits, and the loop breaker. A call the
guard blocks never reaches the mock, so it is not in `mocks.calls`, and mocked calls count
towards the limits like real ones, so a test with mocks enforces the policy you run in
production. With `on_violation="warn"` the mock answers after the warning.
`block_secrets_in_output` redacts mocked results too. As with real tools, the guard only
sees calls made while a run is recorded (inside an `@crashlab.agent`).

### Pytest

```python
import crashlab

def test_agent_survives_a_slow_flaky_orders_api():
    flaky = crashlab.mock_tools(
        {"get_order": {"id": "A17", "total": 40.0}}, latency=0.2, error=503, error_rate=0.5, seed=1
    )
    with flaky as mocks:
        answer = run_agent("Refund order A17")
    assert "refund" in answer.lower()
    assert mocks.calls_for("get_order")
```
