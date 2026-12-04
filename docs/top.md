# Live dashboard: `crashlab top`

`crashlab top` is htop for your agents: a live terminal dashboard that reads the local
store and redraws every second. Run your agent in one terminal, `crashlab top` in another.

```bash
crashlab top                       # live, refresh every 1s, last hour
crashlab top --refresh 2 --window 15m
crashlab top --name refund-bot     # one agent only
crashlab top --once                # print one frame and exit (CI logs, tests)
crashlab top --json                # one snapshot as JSON
```

Ctrl-C quits cleanly. No new dependencies: it is built on Rich's `Live`.

## What is on screen

| Panel | Shows |
| --- | --- |
| header | window, running / total / failed counts, anomaly count, guard-violation count |
| active runs | every run still in progress: status, agent, steps, cost, tokens, elapsed, last step (`!` marks a failed step) |
| recent runs | the newest finished runs in the window (`FAIL` for an error or failed outcome) |
| fleet | runs/min, pass rate, cost/hr, total cost, tokens, p50 / p95 latency |
| top failing agents | agents ranked by failed runs, with the fail rate |
| latest findings | detector and guard findings from the newest flagged runs |

In-progress runs are found the way [`crashlab watch`](debugging.md) finds them: index rows
whose status is `running`. A run still running is always listed, even if it started before
the window. Everything else (runs/min, pass rate, cost/hr, latency percentiles) covers runs
started inside `--window` (`90s`, `15m`, `1h`, `2d`). Latency is a finished run's wall time;
percentiles are linearly interpolated. `cost/hr` is the window's cost scaled to one hour.

The anomaly count comes from [`crashlab anomalies`](anomalies.md) over the same window
(refreshed every tenth frame in live mode, since it reads many runs). The guard-violation
count is the number of `guard.*` findings from [`crashlab.guard`](guardrails.md) in the
window. If either module is unavailable the header shows `-`.

## Options

| Option | Default | Meaning |
| --- | --- | --- |
| `--refresh SECONDS` | `1.0` | Seconds between redraws. |
| `--window` | `1h` | How far back to look. |
| `--name` | all | Only runs of this agent name. |
| `--recent`, `-n` | `15` | Finished runs to list. |
| `--once` | off | One frame, then exit. |
| `--json` | off | One snapshot as JSON, then exit. |

Exit 0, or 2 on a bad `--window` / `--refresh`.

## From Python

The data layer is separate from the drawing, so you can build your own view:

```python
from rich.console import Console
from crashlab.top import snapshot, render

state = snapshot(window="30m")        # DashboardState, no terminal involved
print(state.totals.pass_rate, state.totals.p95_latency_s)
print(state.to_dict())                # what --json prints
Console().print(render(state))        # what --once prints
```
