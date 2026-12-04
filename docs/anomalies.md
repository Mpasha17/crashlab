# Cost, latency and token anomalies

A single run can look fine on its own and still be the one that cost 40x the usual,
took a minute instead of two seconds, or looped through 50 tool calls. `crashlab
anomalies` reads the runs already in your store and points at what is unusual, with no
thresholds to configure and no model calls.

It looks for three things:

| kind | what it means |
| --- | --- |
| `outlier` | One run far from its peers on a metric (cost, latency, tokens, steps, tool calls, error rate). |
| `shift` | A change-point: the last N runs of an agent against the baseline before them ("cost per run doubled since the last deploy"). |
| `step_outlier` | One LLM call or tool call far slower (or one LLM call far larger) than the same model or tool usually is. |

## From the command line

```bash
crashlab anomalies
crashlab anomalies --metric cost --metric latency --since 1d
crashlab anomalies --method iqr --threshold 2 --direction both
crashlab anomalies --name refund-bot --json
crashlab anomalies --fail-on high
crashlab anomalies --webhook https://hooks.slack.com/services/T000/B000/XXXX --webhook-format slack
```

Exit code 0 means clean (or nothing reached `--fail-on`), 1 means an anomaly reached
`--fail-on`, 2 means a bad option. `--since` limits what is **reported**; the baseline
still comes from each agent's newest `--window` runs (200 by default), so "what was odd
today" is judged against normal history, not just today.

## Metrics

| metric | per run | notes |
| --- | --- | --- |
| `cost` | estimated USD | same numbers as `crashlab show` |
| `latency` | wall time | |
| `tokens` | total tokens | |
| `steps` | recorded steps | |
| `tool_calls` | tool executions | |
| `error_rate` | share of failing steps; 100% if the run ended in error | errors that are common for an agent (over 20% of its runs) are not outliers; a change in rate is caught by the shift check |
| `step_latency` | seconds per LLM call or tool call | worst step per run |
| `step_tokens` | tokens per LLM call | worst step per run |

## How it decides

- **Groups.** Runs are compared with their peers: same agent name, model and prompt
  fingerprint (see [prompts](prompts.md)). A run is judged inside the most specific group
  that has at least `--min-runs` (8) runs. A rarely used model or a brand-new prompt
  version falls back to its agent's runs. Groups too small to judge are listed in the
  report (`skipped_groups`).
- **Robust statistics.** The default method, `mad`, scores a value as its distance from
  the group median in units of the median absolute deviation, so a few huge runs do not
  stretch the yardstick. `zscore` uses mean and standard deviation (leaving the judged
  run out, so it cannot hide itself) and `iqr` uses Tukey fences. Default cutoffs are 3.5,
  3.0 and 1.5; change them with `--threshold`.
- **No noise from flat data.** When a metric barely varies, the spread is floored, and an
  outlier must also differ from the baseline by at least 20% (and a minimum absolute
  amount), so $0.0100 against $0.0105 is never reported.
- **Severity.** `low` at the cutoff, `medium` from 1.5x the cutoff, `high` from 2x.
- **Shifts.** The last `--shift-window` (10) runs of an agent are compared with the runs
  before them: the median of the recent runs against the baseline median, with the
  standard error of a median of that many runs. A shift needs a score of at least 3 and
  a 25% move. Error rate uses a two-proportion z test on how many runs errored. When a
  shift is found, the individual runs inside it are not repeated as outliers.
- **Direction.** Only increases are reported by default. `--direction low` finds
  suspiciously cheap or short runs (a tool that silently stopped being called);
  `--direction both` reports either.

## From Python

```python
import crashlab
from crashlab.store import Store

found = crashlab.detect_anomalies(Store(), metric="cost", window=200, method="mad")
for a in found:
    print(a.severity, a.kind, a.run_id, a.metric, a.value, a.baseline, a.score)
    print("  ", a.explanation)
```

`detect_anomalies(store, metric=None, window=200, method="mad", threshold=None, *, since=None,
name=None, direction="high", min_runs=8, shifts=True, shift_window=10,
group_by=("agent", "model", "prompt"), min_severity="low")` returns a list of `Anomaly`
sorted worst first. Each has `run_id`, `metric`, `value`, `baseline`, `score`,
`severity`, `explanation`, `kind`, `group`, `agent`, `step` (for step outliers),
`started_at`, `n_baseline` and `n_recent`; `to_dict()` gives plain JSON. `metric` may be a
name, a list of names or `"all"`. A bad argument raises `ValueError`.

`crashlab.anomaly.scan_anomalies(...)` takes the same arguments and returns an
`AnomalyReport` with the anomalies plus how many runs were scanned, the group sizes,
the skipped groups and any unreadable runs.

## Alerts

Anomalies plug into the [alert sinks](alerts.md): `--webhook URL` on the command line
(`--webhook-format json|slack|discord`), or in Python:

```python
from crashlab.alerts import JsonlSink, WebhookSink
from crashlab.anomaly import detect_anomalies, send_alerts
from crashlab.store import Store

high = detect_anomalies(Store(), since="1h", min_severity="high")
send_alerts(high, [WebhookSink("https://example.com/hook"), JsonlSink("anomalies.jsonl")])
```

Events have `kind="anomaly"`, a severity of `warn`, `error` or `critical` for `low`,
`medium` and `high`, and the explanation as the message. A sink that is down is skipped,
never raised. Run it from cron or CI after a batch of runs; there is no cooldown, so pair
it with `--since` to report each period once.

## Limits

- Statistics need history: with fewer than `--min-runs` comparable runs there is no
  baseline and nothing is reported.
- Cost uses list prices from the pricing table; a run with an unpriced model has no cost
  and is skipped for that metric.
- A deliberate change (a bigger model, a longer prompt) shows up as a shift. That is the
  point; use `crashlab baseline` to accept it.
