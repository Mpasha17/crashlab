# Cost and latency optimizer

Recorded runs already contain everything needed to say where an agent wastes money and
time: the prompts, the token counts, the prices, the timings. `crashlab optimize` reads
them and returns a short, ranked list of concrete fixes, each with an estimated saving in
dollars per run and per 1,000 runs. It makes no model calls and changes nothing.

```bash
crashlab optimize
crashlab optimize --since 7d --name refund-bot
crashlab optimize --min-savings 5 --json
crashlab optimize --kind model_downgrade --write-patch cheaper.json
crashlab verify last --patch cheaper.json
```

Exit code 0 on success, 2 on a bad option or an unknown run. Give run ids (or prefixes, or
`last`) to analyse just those runs; with none it reads the whole store.

## What it looks for

| kind | what it means | saves |
| --- | --- | --- |
| `cache_repeated_calls` | The same LLM request (or the same tool call) is made again in a run, or by several runs. A response cache serves the repeats. | dollars (LLM), latency (tools) |
| `prompt_caching` | A long, stable prefix (tools, system prompt, early history) is shared by consecutive calls. Providers bill cached input at a fraction of the normal rate. | dollars |
| `trim_history` | The prompt carries far more history than a token budget (4,000 by default). | dollars |
| `dedupe_context` | The same message sits in the prompt more than once. | dollars |
| `prune_tools` | A tool schema is sent on every call but no run of that agent ever calls the tool. | dollars |
| `model_downgrade` | Short, simple calls (<= 120 output tokens; <= 20 is classification-like) on an expensive model. A cheaper model from the price table is suggested, with a patch. | dollars |
| `parallel_tools` | Tool calls that run back to back although the later one does not use the earlier one's result. | latency |
| `retry_storm` | The same failing call is repeated three or more times. | dollars, latency |
| `wasted_calls` | A call that failed was still billed for its tokens. | dollars |
| `max_tokens` | `max_tokens` is far above any output ever seen. Billing is by tokens produced, so this saves no money on normal runs; it caps runaway replies and frees rate-limit headroom, so the dollar column is `-`. | worst case |

## How to read a recommendation

Every row has:

- **per run / per 1k runs**: the estimated dollars saved, averaged over the analysed runs
  of the same agent. A call that only some runs make is spread over all of them, so a
  saving that shows up in 1 run in 10 is worth a tenth per run.
- **faster**: latency saved per run.
- **conf** (confidence, 0-1): how sure the estimate is. A repeated call at temperature 0 is
  high; trimming history changes what the model sees and is low. A model swap goes up when
  the call is classification-sized and when the same agent has passing runs on the cheaper
  model in the store.
- **evidence**: `RUN_ID#STEP` refs, so `crashlab show RUN --step N` shows the exact calls.
- **patch**: `yes` when a ready-made patch exists (a model swap or a `max_tokens` limit).

The footer adds the rows up. They can overlap (a call you cache no longer needs a cheaper
model), so read it as an upper bound.

## Test a patch before adopting it

`--write-patch FILE` writes every suggested patch (`.json`, or `.yaml` with PyYAML) in the
format `crashlab fork --patch`, `verify` and `repair` read. A model swap is only suggested
as a blanket patch when at least 80% of that model's calls in the agent are simple;
otherwise the recommendation says to route the simple calls and writes no patch. Two
swaps that would overwrite each other keep the bigger saving.

```bash
crashlab optimize --kind model_downgrade --write-patch cheaper.json
crashlab verify last --patch cheaper.json -k 5
```

`verify` replays the run with the cheaper model several times and compares it with
unpatched controls, so a saving is only taken if the outcome holds.

## From Python

```python
from crashlab.optimize import combined_patch, optimize, scan_optimize

recs = optimize(since="7d", min_savings=1.0)  # the default store, biggest saving first
for rec in recs:
    print(rec.kind, rec.title, rec.est_savings_per_1k_runs, rec.confidence)

report = scan_optimize(kinds=["model_downgrade", "max_tokens"], name="refund-bot")
patches, skipped = combined_patch(report.recommendations)
print(report.runs_analyzed, report.total_savings_per_1k_runs, len(patches))
```

`optimize(source, ...)` takes a `Store`, a `Run`, a run id or an iterable of runs / ids.
Options: `since`, `name`, `min_savings` (USD per 1,000 runs), `kinds`, `limit_runs`,
`candidates` (extra `{model: cheaper_model}` pairs on top of the built-in table) and
`history_budget`. Each `Recommendation` has `kind`, `title`, `detail`, `agent`, `runs`,
`occurrences`, `evidence`, `est_savings_usd`, `est_savings_per_1k_runs`, `est_latency_ms`,
`total_savings_usd`, `confidence`, `patch` and `notes`.

## How the numbers are made

- Prices come from `crashlab.pricing` (including cached-input rates). Models with no known
  price contribute no dollars. Recorded per-step costs are used when present.
- Prompt caching estimates the shared prefix from the request segments, scaled to the
  recorded input tokens, and counts only tokens the call did not already read from cache.
  It needs a prefix of at least ~1,024 tokens and, across runs, runs within ten minutes.
  OpenAI and Gemini cache automatically if the prefix is byte-identical; Anthropic needs
  `cache_control` breakpoints.
- Trimming assumes a window of 4,000 tokens of history removes half of the excess.
- A cheaper model is priced on the recorded token counts; the cheaper model may need more
  or fewer tokens, so verify first.
- Parallelism needs the later call's arguments to share no value with the earlier call's
  result. Redacted values cannot be compared, and side effects the recording does not show
  can still make an order matter.

Estimates come from what was recorded, not from running anything: use them to decide what
to try, and confirm with `crashlab verify`.
