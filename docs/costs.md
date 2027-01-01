# Token and cost tracking

crashlab records the token usage each provider reports on every LLM call and estimates
its cost in USD. The numbers are stored with the run, so they are there when you look at
it later.

## What is recorded

For every recorded chat step, crashlab stores the usage the provider returned:

| Attribute | Meaning |
|---|---|
| `gen_ai.usage.input_tokens` | input (prompt) tokens |
| `gen_ai.usage.output_tokens` | output (completion) tokens |
| `gen_ai.usage.cache_read.input_tokens` | cached input tokens, when reported |
| `gen_ai.usage.cache_creation.input_tokens` | cache-write tokens (Anthropic) |
| `gen_ai.usage.reasoning.output_tokens` | reasoning / thinking tokens, when reported |
| `crashlab.usage.total_tokens` | total tokens |
| `crashlab.usage.cost_usd` | estimated cost of this step (`null` if unknown) |

This works for OpenAI chat completions and the Responses API, Anthropic messages,
Google genai (`usage_metadata`), Groq and other OpenAI-compatible servers, and LiteLLM.
Streamed OpenAI-style calls only report usage when you pass
`stream_options={"include_usage": True}` (Groq also reports it in `x_groq.usage`).

The run totals are in `run.usage`: `input_tokens`, `output_tokens`, `total_tokens` and
`cost_usd`. These are extra attributes and fields with defaults, so runs recorded by
older versions still load.

## Prices

Prices are USD per 1M tokens. crashlab looks them up in this order:

1. prices you set in code: `crashlab.set_prices({...})` or `crashlab.pricing.set_price(...)`
2. the JSON file named by `$CRASHLAB_PRICES`
3. `[tool.crashlab.prices]` in `pyproject.toml`
4. the built-in table (OpenAI, Anthropic, Groq, Gemini), then LiteLLM's cost map if LiteLLM is installed

```python
import crashlab

crashlab.set_prices({
    "gpt-4o-mini": {"input": 0.15, "output": 0.60, "cached_input": 0.075},
    "my-model": [1.0, 3.0],            # [input, output] also works
})
```

```json
{
  "my-model": {"input": 1.0, "output": 3.0, "cached_input": 0.25},
  "claude-x": {"input": 3.0, "output": 15.0, "cache_write": 3.75, "provider": "anthropic"}
}
```

```bash
export CRASHLAB_PRICES=./prices.json
```

A model that is not in any table still shows its tokens, but no cost (`?`). Costs are
never guessed. Calls to local servers (Ollama, vLLM, LM Studio on localhost) cost $0.
These are list-price estimates, not your bill.

## Where to see it

- `crashlab show RUN`: tokens and cost for the run, and the cost of each step
- `crashlab ls`: a cost column per run
- `crashlab stats`: total cost and tokens, and a breakdown by model (calls, input / output tokens, cost)
- `crashlab view`: tokens and cost per run and per step in the web viewer

## Budget guard

Stop a run once it goes over a cost budget:

```python
with crashlab.record("refund-bot", max_cost_usd=1.0):
    run_agent(...)
```

or set `CRASHLAB_MAX_COST_USD=1.0` for every recorded run. After an LLM call that takes
the run's known cost over the budget, crashlab records a critical `budget` finding and
raises `crashlab.CircuitBreakerError` with a message like
`cost budget exceeded: this run has spent about $1.000123, over max_cost_usd=$1.000000`.
The run is stored with `status="error"` and `outcome="fail"`, even if your code catches
the error. The next LLM or tool call is stopped too.

Calls whose cost is unknown (no usage reported, or an unpriced model) are not counted
toward the budget. The guard only applies while recording, not during replay or forks.
For checks after the run, see [budgets-and-flakes.md](budgets-and-flakes.md); for live
limits on every call, see `crashlab.guard(max_cost_usd=...)`.
