# crashlab for Node.js (TypeScript)

First cut of a TypeScript SDK for [crashlab](https://github.com/Mpasha17/crashlab). It records AI agent runs from Node.js in the **same on-disk format** as the Python library, so the Python CLI (`crashlab ls`, `show`, `diagnose`, ...) can read, inspect and diagnose runs recorded by JavaScript agents.

- Node 18+, ESM and CommonJS, TypeScript types included, no runtime dependencies.
- Not published to npm yet. Build it from this folder: `cd js && npm install && npm run build`.

## Quickstart

```ts
import OpenAI from "openai";
import { record, replay, wrap, tool } from "crashlab";

const client = wrap(new OpenAI());

const getWeather = tool(
  async ({ city }: { city: string }) => ({ city, temp: 21 }),
  { name: "get_weather" },
);

async function agent(question: string) {
  const messages: any[] = [{ role: "user", content: question }];
  const r = await client.chat.completions.create({ model: "gpt-4o-mini", messages });
  // ... run tool calls with getWeather(...), ask again ...
  return r.choices[0].message.content;
}

await record("weather-agent", () => agent("weather in Paris?"), { input: { q: "weather in Paris?" } });

// strict replay: recorded LLM and tool results are served, no network, tools do not run
await replay("last", () => agent("weather in Paris?"));
```

Then, in the same directory:

```bash
crashlab ls
crashlab show last
crashlab diagnose last
```

## API

| Function | What it does |
| --- | --- |
| `record(name, fn, options?)` | Runs `fn(run)` inside a recorded run (async context via `AsyncLocalStorage`) and returns its result. `options`: `input`, `dir`, `tags`. `run.output = ...` sets the output; otherwise the return value is used. Errors are recorded and rethrown. |
| `wrap(client, options?)` | Wraps an `openai` client (`chat.completions.create`, `responses.create`) or an `@anthropic-ai/sdk` client (`messages.create`), including `stream: true`. Returns a proxy; the client is not modified. Outside `record`/`replay` calls pass straight through. |
| `tool(fn, { name })` | Wraps a tool function so each call is an `execute_tool` step. Sync and async functions. |
| `replay(runRef, fn, options?)` | Strict replay of a recorded run (`"last"`, an id or a unique prefix). Returns `{ result, runId, sourceRunId }`. Throws `DivergenceError` if a call does not match the recording or recorded steps are never made. `checkOutput: true` also compares the output. |
| `load(ref?, dir?)` | Loads a run with its steps. |
| `currentRun()` | The active run context, if any. |
| `redact(value)` | The secret redaction applied on save. |

The store directory is `options.dir`, else `$CRASHLAB_DIR`, else `./.crashlab`.

## On-disk format

Writes `.crashlab/runs/<run_id>/run.json`, `cassette.jsonl` (one line per step, `seq`/`op`/`hash` keys) and the `index.sqlite` index, with the same normalized request/response shapes, request hashes (verified equal to Python's) and ULID run ids as Python crashlab. JS runs are tagged `js`.

The index is written with `node:sqlite` on Node 22.13+, otherwise through `python3`'s stdlib `sqlite3` (the Python CLI needs Python anyway). If neither exists, runs are still written as JSON files but will not show in `crashlab ls`. `CRASHLAB_JS_SQLITE=node|python|none` forces a backend.

Secrets are redacted on save with the same key names and value patterns as Python (API keys, bearer tokens, auth headers, URL passwords, ...).

## Supported / not yet

Supported: recording, strict replay in JS, OpenAI chat completions and Responses, Anthropic messages, streaming for all three, tools, errors, redaction.

Not yet: Python-side replay of JS runs (a JS run has no Python entry point), forks/patches, runtime checks and findings (JS runs are saved with no findings), cost estimates (`cost_usd` is left empty; the Python CLI can still price known models when it reads the steps), `chat.completions.parse`, the Responses `stream()` helper, Anthropic `messages.stream()`, embeddings, custom redaction config from Python.

Replayed streams yield the chunks that were recorded (stored on the step as `crashlab.js.stream.chunks`); if they are missing, simple chunks are rebuilt from the assembled response. Replayed non-streaming responses are plain JSON objects with the same shape as the SDK objects.

## Development

```bash
cd js
npm install
npm test                # build + vitest
CRASHLAB_PY=/path/to/venv/bin/crashlab npm run cross-language
```
