# TypeScript / Node.js SDK

`js/` contains a first cut of a crashlab SDK for Node.js. It records agent runs in the same on-disk format as the Python library, so runs recorded by JavaScript agents can be listed, shown and diagnosed with the Python CLI.

See [`js/README.md`](../js/README.md) for install-from-source, the API and the list of supported features.

## How it fits

- Same store: `.crashlab/index.sqlite` plus `.crashlab/runs/<run_id>/run.json` and `cassette.jsonl`.
- Same normalized requests and responses for OpenAI chat completions, OpenAI Responses and Anthropic messages, and the same request hashes, so a step recorded by JS looks like one recorded by Python.
- Same secret redaction on save.
- JS strict replay (`replay(runRef, fn)`) serves recorded LLM and tool results without network access and raises `DivergenceError` on a mismatch. Replaying a JS run from the Python CLI is not supported, because the run has no Python entry point.

## Checks

```bash
cd js
npm install
npm test
CRASHLAB_PY=/workspace/agent-tests/nov13/venv-dev/bin/crashlab npm run cross-language
```

The cross-language script records a run in JS, replays it in JS, then runs `crashlab ls`, `show` and `diagnose --heuristic` on it, loads it through Python's `Store.load_run`, and compares normalization, request hashes and redaction against the Python implementation.

The package is not published to npm.
