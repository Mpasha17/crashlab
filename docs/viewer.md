# Local web viewer: `crashlab view`

`crashlab view` opens your recorded runs in the browser. It starts a small local,
read-only web server (Python's standard library only, no new dependencies) that serves
one self-contained page: no CDN, no external scripts or fonts.

```bash
crashlab view                 # newest run first, opens the browser
crashlab view 01M57GM9Q5      # open this run (id, unique prefix or 'last')
crashlab view --port 9000 --no-open
crashlab view --export report.html last          # static single-file report
crashlab view --export report.html RUN --with OTHER   # embed two runs, so the report can diff them
```

Stop the server with Ctrl-C.

## What it shows

- **Runs**: the same list as `crashlab ls --json` (newest first), with a filter box.
- **Timeline**: every chat, tool and other step, with a latency bar, input and output,
  tokens, cost, source (live, replayed, cached) and errors with their traceback. Steps
  with findings or errors start expanded.
- **Findings & diagnosis**: the stored diagnosis from `crashlab diagnose` (label,
  failing step, root cause, quoted evidence, proposed fixes). If none is stored, the
  offline heuristic diagnosis is shown and marked "not saved". Below it: checks and
  runtime findings with their evidence.
- **Guard**: the interventions `crashlab.guard` recorded (`crashlab guard-report`),
  plus the run's `guard.*` findings.
- **Diff**: compare the run with any other run, the same comparison as
  `crashlab diff A B`: summary, usage side by side, changed checks and findings, and a
  step-by-step table with the text diff of each differing step.

## Options

| Option | Meaning |
|---|---|
| `--port N` | Port to listen on (default 8766; 0 picks a free port). |
| `--host ADDR` | Address to bind (default `127.0.0.1`). Binding elsewhere lets other machines read your runs. |
| `--no-open` | Do not open a browser. |
| `--export OUT.html` | Write a static report instead of starting the server. |
| `--with RUN` | With `--export`: embed another run too (repeatable). |

## Static export

`--export` writes the same page with the data embedded, so the file works offline
when opened from disk and can be shared. It embeds the chosen run (or the newest run),
any `--with` runs, the run list, and the diffs between the embedded runs. Other runs
appear in the list but their details are not included.

## Safety

- Read-only: the viewer never writes to the store, and never calls a model.
- It shows what is in the store, which is redacted when the run is saved (see
  [bundles and security](bundles-and-security.md)).
- Run content is untrusted. The page escapes every value before rendering it, and in an
  export the embedded JSON escapes `<` so recorded text cannot close the script block.
  The server sends a strict Content-Security-Policy, and on a localhost bind it refuses
  requests with a non-localhost `Host` header.

## JSON endpoints

| Endpoint | Content |
|---|---|
| `GET /api/runs` | The rows of `crashlab ls --json` (without the duplicated `run_json`). |
| `GET /api/runs/<ref>` | One run: steps, checks, findings, diagnosis, guard interventions. |
| `GET /api/diff?a=A&b=B` | The `crashlab diff A B` comparison. |

`crashlab ui` is the older trace explorer; `crashlab view` adds the diagnosis, guard
and export views.
