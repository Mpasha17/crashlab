# SARIF and GitHub code scanning

Export runtime-check findings, failed `@crashlab.check` oracles, declarative
rule violations, guard interventions and eval failures as a [SARIF 2.1.0](https://docs.oasis-open.org/sarif/sarif/v2.1.0/sarif-v2.1.0.html)
log. GitHub code scanning, the VS Code SARIF viewer and most CI UIs can open
the file. `--github-annotations` prints workflow commands that GitHub Actions
turns into pull-request annotations.

Nothing here calls a model.

## Write a log from stored runs

```bash
crashlab sarif last -o crashlab.sarif
crashlab sarif last --output out.sarif --github-annotations
crashlab sarif --all -o fleet.sarif
crashlab check last --sarif crashlab.sarif
crashlab check last --sarif crashlab.sarif --github-annotations
crashlab eval --sarif crashlab.sarif --github-annotations --junit eval-results.xml
```

`crashlab sarif` reads already-stored findings and failed checks. `crashlab
check --sarif` and `crashlab eval --sarif` write the log after grading, so a
fresh `evaluate()` of the runtime detectors is included.

`--github-annotations` prints one `::error file=…,line=…::message` (or
`::warning` / `::notice`) line per result. When `$GITHUB_STEP_SUMMARY` is set,
a Markdown table of the same results is appended there. With `--json`, the
annotation lines go to stderr so they do not mix with the JSON payload.

## Locations and fingerprints

When a step's capture attributes include a code location (`code.filepath` and
`code.lineno`, or the `crashlab.source.file` / `crashlab.source.line` aliases),
the result gets a physical SARIF location (a repo-relative URI and start
line). Otherwise it uses a logical location of `run_id/step/N` (or just
`run_id` when no step is attached).

`partialFingerprints` are stable: the same rule, key and file/line (or, when
there is no file, the same run and step) hash to the same
`primaryLocationLineHash`, so GitHub can match alerts across CI runs.

Severity maps to SARIF levels as `info → note`, `warn → warning`,
`error` and `critical → error`.

## Upload from GitHub Actions

`crashlab init` writes a workflow that grades recorded runs, writes
`crashlab.sarif`, and uploads it with `github/codeql-action/upload-sarif`.
`security-events: write` is required for the upload. A minimal job looks like:

```bash
crashlab eval --checks crashlab_checks.py --sarif crashlab.sarif --github-annotations
```

The matching upload step is `uses: github/codeql-action/upload-sarif@v3` with
`sarif_file: crashlab.sarif`. Use `if: always()` so a failing eval still
uploads the log.

## Python API

```python
from pathlib import Path
from crashlab.sarif import build_sarif, write_sarif, validate_sarif
from crashlab.store import Store

run = Store().load_run("last")
log = build_sarif(run)
problems = validate_sarif(log)
write_sarif(log, Path("crashlab.sarif"))
```

`validate_sarif` is a hand-written structural check (empty list: valid). If
the optional `jsonschema` package is installed it is also run against a
compact schema of the properties crashlab emits.
