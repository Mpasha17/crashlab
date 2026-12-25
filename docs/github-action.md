# GitHub Action

The composite action at the repository root replays your recorded crashlab failure
cassettes and runs your crashlab checks on every pull request, offline: strict replay,
no network and no API keys. It writes a Markdown job summary, can upload SARIF to
GitHub code scanning, and can post one sticky comment on the pull request.

It reuses existing commands: `pytest --crashlab` for tests written by
`crashlab export-test`, and `crashlab eval` for exported cassettes or the store.

## Exported regression tests (default)

```yaml
# .github/workflows/crashlab.yml
name: crashlab

on:
  pull_request:
  push:
    branches: [main]

permissions:
  contents: read
  pull-requests: write

jobs:
  crashlab:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: Mpasha17/crashlab@main
        with:
          path: tests/crashlab
```

`path: tests/crashlab` is the default folder `crashlab export-test` writes to. With
`mode: auto` (the default), the action runs `pytest --crashlab PATH` when the path
holds `test_*.py` files, and `crashlab eval PATH` otherwise. Replay entry points are
relative to the directory the runs were recorded in, so set `working-directory` if
that is not the repository root.

## Grading cassettes with eval

```yaml
      - uses: Mpasha17/crashlab@main
        with:
          mode: eval
          path: recordings
          checks: crashlab_checks.py
          replay: "true"
          sarif: "true"
```

`replay: "true"` re-runs each cassette offline before grading it. SARIF upload needs
`security-events: write` in the workflow permissions. A failed upload is reported but
does not fail the job.

## Inputs

| Input | Default | Meaning |
|---|---|---|
| `version` | `latest` | crashlab version from PyPI, a pin such as `0.0.8`, `checkout` (the crashlab source the action was loaded from) or `local` (install `.`) |
| `python-version` | `3.12` | Python for `actions/setup-python` |
| `mode` | `auto` | `auto`, `pytest`, `eval` or `command` |
| `path` | `tests/crashlab` if it exists | tests, cassettes, folders or globs |
| `command` | | shell command to run when `mode: command` |
| `args` | | extra arguments appended to pytest or eval |
| `checks` | | eval only: Python file with `@crashlab.check` oracles |
| `replay` | `false` | eval only: replay each cassette offline before grading |
| `working-directory` | `.` | folder to run the check in |
| `fail-on-regression` | `true` | fail the step when the check fails; `false` only reports |
| `sarif` | `false` | write SARIF (eval mode) and upload it to code scanning |
| `github-annotations` | `true` | eval only: print annotations for failures and findings |
| `comment` | `true` | post or update one sticky pull-request comment |
| `github-token` | `github.token` | token for the comment; needs `pull-requests: write` |

The action installs crashlab together with the `openai` and `anthropic` packages. Replaying a cassette recorded through those SDKs needs them installed; without them the pytest plugin skips the exported test instead of failing it, and the check would pass without replaying anything.

## Outputs

`exit-code`, `result` (`passed` or `failed`), `mode`, `summary-file` and `sarif-file`.

## Pull-request comment

On `pull_request` events the action looks for an earlier comment that starts with the
hidden marker `<!-- crashlab-action -->` and updates it, or posts a new one. It only
runs on `pull_request` events. Pull requests from forks get a read-only token, so the
comment is skipped with a notice and the check result still stands. Set
`comment: "false"` to turn it off.

## Summary command

`crashlab ci-summary` builds the Markdown report from a JUnit XML file
(`pytest --junitxml` or `crashlab eval --junit`) and / or `crashlab eval --markdown`:

```bash
crashlab ci-summary --junit junit.xml --mode pytest --exit-code 0 --output summary.md
```

## Pinning

`@main` follows the latest commit. Pin a release tag or a commit SHA if you want a
fixed action version.
