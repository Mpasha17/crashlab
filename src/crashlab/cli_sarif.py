"""``crashlab sarif``: write a SARIF 2.1.0 log of findings from stored runs."""

from __future__ import annotations

from pathlib import Path

import typer

from .cli import _console, _e, app
from .store import RunNotFoundError, Store


@app.command("sarif")
def sarif_cmd(
    run_refs: list[str] | None = typer.Argument(  # noqa: B008
        None, help="Run ids / prefixes / 'last' (default: last)."
    ),
    all_runs: bool = typer.Option(False, "--all", help="Convert every stored run (newest first)."),
    name: str | None = typer.Option(None, "--name", help="With --all: only this agent."),
    output: Path | None = typer.Option(  # noqa: B008
        None,
        "--output",
        "-o",
        help="SARIF file to write (required unless printing annotations only).",
        metavar="PATH",
    ),
    github_annotations: bool = typer.Option(
        False,
        "--github-annotations",
        help="Print GitHub Actions workflow commands for each result and append a "
        "table to $GITHUB_STEP_SUMMARY when that variable is set.",
    ),
) -> None:
    """Write a SARIF 2.1.0 log of findings from stored runs.

    Converts runtime findings, failed @crashlab.check oracles, declarative rule
    violations and guard interventions into a SARIF 2.1.0 file that GitHub code
    scanning and the VS Code SARIF viewer can open. --github-annotations prints
    workflow commands GitHub Actions turns into PR annotations.
    """
    from .sarif import apply_cli_outputs, build_sarif

    console = _console()
    if output is None and not github_annotations:
        console.print("[red]pass --output PATH or --github-annotations[/]")
        raise typer.Exit(code=2)
    store = Store()
    if all_runs:
        refs = [r["run_id"] for r in store.list_runs(limit=None, name=name)]
        if not refs:
            what = f" named {name!r}" if name else ""
            console.print(f"[red]no runs{what} in {_e(store.root)}[/]")
            raise typer.Exit(code=2)
    else:
        refs = list(run_refs or ["last"])
    runs = []
    for ref in refs:
        try:
            runs.append(store.load_run(ref))
        except RunNotFoundError as exc:
            console.print(f"[red]{_e(exc)}[/]")
            raise typer.Exit(code=2) from exc
    log = build_sarif(runs, automation_id="crashlab/sarif")
    apply_cli_outputs(
        log,
        sarif_path=output,
        github_annotations=github_annotations,
        echo=lambda msg: console.print(msg.replace(str(output), _e(output), 1) if output else msg),
    )
