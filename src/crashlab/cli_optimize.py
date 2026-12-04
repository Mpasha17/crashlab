"""``crashlab optimize``: turn recorded runs into concrete cost and latency savings."""

from __future__ import annotations

import json
from pathlib import Path

import typer
from rich.text import Text

from .cli import Table, _console, _e, app
from .store import RunNotFoundError, Store


def _fail(msg: str, as_json: bool, code: int = 2) -> typer.Exit:
    if as_json:
        typer.echo(json.dumps({"ok": False, "error": msg, "recommendations": []}, indent=2))
    else:
        _console(stderr=True).print(f"[red]{_e(msg)}[/]")
    return typer.Exit(code=code)


def _usd(value: float) -> str:
    if value == 0:
        return "-"
    return f"${value:.4f}" if abs(value) < 1 else f"${value:,.2f}"


def _ms(value: float) -> str:
    if value <= 0:
        return "-"
    return f"{value / 1000:.1f}s" if value >= 1000 else f"{value:.0f}ms"


def _conf(value: float) -> Text:
    label, style = (
        ("high", "green")
        if value >= 0.7
        else ("medium", "yellow")
        if value >= 0.4
        else ("low", "dim")
    )
    return Text(f"{label} {value:.2f}", style=style)


@app.command("optimize")
def optimize_cmd(
    runs: list[str] | None = typer.Argument(  # noqa: B008
        None, help="Run ids, unique prefixes or 'last'. Default: every run in the store."
    ),
    since: str | None = typer.Option(
        None, "--since", help="Only runs started within 30m / 2h / 7d / 1w or after a date."
    ),
    name: str | None = typer.Option(None, "--name", help="Only runs of this agent name."),
    kind: list[str] | None = typer.Option(  # noqa: B008
        None, "--kind", "-k", help="Only this kind of recommendation. Repeatable."
    ),
    min_savings: float = typer.Option(
        0.0,
        "--min-savings",
        help="Hide recommendations saving less than this many USD per 1k runs.",
    ),
    write_patch: Path | None = typer.Option(  # noqa: B008
        None,
        "--write-patch",
        help="Write the suggested patches (model swaps, max_tokens) to this file "
        "(.json, or .yaml) for crashlab verify / repair / fork --patch.",
    ),
    limit: int = typer.Option(30, "--limit", "-n", help="Rows to print (0 = all)."),
    as_json: bool = typer.Option(False, "--json", help="Print the report as JSON."),
) -> None:
    """Find where agent runs waste money and time, with an estimated saving for each fix.

    Reads recorded runs and recommends: caching repeated calls and stable prompt
    prefixes, trimming oversized context and unused tool schemas, cheaper models for
    simple steps, parallel tool calls, fewer retries and a tighter max_tokens. Savings
    are priced from the recording (USD per run and per 1,000 runs, latency per run);
    model swaps and max_tokens come with a patch you can test with crashlab verify.
    Nothing is called or changed. Exit 0, or 2 on a bad option or unknown run.
    """
    from .optimize import KINDS, combined_patch, scan_optimize

    if since:
        from ._runscan import parse_since

        try:
            parse_since(since)
        except ValueError as exc:
            raise _fail(str(exc), as_json) from exc
    bad = [k for k in kind or [] if k not in KINDS]
    if bad:
        raise _fail(f"--kind must be one of {', '.join(KINDS)}", as_json)
    store = Store()
    source: object = store
    if runs:
        loaded = []
        for ref in runs:
            try:
                loaded.append(store.load_run(ref))
            except RunNotFoundError as exc:
                raise _fail(str(exc), as_json) from exc
        source = loaded
    try:
        report = scan_optimize(
            source, since=since, name=name, min_savings=min_savings, kinds=kind or None
        )
    except ValueError as exc:
        raise _fail(str(exc), as_json) from exc

    written = None
    skipped: list[str] = []
    if write_patch is not None:
        patches, skipped = combined_patch(report.recommendations)
        if len(patches):
            text = patches.to_json(indent=2) + "\n"
            if write_patch.suffix.lower() in (".yaml", ".yml"):
                try:
                    import yaml

                    text = yaml.safe_dump(json.loads(patches.to_json()), sort_keys=False)
                except ImportError:
                    raise _fail("writing .yaml needs PyYAML; use a .json path", as_json) from None
            write_patch.parent.mkdir(parents=True, exist_ok=True)
            write_patch.write_text(text, encoding="utf-8")
            written = str(write_patch)

    if as_json:
        data = report.to_dict()
        data["ok"] = True
        data["patch_file"] = written
        data["patch_skipped"] = skipped
        typer.echo(json.dumps(data, indent=2, default=str))
        return
    _print(report, limit, written, skipped, write_patch is not None)


def _print(report, limit: int, written: str | None, skipped: list[str], asked: bool) -> None:
    console = _console()
    recs = report.recommendations
    if not report.runs_analyzed:
        console.print("No runs to analyze.")
        return
    if not recs:
        console.print(f"No savings found in {report.runs_analyzed} runs.")
        return
    shown = recs if limit <= 0 else recs[:limit]
    table = Table(title="crashlab optimize", title_justify="left")
    table.add_column("#", justify="right", no_wrap=True)
    table.add_column("kind", no_wrap=True)
    table.add_column("recommendation", overflow="fold")
    table.add_column("per run", justify="right", no_wrap=True)
    table.add_column("per 1k runs", justify="right", no_wrap=True)
    table.add_column("faster", justify="right", no_wrap=True)
    table.add_column("conf", no_wrap=True)
    table.add_column("patch", no_wrap=True)
    for i, r in enumerate(shown, 1):
        table.add_row(
            str(i),
            r.kind.replace("_", " "),
            Text.from_markup(
                f"{_e(r.title)}\n[dim]{_e(r.agent)}: {r.runs} run(s), evidence "
                f"{_e(', '.join(r.evidence[:2]))}[/]"
            ),
            _usd(r.est_savings_usd),
            _usd(r.est_savings_per_1k_runs),
            _ms(r.est_latency_ms),
            _conf(r.confidence),
            "yes" if r.patch else "",
        )
    table.add_section()
    table.add_row(
        "", Text("total", style="bold"), Text("sum of the rows; they can overlap", style="dim"),
        Text(_usd(report.total_savings_usd), style="bold"),
        Text(_usd(report.total_savings_per_1k_runs), style="bold"),
        Text(_ms(report.total_latency_ms), style="bold"), "", "",
    )  # fmt: skip
    console.print(table)
    more = f" (showing {len(shown)})" if len(shown) < len(recs) else ""
    console.print(
        f"{len(recs)} recommendations{more} from {report.runs_analyzed} runs; "
        f"est. {_usd(report.total_savings_per_1k_runs)} saved per 1,000 runs"
    )
    for r in shown[:3]:
        if r.detail:
            console.print(f"[dim]- {_e(r.title)}: {_e(r.detail)}[/]")
    if written:
        console.print(
            f"Wrote patch to {written}; test it with: crashlab verify RUN --patch {written}"
        )
    elif asked:
        console.print("No recommendation has a patch to write.")
    if skipped:
        console.print(f"[dim]Left out of the patch (would overwrite another): {len(skipped)}[/]")
    if report.unreadable:
        console.print(f"[dim]{len(report.unreadable)} unreadable runs skipped[/]")
