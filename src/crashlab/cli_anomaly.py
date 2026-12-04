"""``crashlab anomalies``: unusual cost, latency, token and error behaviour across runs."""

from __future__ import annotations

import json

import typer
from rich.text import Text

from .cli import Table, _console, _e, app
from .store import Store

_SEV_STYLE = {"high": "bold red", "medium": "yellow", "low": "dim"}


def _fail(msg: str, as_json: bool, code: int = 2) -> typer.Exit:
    if as_json:
        typer.echo(json.dumps({"ok": False, "error": msg, "anomalies": []}, indent=2))
    else:
        _console(stderr=True).print(f"[red]{_e(msg)}[/]")
    return typer.Exit(code=code)


@app.command("anomalies")
def anomalies_cmd(
    metric: list[str] | None = typer.Option(  # noqa: B008
        None,
        "--metric",
        "-m",
        help="cost, latency, tokens, steps, tool_calls, error_rate, step_latency or "
        "step_tokens. Repeatable. Default: all.",
    ),
    since: str | None = typer.Option(
        None, "--since", help="Only report runs started within 30m / 2h / 7d / 1w or after a date."
    ),
    name: str | None = typer.Option(None, "--name", help="Only runs of this agent name."),
    method: str = typer.Option("mad", "--method", help="mad (median/MAD), zscore or iqr."),
    threshold: float | None = typer.Option(
        None, "--threshold", help="Score cutoff. Default: 3.5 for mad, 3 for zscore, 1.5 for iqr."
    ),
    window: int = typer.Option(
        200, "--window", help="Baseline: each agent's newest N runs (default 200)."
    ),
    direction: str = typer.Option("high", "--direction", help="high, low or both."),
    min_runs: int = typer.Option(8, "--min-runs", help="Skip groups with fewer runs."),
    no_shifts: bool = typer.Option(False, "--no-shifts", help="Skip the change-point check."),
    shift_window: int = typer.Option(
        10, "--shift-window", help="Runs compared with the baseline for a shift (default 10)."
    ),
    limit: int = typer.Option(50, "--limit", "-n", help="Rows to print (0 = all)."),
    as_json: bool = typer.Option(False, "--json", help="Print the report as JSON."),
    fail_on: str | None = typer.Option(
        None,
        "--fail-on",
        help="Exit 1 if any anomaly is at least this severity: low, medium, high.",
    ),
    webhook: str | None = typer.Option(
        None, "--webhook", help="POST each reported anomaly to this URL."
    ),
    webhook_format: str = typer.Option("json", "--webhook-format", help="json, slack or discord."),
) -> None:
    """Find unusually expensive, slow, large or failing runs, shifts and steps in the store.

    Runs are compared with their peers (same agent, model and prompt version) using
    robust median / MAD statistics, so no thresholds need tuning. It also flags sudden
    shifts (the last runs against the baseline before them) and single LLM or tool calls
    far slower or larger than usual. Exit 0 if clean, 1 if an anomaly reaches --fail-on,
    2 on a bad option.
    """
    from .anomaly import SEVERITIES, scan_anomalies, send_alerts

    if fail_on is not None and fail_on not in SEVERITIES:
        raise _fail(f"--fail-on must be one of {', '.join(SEVERITIES)}", as_json)
    if webhook_format not in ("json", "slack", "discord"):
        raise _fail("--webhook-format must be json, slack or discord", as_json)
    if since:
        from ._runscan import parse_since

        try:
            parse_since(since)
        except ValueError as exc:
            raise _fail(str(exc), as_json) from exc
    try:
        report = scan_anomalies(
            Store(),
            metric or None,
            window,
            method,
            threshold,
            since=since,
            name=name,
            direction=direction,
            min_runs=min_runs,
            shifts=not no_shifts,
            shift_window=shift_window,
        )
    except ValueError as exc:
        raise _fail(str(exc), as_json) from exc

    found = report.anomalies
    worst = max((SEVERITIES.index(a.severity) for a in found), default=-1)
    failing = fail_on is not None and worst >= SEVERITIES.index(fail_on)

    if webhook and found:
        from .alerts import WebhookSink

        send_alerts(found, [WebhookSink(webhook, format=webhook_format)])

    if as_json:
        data = report.to_dict()
        data["ok"] = not failing
        data["count"] = len(found)
        typer.echo(json.dumps(data, indent=2, default=str))
    else:
        _print(report, limit)
    if failing:
        raise typer.Exit(code=1)


def _print(report, limit: int) -> None:
    console = _console()
    found = report.anomalies
    if not found:
        if not report.runs_scanned:
            console.print("No runs in the store.")
        elif (
            not any(n >= 1 for n in report.groups.values())
            or report.skipped_groups
            and len(report.skipped_groups) == len(report.groups)
        ):
            console.print(
                f"No anomalies: {report.runs_scanned} runs, but no group has enough runs "
                "to build a baseline (see --min-runs)."
            )
        else:
            console.print(
                f"No anomalies in {report.runs_scanned} runs "
                f"({report.method}, threshold {report.threshold:g})."
            )
        return
    shown = found if limit <= 0 else found[:limit]
    table = Table(title="crashlab anomalies", title_justify="left")
    table.add_column("sev", no_wrap=True)
    table.add_column("kind", no_wrap=True)
    table.add_column("run", no_wrap=True, style="cyan")
    table.add_column("metric", no_wrap=True)
    table.add_column("value", justify="right", no_wrap=True)
    table.add_column("baseline", justify="right", no_wrap=True)
    table.add_column("score", justify="right", no_wrap=True)
    table.add_column("why", overflow="fold")
    from .anomaly import _fmt

    for a in shown:
        table.add_row(
            Text(a.severity, style=_SEV_STYLE.get(a.severity, "")),
            a.kind.replace("_", " "),
            a.run_id,
            a.metric,
            _fmt(a.metric, a.value),
            _fmt(a.metric, a.baseline),
            f"{a.score:+.1f}",
            a.explanation,
        )
    console.print(table)
    counts = {s: sum(a.severity == s for a in found) for s in ("high", "medium", "low")}
    more = f" (showing {len(shown)})" if len(shown) < len(found) else ""
    console.print(
        f"{len(found)} anomalies{more}: {counts['high']} high, {counts['medium']} medium, "
        f"{counts['low']} low, across {report.runs_scanned} runs"
    )
    if report.unreadable:
        console.print(f"[dim]{len(report.unreadable)} unreadable runs skipped[/]")
