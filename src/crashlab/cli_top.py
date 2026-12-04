"""``crashlab top``: a live htop-style dashboard of agent runs."""

from __future__ import annotations

import json
import time

import typer

from .cli import _console, _e, app
from .store import Store


@app.command("top")
def top_cmd(
    refresh: float = typer.Option(1.0, "--refresh", help="Seconds between redraws."),
    window: str = typer.Option("1h", "--window", help="Look back this far: 90s, 15m, 1h, 2d."),
    name: str | None = typer.Option(None, "--name", help="Only runs of this agent name."),
    once: bool = typer.Option(False, "--once", help="Print one frame and exit."),
    as_json: bool = typer.Option(False, "--json", help="Print one snapshot as JSON and exit."),
    recent: int = typer.Option(15, "--recent", "-n", help="Finished runs to list."),
) -> None:
    """Live terminal dashboard of agent runs: active runs, fleet totals and top failing agents.

    Like htop for your agents: runs in progress with their step count, cost and last step,
    runs per minute, pass rate, cost per hour, p50 / p95 latency, the latest findings and
    the anomaly and guard-violation counts. Ctrl-C quits. --once prints a single frame,
    --json one snapshot as JSON. Exit 0, or 2 on a bad option.
    """
    from .top import parse_window, render, snapshot

    console = _console()
    if refresh <= 0:
        console.print("[red]--refresh must be > 0[/]")
        raise typer.Exit(code=2)
    try:
        parse_window(window)
    except ValueError as exc:
        console.print(f"[red]{_e(exc)}[/]")
        raise typer.Exit(code=2) from None
    store = Store()

    if as_json:
        state = snapshot(store, window=window, name=name, recent=recent)
        typer.echo(json.dumps(state.to_dict(), indent=2, default=str))
        return
    if once:
        console.print(render(snapshot(store, window=window, name=name, recent=recent)))
        return

    from rich.live import Live

    frame = 0
    anomalies: int | None = None
    try:
        with Live(console=console, refresh_per_second=4, screen=console.is_terminal) as live:
            while True:
                # the anomaly scan reads many runs, so redo it every 10th frame only
                state = snapshot(
                    store, window=window, name=name, recent=recent, with_anomalies=frame % 10 == 0
                )
                if state.anomaly_count is None:
                    state.anomaly_count = anomalies
                else:
                    anomalies = state.anomaly_count
                live.update(render(state))
                frame += 1
                time.sleep(refresh)
    except KeyboardInterrupt:
        pass
