"""``crashlab mcp-server``: serve crashlab to coding agents over the Model Context Protocol."""

from __future__ import annotations

import contextlib

import typer

from .cli import _console, app


@app.command("mcp-server")
def mcp_server_cmd(
    store: str | None = typer.Option(
        None, "--store", help="Store directory (default: $CRASHLAB_DIR or ./.crashlab)."
    ),
    allow_exec: bool = typer.Option(
        False,
        "--allow-exec",
        help="Also expose verify_patch and replay_run, which run your agent's code.",
    ),
    print_config: str | None = typer.Option(
        None,
        "--print-config",
        metavar="CLIENT",
        help="Print the config snippet for cursor, claude or codex and exit.",
    ),
) -> None:
    """Let coding agents (Cursor, Claude Code, Codex) debug your agent runs over MCP.

    Speaks the Model Context Protocol on stdin / stdout (newline-delimited JSON-RPC,
    logs on stderr, no extra dependency). Read-only tools: list_runs, show_run, get_step,
    diagnose_run, check_run, diff_runs, triage, search_runs, fleet_stats, anomalies,
    suggest_fix. Secrets are redacted. --allow-exec adds verify_patch and replay_run.
    Exit 0 when the client closes the pipe, 2 on a bad option.
    """
    from .mcp_server import CLIENTS, serve
    from .mcp_server import print_config as render_config

    if print_config is not None:
        if print_config not in CLIENTS:
            _console(stderr=True).print(
                f"[red]--print-config must be one of {', '.join(CLIENTS)}[/]"
            )
            raise typer.Exit(code=2)
        typer.echo(render_config(print_config, store=store, allow_exec=allow_exec))
        return
    with contextlib.suppress(KeyboardInterrupt):
        serve(store, allow_exec=allow_exec)
