"""``crashlab view``: open recorded runs in a local, read-only web viewer."""

from __future__ import annotations

from pathlib import Path

import typer

from .cli import _console, _e, app
from .store import RunNotFoundError, Store


@app.command("view")
def view_cmd(
    run: str | None = typer.Argument(
        None, help="Run to open first (id, unique prefix or 'last'). Default: the newest run."
    ),
    port: int = typer.Option(8766, "--port", help="Local port (0 picks a free port)."),
    host: str = typer.Option("127.0.0.1", "--host", help="Address to bind (default: localhost)."),
    no_open: bool = typer.Option(False, "--no-open", help="Do not open a browser."),
    export: Path | None = typer.Option(  # noqa: B008
        None,
        "--export",
        help="Write a static single-file HTML report of RUN (or RUN and --with runs) and exit.",
        metavar="OUT.html",
    ),
    with_: list[str] | None = typer.Option(  # noqa: B008
        None,
        "--with",
        help="With --export: also embed this run, so the report can diff them (repeatable).",
    ),
) -> None:
    """Browse recorded runs in the browser: timeline, findings, diagnosis, guard, diffs.

    Starts a local, read-only web server (127.0.0.1 by default) that serves one
    self-contained page, and opens it in your browser. Stop it with Ctrl-C.
    --export OUT.html RUN writes the same page as a static file you can share.
    """
    from .viewer import create_server, export_html

    console = _console(stderr=True)
    store = Store()
    if export is not None:
        if run is None and not with_:
            run = "last"
        refs = ([run] if run else []) + list(with_ or [])
        try:
            ids = [store.resolve_run_id(r) for r in refs]
            out = export_html(store, ids, export)
        except RunNotFoundError as exc:
            console.print(f"[red]{_e(exc)}[/]")
            raise typer.Exit(code=2) from None
        except OSError as exc:
            console.print(f"[red]cannot write {_e(export)}: {_e(exc)}[/]")
            raise typer.Exit(code=2) from None
        _console().print(f"wrote {_e(out)}")
        return
    if with_:
        console.print("[red]--with only works with --export[/]")
        raise typer.Exit(code=2)
    if not 0 <= port <= 65535:
        console.print("[red]--port must be between 0 and 65535[/]")
        raise typer.Exit(code=2)
    fragment = ""
    if run is not None:
        try:
            fragment = "#/run/" + store.resolve_run_id(run)
        except RunNotFoundError as exc:
            console.print(f"[red]{_e(exc)}[/]")
            raise typer.Exit(code=2) from None
    try:
        server = create_server(store, host=host, port=port)
    except OSError as exc:
        console.print(f"[red]cannot bind {_e(host)}:{port}: {_e(exc)}[/]")
        raise typer.Exit(code=2) from None
    bound = server.server_address[1]
    shown = "127.0.0.1" if host in ("0.0.0.0", "") else host
    url = f"http://{shown}:{bound}/{fragment}"
    _console().print(
        f"crashlab view  {url}  (store {_e(store.root)}; read-only; Ctrl-C to stop)",
        soft_wrap=True,
    )
    if host not in ("127.0.0.1", "localhost", "::1"):
        console.print(
            f"[yellow]note: bound to {_e(host)}, so other machines may read your recorded runs[/]"
        )
    if not no_open:
        import webbrowser

        try:
            webbrowser.open(url)
        except Exception as exc:  # opening a browser is a convenience
            console.print(f"[yellow]could not open a browser: {_e(exc)}[/]")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        raise typer.Exit(code=0) from None
    finally:
        server.server_close()
