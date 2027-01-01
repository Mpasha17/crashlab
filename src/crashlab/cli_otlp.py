"""CLI handler for OpenTelemetry exports from the existing export command."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import typer


def handle(
    run_ref: str,
    output: Path | None,
    *,
    send: bool,
    endpoint: str | None,
    headers: list[str] | None,
    content: str | None,
    max_attr_length: int | None,
    service_name: str | None,
    timeout: float | None,
    no_children: bool,
    encoding: str | None = None,
) -> None:
    from .cli import _console, _e
    from .otlp_export import DEFAULT_MAX_ATTR_LENGTH, OTLPExportError, export_otlp
    from .store import RunNotFoundError, Store

    store = Store()
    options: dict[str, Any] = {
        "store": store,
        "include_children": not no_children,
        "content": content or "tools",
        "max_attr_length": DEFAULT_MAX_ATTR_LENGTH if max_attr_length is None else max_attr_length,
        "service_name": service_name,
    }
    try:
        run = store.load_run(run_ref)
        if send:
            result = export_otlp(
                run,
                endpoint=endpoint,
                headers=headers or None,
                timeout=10.0 if timeout is None else timeout,
                encoding=encoding,
                **options,
            )
            _console().print(
                f"exported {run.run_id} ({result['spans']} spans) -> {_e(result['endpoint'])}",
                soft_wrap=True,
            )
        else:
            dest = output or Path(f"{run.run_id}.otlp.json")
            export_otlp(run, path=dest, **options)
            _console().print(
                f"exported {run.run_id} (otlp-json) -> {_e(dest)}",
                soft_wrap=True,
            )
    except (RunNotFoundError, OTLPExportError, OSError) as exc:
        _console(stderr=True).print(f"[red]{_e(exc)}[/]", soft_wrap=True)
        raise typer.Exit(code=1) from None
