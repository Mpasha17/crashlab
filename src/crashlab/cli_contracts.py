"""``crashlab contracts infer`` / ``check`` / ``show``: tool contracts from recorded runs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import typer

from .cli import Table, _console, _e, app
from .store import RunNotFoundError, Store

contracts_app = typer.Typer(
    name="contracts",
    help="Infer tool contracts from recorded runs and flag drift.",
    no_args_is_help=True,
    add_completion=False,
    rich_markup_mode="rich",
)

app.add_typer(
    contracts_app,
    name="contracts",
    help="Infer tool contracts from recorded runs and flag drift.",
    rich_help_panel="Evaluate",
    no_args_is_help=True,
)

_PATH_OPT = typer.Option(
    None, "--contracts", "-c", help="Contracts file (default: <store>/contracts.json or .toml)."
)


def _fail(msg: str, as_json: bool) -> typer.Exit:
    if as_json:
        typer.echo(json.dumps({"ok": False, "error": msg}, indent=2))
    else:
        _console(stderr=True).print(f"[red]{_e(msg)}[/]")
    return typer.Exit(code=2)


def _load(path: Path | None, as_json: bool) -> Any:
    from .contracts import ContractError, Contracts, default_contracts_path

    target = path if path is not None else default_contracts_path(Store())
    if not Path(target).is_file():
        raise _fail(f"no contracts file at {target}: run `crashlab contracts infer` first", as_json)
    try:
        return Contracts.load(target), target
    except ContractError as exc:
        raise _fail(str(exc), as_json) from exc


def _ms(value: float | None) -> str:
    if value is None:
        return "-"
    return f"{value / 1000:.2f}s" if value >= 1000 else f"{value:.0f}ms"


def _type_str(schema: dict[str, Any] | None, depth: int = 0) -> str:
    """One-line summary of a schema: ``{order_id: string, total: number, note?: string}``."""
    if not schema:
        return "-"
    t = schema.get("type")
    names = [t] if isinstance(t, str) else list(t or [])
    parts: list[str] = []
    for n in names:
        if n == "object" and schema.get("properties") and depth < 2:
            req = set(schema.get("required") or [])
            fields = ", ".join(
                f"{k}{'' if k in req else '?'}: {_type_str(v, depth + 1)}"
                for k, v in list(schema["properties"].items())[:8]
            )
            more = len(schema["properties"]) - 8
            parts.append("{" + fields + (f", +{more} more" if more > 0 else "") + "}")
        elif n == "array" and schema.get("items") and depth < 2:
            parts.append(f"[{_type_str(schema['items'], depth + 1)}]")
        else:
            parts.append(n)
    return " | ".join(parts) or "any"


@contracts_app.command("infer")
def contracts_infer(
    out: Path | None = typer.Option(  # noqa: B008
        None, "--out", "-o", help="Write here; .toml for TOML (default: <store>/contracts.json)."
    ),
    name: str | None = typer.Option(None, "--name", help="Only runs of this agent name."),
    limit: int = typer.Option(200, "--limit", "-n", help="Newest runs to read (0 = all)."),
    examples: bool = typer.Option(
        True, "--examples/--no-examples", help="Keep example arguments and results in the file."
    ),
    as_json: bool = typer.Option(False, "--json", help="Print the contracts as JSON."),
) -> None:
    """Infer a contract per tool (argument and result schemas, latency, error rate).

    Reads the tool calls of recorded runs and writes <store>/contracts.json: for each tool
    an argument schema, a result shape schema, p50 / p95 latency, error rate and examples.
    ``crashlab check`` and ``crashlab contracts check`` then flag argument drift,
    result-shape drift, unknown tools and latency regressions. Review the examples before
    committing the file; --no-examples leaves them out. Exit 2 if no run has a tool call.
    """
    from .contracts import infer_contracts

    store = Store()
    path = out if out is not None else store.root / "contracts.json"
    try:
        found = infer_contracts(
            store, name=name, limit=limit or None, path=path, write=False, examples=examples
        )
    except RunNotFoundError as exc:
        raise _fail(str(exc), as_json) from exc
    if not found.tools:
        raise _fail("no tool calls in the recorded runs: nothing to infer", as_json)
    try:
        found.save(path)
    except OSError as exc:
        raise _fail(f"cannot write {path}: {exc}", as_json) from exc
    if as_json:
        typer.echo(json.dumps({"ok": True, "path": str(path), **found.to_json()}, indent=2))
        return
    console = _console()
    console.print(f"wrote {_e(path)}  {len(found.tools)} tool(s) from {found.runs} run(s)")
    _print_table(found, console)


def _print_table(book: Any, console: Any) -> None:
    table = Table(show_header=True, header_style="bold")
    for col in ("tool", "calls", "errors", "p50", "p95", "arguments"):
        table.add_column(col)
    for tc in book.tools.values():
        table.add_row(
            _e(tc.name),
            str(tc.calls),
            f"{tc.error_rate * 100:.0f}%",
            _ms(tc.latency_ms.get("p50")),
            _ms(tc.latency_ms.get("p95")),
            _e(_type_str(tc.arguments)),
        )
    console.print(table)


@contracts_app.command("show")
def contracts_show(
    tool: str | None = typer.Argument(None, help="One tool's full contract (default: all)."),
    contracts: Path | None = _PATH_OPT,
    as_json: bool = typer.Option(False, "--json", help="Print the contracts as JSON."),
) -> None:
    """Show the inferred contracts: schemas, latency, error rate and examples.

    Without a tool name: one row per tool. With one: its argument and result schemas,
    latency percentiles and example values. Exit 2 if there is no contracts file or no such
    tool.
    """
    book, path = _load(contracts, as_json)
    if tool is not None and tool not in book.tools:
        known = ", ".join(sorted(book.tools)) or "none"
        raise _fail(f"no contract for tool {tool!r} (known: {known})", as_json)
    if as_json:
        data = book.to_json()
        if tool is not None:
            data = data["tools"][tool]
        typer.echo(json.dumps(data, indent=2))
        return
    console = _console()
    if tool is None:
        console.print(f"{_e(path)}  {len(book.tools)} tool(s) from {book.runs} run(s)")
        _print_table(book, console)
        return
    tc = book.tools[tool]
    console.print(f"[bold]{_e(tc.name)}[/]  {tc.calls} call(s), {tc.error_rate * 100:.0f}% errors")
    console.print(f"arguments: {_e(_type_str(tc.arguments))}")
    console.print(f"result:    {_e(_type_str(tc.result))}")
    if tc.latency_ms:
        lat = "  ".join(f"{k} {_ms(v)}" for k, v in tc.latency_ms.items())
        console.print(f"latency:   {lat}")
    for i, (a, r) in enumerate(
        zip(tc.examples.get("arguments", []), tc.examples.get("results", []), strict=False), 1
    ):
        console.print(f"example {i}: {_e(json.dumps(a))} -> {_e(json.dumps(r))}")


@contracts_app.command("check")
def contracts_check(
    run_ref: str = typer.Argument("last", help="Run id, unique prefix, or 'last'."),
    contracts: Path | None = _PATH_OPT,
    as_json: bool = typer.Option(False, "--json", help="Print the findings as JSON."),
    fail_on_drift: bool = typer.Option(
        False, "--fail-on-drift", help="Exit 1 when the run drifts from its contracts (CI)."
    ),
) -> None:
    """Flag where a run's tool calls drift from the contracts.

    Compares each tool call of a stored run with <store>/contracts.json and reports
    argument drift, result-shape drift (an upstream API changed), tools the contracts have
    never seen, and latency regressions against the recorded p95. Exit 0 unless
    --fail-on-drift is given and there are findings (1); 2 if the run or the contracts
    file does not exist.
    """
    from .contracts import check_contracts

    book, path = _load(contracts, as_json)
    try:
        run = Store().load_run(run_ref)
    except RunNotFoundError as exc:
        raise _fail(str(exc), as_json) from exc
    findings = check_contracts(run, book)
    code = 1 if (findings and fail_on_drift) else 0
    if as_json:
        typer.echo(
            json.dumps(
                {
                    "ok": not findings,
                    "run_id": run.run_id,
                    "name": run.name,
                    "contracts": str(path),
                    "findings": [f.model_dump(mode="json") for f in findings],
                },
                indent=2,
                default=str,
            )
        )
        raise typer.Exit(code=code)
    console = _console()
    if not findings:
        console.print(f"run {_e(run.run_id)} ({_e(run.name)}) follows its tool contracts")
        return
    console.print(f"{len(findings)} contract finding(s) in run {_e(run.run_id)} ({_e(run.name)})")
    for f in findings:
        steps = ",".join(str(s) for s in f.steps[:8])
        console.print(f"  [yellow]{_e(f.kind)}[/] {_e(f.severity)} step {_e(steps)}")
        console.print(f"    {_e(f.message)}")
    raise typer.Exit(code=code)
