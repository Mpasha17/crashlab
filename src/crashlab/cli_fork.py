"""Time travel for ``crashlab fork``: edit the fork step itself (``--set-response``,
``--set-tool-result``), what-if batches, offline stand-ins, ``fork tree`` and
``fork diff``. The ``fork`` command itself lives in :mod:`crashlab.cli` and delegates
here."""

from __future__ import annotations

import importlib
import json
from typing import Any

import typer
from rich.text import Text
from rich.tree import Tree

from .cli import _OUTCOME_STYLE, Table, _console, _e, _short
from .models import Run
from .store import RunNotFoundError, Store


def _load_stand_in(spec: str | None) -> Any:
    if spec is None or spec == "parent":
        return spec
    mod, sep, name = spec.partition(":")
    if not sep or not mod or not name:
        raise typer.BadParameter("--stand-in must be 'parent' or MODULE:FUNCTION")
    try:
        obj = getattr(importlib.import_module(mod), name)
    except (ImportError, AttributeError) as exc:
        raise typer.BadParameter(f"cannot load stand-in {spec!r}: {exc}") from exc
    if not callable(obj):
        raise typer.BadParameter(f"stand-in {spec!r} is not callable")
    return obj


def _json_value(text: str) -> Any:
    try:
        return json.loads(text)
    except ValueError:
        return text  # a bare string result


def _outcome(run: Run) -> Text:
    return Text(run.outcome, style=_OUTCOME_STYLE.get(run.outcome, ""))


def _step_label(step: Any) -> str:
    if step is None:
        return "-"
    return _short(f"{step.operation} {step.name} [{step.source}]", 40)


def _verdict(ok: bool) -> Text:
    return Text("pass", style="green") if ok else Text("fail", style="red")


def time_travel(
    source: Run,
    *,
    at: int,
    patches: Any,
    responses: list[str],
    tool_results: list[str],
    stand_in: str | None,
    live: bool,
    json_out: bool,
    dry_run: bool,
    tools: str,
    allow_live_side_effects: bool,
    store: Store,
) -> None:
    from .patch import PatchError
    from .replay import DivergenceError, ReplayError
    from .timetravel import fork, fork_diff, passed, what_if

    console = _console()
    if live and stand_in:
        raise typer.BadParameter("--live and --stand-in exclude each other")
    responder = _load_stand_in(stand_in)
    edits: list[tuple[str, Any]] = [(f"response-{i + 1}", r) for i, r in enumerate(responses)]
    edits += [
        (f"tool-result-{i + 1}", {"tool_result": _json_value(t)})
        for i, t in enumerate(tool_results)
    ]
    edits = [(lbl, {"response": e} if isinstance(e, str) else e) for lbl, e in edits]
    kwargs: dict[str, Any] = {
        "patch": patches if patches else None,
        "responder": responder,
        "tools": tools,
        "allow_live_side_effects": allow_live_side_effects,
        "store_dir": store.root,
    }
    if dry_run:
        plan = {
            "parent": source.run_id,
            "at": at,
            "edits": [{"label": lbl, "edit": e} for lbl, e in edits],
            "patch": patches.describe() if patches else None,
            "after": "stand-in " + str(stand_in) if stand_in else "live",
        }
        if json_out:
            typer.echo(json.dumps(plan, ensure_ascii=False, default=str, indent=2))
        else:
            console.print(
                f"would fork {source.run_id} at step {at}: "
                + _e(json.dumps(plan["edits"], default=str))
            )
        return
    try:
        if len(edits) > 1:
            batch = what_if(source, at=at, edits=dict(edits), **kwargs)
        else:
            child = fork(source, at=at, edit=edits[0][1] if edits else None, **kwargs)
    except DivergenceError as err:
        console.print(f"[red]fork prefix diverged:[/] {_e(err)}")
        raise typer.Exit(code=1) from err
    except (ReplayError, PatchError, ValueError) as err:
        console.print(f"[red]cannot fork:[/] {_e(err)}")
        raise typer.Exit(code=2) from err
    if len(edits) > 1:
        if json_out:
            typer.echo(json.dumps(batch.to_dict(), ensure_ascii=False, default=str, indent=2))
            return
        table = Table(title=f"what-if at step {at} of {source.run_id}", title_justify="left")
        for col in ("edit", "run", "verdict", "outcome", "output"):
            table.add_column(col)
        for row in batch.rows:
            r = row.run
            table.add_row(
                row.label,
                r.run_id if r else "-",
                _verdict(row.passed),
                _outcome(r) if r else Text("error", style="red"),
                _short(r.output if r else row.error, 60),
            )
        console.print(table)
        console.print(_e(batch.summary()))
        return
    d = fork_diff(child, store_dir=store.root)
    if json_out:
        out = d.to_dict()
        out["output"] = child.output
        out["status"] = child.status
        typer.echo(json.dumps(out, ensure_ascii=False, default=str, indent=2))
        return
    for note in (f for f in child.findings if f.kind == "fork"):
        console.print(f"[yellow]note[/] {_e(note.message)}")
    if child.error:
        console.print(
            f"[red]the fork raised[/] {_e(child.error.type)}: "
            + _e(_short(child.error.message, 160))
        )
    console.print(Text("edit: ") + Text(child.patch_description or "none"))
    console.print(
        Text("verdict: ")
        + _verdict(passed(source))
        + Text(" -> ")
        + _verdict(passed(child))
        + Text(f"   output: {_short(child.output, 80)}")
    )
    console.print(_e(d.diff.summary()))
    for line in d.regressions:
        console.print(f"[red]regression[/] {_e(line)}")
    for line in d.improvements:
        console.print(f"[green]improvement[/] {_e(line)}")
    console.print(
        f"fork run [cyan]{child.run_id}[/] (fork of {source.run_id} at step {child.fork_step})  "
        f"lineage: crashlab fork tree {child.run_id}"
    )


def subcommand(which: str, ref: str, *, json_out: bool) -> None:
    from .replay import ReplayError
    from .timetravel import fork_diff, lineage

    console = _console()
    store = Store()
    try:
        rid = store.resolve_run_id(ref)
        if which == "tree":
            root = lineage(rid, store_dir=store.root)
        else:
            d = fork_diff(rid, store_dir=store.root)
    except RunNotFoundError as exc:
        console.print(f"[red]{_e(exc)}[/]")
        raise typer.Exit(code=1) from exc
    except ReplayError as exc:
        console.print(f"[red]{_e(exc)}[/]")
        raise typer.Exit(code=2) from exc
    if which == "tree":
        if json_out:
            typer.echo(json.dumps(root.to_dict(), ensure_ascii=False, default=str, indent=2))
            return

        def label(n: Any) -> Text:
            t = Text(n.run_id, style="bold cyan" if n.run_id == rid else "cyan")
            if n.fork_step is not None:
                t += Text(f" @ step {n.fork_step}")
            t += Text("  ") + Text(n.outcome, style=_OUTCOME_STYLE.get(n.outcome, ""))
            t += Text(f" ({n.status})", style="dim")
            if n.description:
                t += Text("  " + _short(n.description, 70))
            return t

        def grow(tree: Tree, n: Any) -> None:
            for c in n.children:
                grow(tree.add(label(c)), c)

        top = Tree(label(root))
        grow(top, root)
        console.print(top)
        total = sum(1 for _ in root.walk()) - 1
        console.print(f"{total} fork(s) under {root.run_id}")
        return
    if json_out:
        typer.echo(json.dumps(d.to_dict(), ensure_ascii=False, default=str, indent=2))
        return
    from .timetravel import passed

    c, p = d.child, d.parent
    console.print(f"fork [cyan]{c.run_id}[/] of [cyan]{p.run_id}[/] at step {c.fork_step}")
    console.print(Text("edit: ") + Text(c.patch_description or "none"))
    console.print(
        Text("outcome: ") + _outcome(p) + Text(" -> ") + _outcome(c)
        + Text("   verdict: ") + _verdict(passed(p)) + Text(" -> ") + _verdict(passed(c))
    )  # fmt: skip
    console.print(_e(d.diff.summary()))
    table = Table(title="steps", title_justify="left")
    for col in ("step", "parent", "fork", "change"):
        table.add_column(col)
    for sd in d.diff.steps:
        if sd.same:
            continue
        table.add_row(
            str(sd.idx),
            _step_label(sd.a),
            _step_label(sd.b),
            f"{sd.status}: {', '.join(sd.fields)}" if sd.fields else sd.status,
        )
    if table.row_count:
        console.print(table)
    for line in d.regressions:
        console.print(f"[red]regression[/] {_e(line)}")
    for line in d.improvements:
        console.print(f"[green]improvement[/] {_e(line)}")
