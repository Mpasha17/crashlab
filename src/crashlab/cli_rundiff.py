"""Terminal rendering for ``crashlab diff A B --align lcs`` (see :mod:`crashlab.rundiff`)."""

from __future__ import annotations

from typing import Any

from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from .rundiff import AlignedRunDiff, AlignedStep, model_output_text

_KIND_STYLE = {"same": "green", "changed": "yellow", "added": "magenta", "removed": "magenta"}
_KIND_LABEL = {
    "same": "same",
    "changed": "changed",
    "added": "+ added in B",
    "removed": "- removed from A",
}


def _short(value: Any, width: int = 70) -> str:
    from .cli import _short as short

    return short(value, width)


def _cell(step: Any) -> str:
    if step is None:
        return ""
    if step.operation == "execute_tool":
        out = _short(step.result, 50) if step.response else ""
        body = f"{_short(step.args, 40)} -> {out}"
    elif step.operation == "chat":
        body = _short(model_output_text(step).replace("\n", " "), 70)
    else:
        body = _short(step.response, 70)
    if step.error:
        body += f" [{step.error.type.rsplit('.', 1)[-1]}]"
    return f"{step.operation} {step.name}: {body}"


def _idx(value: int | None) -> str:
    return "" if value is None else str(value)


def _err_text(err: dict[str, Any] | None) -> str:
    return f"{err['type']}: {_short(err['message'], 60)}" if err else "-"


def _detail(s: AlignedStep) -> str:
    if s.kind == "changed":
        return "\n\n".join(f"[{k}]\n{v}" for k, v in s.diffs.items())
    side = s.b if s.kind == "added" else s.a
    if side is None:
        return ""
    if side.operation == "execute_tool":
        body = f"args: {_short(side.args, 200)}\nresult: {_short(side.result, 200)}"
    elif side.operation == "chat":
        body = model_output_text(side)[:600]
    else:
        body = _short(side.response, 300)
    if side.error:
        body += f"\nerror: {side.error.type}: {side.error.message}"
    return body


def print_aligned_diff(console: Any, d: AlignedRunDiff, *, full: bool = False) -> None:
    a, b = d.a, d.b
    rc = d.run_changes
    head = Table()
    head.add_column("", style="bold", no_wrap=True)
    head.add_column("A", overflow="fold")
    head.add_column("B", overflow="fold")
    head.add_column("", no_wrap=True)
    head.add_row("name", a.name, b.name, "")
    head.add_row(
        "status",
        a.status,
        b.status,
        Text("changed", style="yellow") if rc["status_changed"] else "",
    )
    head.add_row(
        "outcome",
        a.outcome,
        b.outcome,
        Text("changed", style="yellow") if rc["outcome_changed"] else "",
    )
    if rc["error"][0] or rc["error"][1]:
        head.add_row(
            "error",
            _err_text(rc["error"][0]),
            _err_text(rc["error"][1]),
            Text("changed", style="yellow") if rc["error_changed"] else "",
        )
    c = d.counts
    head.add_row("steps", str(c["a_steps"]), str(c["b_steps"]), "")
    console.print(Text(f"A {a.run_id}  vs  B {b.run_id}  (LCS aligned)", style="bold"))
    console.print(head)

    table = Table(title="aligned steps", title_justify="left")
    table.add_column("A #", justify="right", style="cyan")
    table.add_column("B #", justify="right", style="cyan")
    table.add_column("A", overflow="fold")
    table.add_column("B", overflow="fold")
    table.add_column("", no_wrap=True)
    for s in d.steps:
        label = _KIND_LABEL[s.kind]
        if s.kind == "changed":
            label += " (" + ", ".join(s.changes[:3]) + ")"
        table.add_row(
            _idx(s.a_idx), _idx(s.b_idx), _cell(s.a), _cell(s.b),
            Text(label, style=_KIND_STYLE[s.kind]),
        )  # fmt: skip
    if d.steps:
        console.print(table)

    fd = d.first_divergence
    differing = [s for s in d.steps if not s.same]
    shown = differing if full else ([fd] if fd is not None else [])
    for s in shown:
        title = f"A #{_idx(s.a_idx) or '-'} / B #{_idx(s.b_idx) or '-'}: {s.label()} {s.describe()}"
        if s is fd:
            title = "first divergence - " + title
        console.print(Panel(Text(_detail(s)), title=title, title_align="left"))
    console.print(d.summary())
