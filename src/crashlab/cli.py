"""``crashlab`` command line: ``ls``, ``show``, ``search``, ``cluster``, ``tag``, ``rm``,
``prune``, ``replay``, ``check``, ``diagnose``, ``fix``, ``report``, ``fork``, ``diff``,
``eval``, ``sweep``, ``rules``, ``simulate``, ``baseline``,
``export``, ``import``, ``bundle``, ``unbundle``, ``audit-secrets``, ``redact-run``,
``doctor``, ``init``, ``profile``, ``context``, ``audit-tools``."""

from __future__ import annotations

import json
import os
import re
import sys

if __name__ == "__main__":
    sys.modules.setdefault("crashlab.cli", sys.modules[__name__])
from datetime import datetime
from pathlib import Path
from typing import Any

import typer
from rich import box
from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table as _RichTable
from rich.text import Text

from ._isotime import parse_iso
from ._version import __version__
from .models import SEVERITY_RANK, CheckResult, Diagnosis, Finding, Run, Step
from .store import ENV_DIR, RunNotFoundError, Store


class Table(_RichTable):
    """Plain strings in cells are recorded data (tool output, LLM text, reasons), never
    markup: Rich would eat ``[budget]`` or ``[/]`` in them."""

    def add_row(self, *renderables, **kwargs):  # type: ignore[no-untyped-def,override]
        cells = [Text(r) if isinstance(r, str) else r for r in renderables]
        return super().add_row(*cells, **kwargs)


def _e(value: object) -> str:
    """Escape recorded data interpolated into a markup string."""
    return escape(str(value))


app = typer.Typer(
    name="crashlab",
    help="Crash-test your AI agents. Inspect, replay, check, fork and diff recorded agent runs.",
    no_args_is_help=True,
    add_completion=False,
    rich_markup_mode="rich",
)

_STATUS_STYLE = {"ok": "green", "error": "red", "running": "yellow", "interrupted": "magenta"}
_OUTCOME_STYLE = {"pass": "green", "fail": "red", "unknown": "dim"}
_CHECK_STYLE = {"pass": "green", "fail": "red", "error": "red"}
_SEV_STYLE = {"info": "dim", "warn": "yellow", "error": "red", "critical": "bold red"}
_SEVERITIES = ("info", "warn", "error", "critical")


def _cost_text(value: float | None) -> str:
    if value is None:
        return "?"
    return "$0" if value == 0 else f"${value:.4f}" if value >= 0.0001 else f"${value:.6f}"


def _findings_table(findings: list[Finding], title: str = "runtime findings") -> Table:
    table = Table(title=title, title_justify="left", show_header=False, box=None)
    table.add_column("severity", no_wrap=True)
    table.add_column("kind", style="bold", no_wrap=True)
    table.add_column("steps", no_wrap=True, style="cyan")
    table.add_column("message", overflow="fold")
    for f in sorted(findings, key=lambda f: (-f.rank, f.step if f.step is not None else -1)):
        steps = (
            ",".join(str(i) for i in f.steps)
            if f.steps
            else ("-" if f.step is None else str(f.step))
        )
        msg = Text(f.message)
        if f.stopped_run:
            msg = Text("STOPPED THE RUN: ", style="bold red") + msg
        if f.evidence:
            q = f.evidence[0]
            quote = " ".join(q.quote.split())[:90]
            msg += Text(f"\n  step {q.step_idx} {q.field}: ", style="dim") + Text(
                repr(quote), style="dim"
            )
        table.add_row(Text(f.severity, style=_SEV_STYLE.get(f.severity, "")), f.kind, steps, msg)
    return table


def _console(stderr: bool = False) -> Console:
    # rich answers 80x25 on TERM=dumb (CI, editors, agent shells) and ignores COLUMNS,
    # unless both width and height are given
    cols, lines = os.environ.get("COLUMNS", ""), os.environ.get("LINES", "")
    if cols.isdigit() and int(cols) > 0:
        return Console(stderr=stderr, width=int(cols), height=int(lines) if lines.isdigit() else 25)
    return Console(stderr=stderr)


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"crashlab {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: bool = typer.Option(
        False, "--version", "-V", callback=_version_callback, is_eager=True, help="Show version."
    ),
    store_dir: str | None = typer.Option(
        None, "--dir", help=f"Store directory (default: ${ENV_DIR} or ./.crashlab)."
    ),
) -> None:
    """Crash-test your AI agents."""
    if store_dir:
        os.environ[ENV_DIR] = store_dir


def _local_time(value: str | datetime | None) -> str:
    if not value:
        return "-"
    # Python 3.10's fromisoformat() takes no "Z" and only 3 or 6 fraction digits
    dt = value if isinstance(value, datetime) else parse_iso(str(value))
    return dt.astimezone().strftime("%Y-%m-%d %H:%M:%S")


def _short(value: Any, width: int = 60) -> str:
    if value is None:
        return ""
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
    text = " ".join(text.split())
    return text if len(text) <= width else text[: width - 1] + "…"


@app.command("ls")
def ls(
    limit: int = typer.Option(20, "--limit", "-n", help="Max runs to show (0 = all)."),
    name: str | None = typer.Option(None, "--name", help="Only runs of this agent name."),
    flagged: bool = typer.Option(
        False, "--flagged", "-f", help="Only runs with runtime-check findings."
    ),
    min_severity: str = typer.Option(
        "warn", "--min-severity", help="With --flagged: info, warn, error or critical."
    ),
    trace: str | None = typer.Option(
        None, "--trace", help="Only runs of the trace of this run (linked runs, any of them)."
    ),
    tag: str | None = typer.Option(None, "--tag", help="Only runs with this tag."),
    as_json: bool = typer.Option(False, "--json", help="Print the runs as a JSON array."),
) -> None:
    """List recorded runs, newest first."""
    console = _console()
    store = Store()
    if min_severity not in _SEVERITIES:
        console.print(f"[red]--min-severity must be one of {', '.join(_SEVERITIES)}[/]")
        raise typer.Exit(code=2)
    trace_id = trace_of(store, trace) if trace else None
    rows = store.list_runs(
        limit=limit or None,
        name=name,
        flagged=min_severity if flagged else None,
        trace=trace_id,
        tag=tag,
    )
    if as_json:  # machine-readable: always a JSON array ([] when nothing matches)
        typer.echo(json.dumps(rows, indent=2, ensure_ascii=False, default=str))
        if not rows and trace_id:
            raise typer.Exit(code=1)
        return
    if not rows and trace_id:
        console.print(f"No runs in trace {_e(trace_id)} in [bold]{_e(store.root)}[/].")
        raise typer.Exit(code=1)
    if not rows:
        if tag:
            what = f"runs tagged {tag!r}"
        elif flagged:
            what = "flagged runs"
        else:
            what = "runs recorded yet"
        console.print(f"No {what} in [bold]{_e(store.root)}[/].")
        return
    narrow = console.width < 130
    id_len = _unique_prefix_len(r["run_id"] for r in store.list_runs()) if narrow else 0
    table = Table(
        title=f"crashlab runs ({store.root})",
        title_justify="left",
        box=None if narrow else box.HEAVY_HEAD,
        pad_edge=not narrow,
        header_style="bold underline" if narrow else "table.header",
    )
    # id and the small columns never wrap; name wraps. On a narrow terminal the id is
    # shortened to the shortest prefix unique in the store (any command accepts it) and
    # the tokens column is dropped, so 80 columns stay readable.
    table.add_column("id", no_wrap=True, style="cyan")
    table.add_column("name", min_width=8)
    table.add_column("status", no_wrap=True)
    table.add_column("outcome", no_wrap=True)
    table.add_column("steps", justify="right", no_wrap=True)
    if not narrow:
        table.add_column("tokens", justify="right", no_wrap=True)
    table.add_column("cost", justify="right", no_wrap=True)
    table.add_column("findings", no_wrap=True)
    table.add_column("started", no_wrap=True)
    for r in rows:
        sev = r.get("max_severity")
        found = (
            Text(f"{r['flag_count']} {sev}", style=_SEV_STYLE.get(sev or "", ""))
            if (r.get("flag_count"))
            else Text("")
        )
        cells: list[Any] = [
            r["run_id"][:id_len] if narrow else r["run_id"],
            r["name"] + _relation_suffix(r),
            Text(r["status"], style=_STATUS_STYLE.get(r["status"], "")),
            Text(r["outcome"], style=_OUTCOME_STYLE.get(r["outcome"], "")),
            str(r["steps"]),
        ]
        if not narrow:
            cells.append(str(r["total_tokens"]))
        cells += [
            _cost_text(r.get("cost_usd")) if r.get("cost_usd") is not None else "",
            found,
            # MM-DD HH:MM[:SS], local time
            _local_time(r["started_at"])[5:16] if narrow else _local_time(r["started_at"])[5:],
        ]
        table.add_row(*cells)
    console.print(table)


def _unique_prefix_len(run_ids: Any, minimum: int = 10) -> int:
    """Shortest prefix length (at least ``minimum``) that tells all ``run_ids`` apart."""
    ids = sorted(set(run_ids))
    need = minimum
    for a, b in zip(ids, ids[1:], strict=False):
        common = 0
        while common < min(len(a), len(b)) and a[common] == b[common]:
            common += 1
        need = max(need, common + 1)
    return need


def _relation_suffix(row: dict[str, Any]) -> str:
    if row.get("replay_of"):
        return " (replay)"
    if row.get("parent_run_id"):  # index column for Run.forked_from
        return f" (fork@{row.get('fork_at')})"
    return ""


_SHORT_OP = {"execute_tool": "tool", "invoke_agent": "agent"}
_SOURCE_MARK = {"cassette": " ↺", "patched": " ✎", "blocked": " ⊘", "fake": " ◇"}


def _part_text(part: dict[str, Any], width: int) -> str:
    t = part.get("type")
    if t == "text":
        return _short(part.get("content"), width)
    if t == "tool_call":
        return f"→ {part.get('name')}({_short(part.get('arguments'), 40)})"
    if t == "tool_call_response":
        return _short(part.get("response"), width)
    if t in ("image", "audio", "file"):
        return f"[{t}]"
    return f"[{t}]"


def _message_text(msg: Any, width: int) -> str:
    if not isinstance(msg, dict):
        return _short(msg, width)
    if "parts" not in msg:  # day-1 cassette shape
        return f"{msg.get('role', '?')}: {_short(msg.get('content'), width)}"
    body = " ".join(_part_text(p, width) for p in msg.get("parts") or [])
    return f"{msg.get('role', '?')}: {_short(body, width)}"


def _step_io(step: Step) -> tuple[str, str]:
    if step.operation == "chat":
        msgs = step.request.get("messages") or []
        inp = _message_text(msgs[-1], 50) if msgs else ""
        resp = step.response or {}
        calls = resp.get("tool_calls") or []
        if calls:
            out = "; ".join(f"→ {c.get('name')}({_short(c.get('arguments'), 40)})" for c in calls)
        else:
            out = ""
            for m in resp.get("messages") or []:
                if "parts" in m:
                    out = _short(
                        "".join(p.get("content") or "" for p in m["parts"] if p["type"] == "text"),
                        60,
                    )
                else:
                    out = _short(m.get("content"), 60)
                if out:
                    break
            reason = resp.get("finish_reason")
            if reason not in (None, "stop"):
                out += f" [{reason}]"
        if step.attributes.get("crashlab.stream"):
            out += " (stream" + (
                ")" if step.attributes.get("crashlab.stream.complete", True) else ", incomplete)"
            )
        fault = step.attributes.get("crashlab.fault")
        if isinstance(fault, dict) and fault.get("kind"):
            out += f" [fault:{fault['kind']}]"
        return inp, out
    if step.operation in ("execute_tool", "invoke_agent"):
        out = _short(step.result, 60) if step.response else ""
        if step.error is not None and not out:
            out = _short(step.error.message, 60)
        fault = step.attributes.get("crashlab.fault")
        if isinstance(fault, dict) and fault.get("kind"):
            out = (out + " " if out else "") + f"[fault:{fault['kind']}]"
        return _short(step.args, 50), out
    return _short(step.request, 50), _short(step.response, 60)


def trace_of(store: Store, ref: str) -> str:
    """The trace id of run ``ref`` (an id, prefix or 'last'); ``ref`` itself when no
    stored run matches (a trace id passed down from a process with another store)."""
    try:
        return store.load_run(ref).trace_id
    except RunNotFoundError:
        return ref


def _resolve(store: Store, ref: str) -> Run:
    try:
        return store.load_run(ref)
    except RunNotFoundError as exc:
        _console().print(f"[red]{_e(exc)}[/]")
        raise typer.Exit(code=1) from exc


@app.command("show")
def show(
    run_ref: str = typer.Argument("last", help="Run id, unique id prefix, or 'last'."),
    as_json: bool = typer.Option(False, "--json", help="Print the run and steps as JSON."),
    step_idx: int | None = typer.Option(
        None, "--step", help="Show everything recorded for one step (full request / response)."
    ),
    errors_only: bool = typer.Option(False, "--errors", help="Only steps with an error."),
    tools_only: bool = typer.Option(False, "--tools", help="Only tool steps."),
    llm_only: bool = typer.Option(False, "--llm", help="Only LLM (chat / embeddings) steps."),
    failing: bool = typer.Option(
        False, "--failing", help="Only the steps around the first failing step."
    ),
    agent: str | None = typer.Option(
        None, "--agent", help="Only steps of one agent (multi-agent runs, see step @labels)."
    ),
) -> None:
    """Show a run's metadata and step table."""
    from .cli_debug import failure_line, print_step_detail, select_steps

    store = Store()
    run = _resolve(store, run_ref)
    if step_idx is not None:
        print_step_detail(_console(), run, step_idx, as_json=as_json)
        return
    steps, filter_note = select_steps(
        run, errors=errors_only, tools=tools_only, llm=llm_only, failing=failing, agent=agent
    )
    if as_json:
        if filter_note is not None:
            run = run.model_copy(update={"steps": steps})
        hand = run.handoffs()
        if hand:  # derived, so only added when there are any
            data = run.model_dump(mode="json")
            data["handoffs"] = [h.model_dump(mode="json") for h in hand]
            typer.echo(json.dumps(data, indent=2, ensure_ascii=False))
        else:
            typer.echo(run.model_dump_json(indent=2))
        return
    console = _console()
    u = run.usage
    meta = Table.grid(padding=(0, 2))
    meta.add_column(style="bold")
    meta.add_column()
    meta.add_row("run", run.run_id)
    meta.add_row("name", run.name)
    labels = run.agent_instances()
    if run.agents:
        meta.add_row("agents", " → ".join(run.agent_labels))
    handoffs = run.handoffs()
    if handoffs:
        meta.add_row(
            "handoffs",
            "\n".join(
                f"{h.from_agent} → {h.to_agent} at step {h.step} "
                f"({h.tool or 'call'}, step {h.via_step})"
                for h in handoffs
            ),
        )
    handed = {h.step: h for h in handoffs}
    meta.add_row(
        "status",
        Text(run.status, style=_STATUS_STYLE.get(run.status, ""))
        + Text("  outcome: ")
        + Text(run.outcome, style=_OUTCOME_STYLE.get(run.outcome, "")),
    )
    if run.outcome_reason:
        meta.add_row("reason", run.outcome_reason)
    if run.replay_of:
        meta.add_row("replay of", run.replay_of)
    if run.forked_from:
        meta.add_row("forked from", f"{run.forked_from} at step {run.fork_step}")
        for i, line in enumerate(run.patch.describe_lines() if run.patch else [], 1):
            meta.add_row("patch" if i == 1 else "", f"{i}. {line}")
    children = store.child_runs(run.run_id)
    if run.parent_run:
        prow = store.index.get_run_json(run.parent_run)
        meta.add_row(
            "parent", run.parent_run + (f"  {prow['name']}" if prow else "  (not in this store)")
        )
    if run.parent_run or children:
        meta.add_row("trace", run.trace_id)
    for i, c in enumerate(children[:10]):
        meta.add_row(
            "children" if i == 0 else "",
            Text(f"{c['run_id']}  {c['name']}  ")
            + Text(c["outcome"], style=_OUTCOME_STYLE.get(c["outcome"], "")),
        )
    if len(children) > 10:
        meta.add_row("", f"+{len(children) - 10} more: crashlab ls --trace {run.run_id}")
    meta.add_row("entrypoint", run.entrypoint or "-")
    meta.add_row("input", _short(run.input, 100))
    meta.add_row("output", _short(run.output, 100))
    if run.error:
        meta.add_row("error", Text(f"{run.error.type}: {_short(run.error.detail, 90)}", "red"))
    meta.add_row("started", f"{_local_time(run.started_at)} (local)")
    from .pricing import run_cost, step_cost

    cost = run_cost(run)
    meta.add_row(
        "usage",
        f"{u.steps} steps · {u.llm_calls} llm · {u.tool_calls} tool · {u.errors} errors · "
        f"{u.input_tokens}+{u.output_tokens}={u.total_tokens} tokens"
        + (f" · {u.wall_time_ms / 1000:.2f}s" if u.wall_time_ms is not None else "")
        + (f" · est. {_cost_text(cost)}" if u.llm_calls else ""),
    )
    if cost is None and u.llm_calls:
        unpriced = sorted({s.name for s in run.steps if s.operation == "chat"
                           and s.error is None and step_cost(s) is None})  # fmt: skip
        if unpriced:
            meta.add_row("", Text(
                f"no price for {', '.join(unpriced[:3])}: add "
                f'"{unpriced[0]}" = {{input = ..., output = ...}} (USD per 1M tokens) '
                "under [tool.crashlab.prices] in pyproject.toml, with crashlab.set_prices(), "
                "or in the $CRASHLAB_PRICES JSON file", style="dim",
            ))  # fmt: skip
    meta.add_row("code", run.code_version or "-")
    console.print(Panel(meta, title="crashlab run", title_align="left"))
    if run.checks:
        console.print(_checks_table(run.checks))
    if run.findings:
        console.print(_findings_table(run.findings))
    if run.diagnosis is not None:
        console.print(_diagnosis_panel(run.diagnosis, run))
    marks: dict[int, Finding] = {}
    for f in run.findings:
        for i in f.steps or ([f.step] if f.step is not None else []):
            if i not in marks or f.rank > marks[i].rank:
                marks[i] = f

    narrow = console.width < 110
    table = Table(show_lines=narrow)
    table.add_column("idx", justify="right", style="cyan")
    if narrow:  # 80-column terminals: one step cell, one detail cell
        table.add_column("step", no_wrap=False, max_width=24)
        table.add_column("args → result / error", overflow="fold")
    else:
        table.add_column("op")
        table.add_column("name")
        table.add_column("args / input", overflow="fold")
        table.add_column("result / output", overflow="fold")
        table.add_column("error", style="red", overflow="fold")
        table.add_column("$", justify="right", no_wrap=True, style="dim")
        table.add_column("", no_wrap=True)
    for step in steps:
        inp, out = _step_io(step)
        err = f"{step.error.type}: {_short(step.error.detail, 50)}" if step.error else ""
        op = step.operation + _SOURCE_MARK.get(step.source, "")
        c = step.attributes.get("crashlab.usage.cost_usd") if step.operation == "chat" else None
        c = step_cost(step) if c is None and step.operation == "chat" else c
        usd = _cost_text(c) if step.operation == "chat" else ""
        mark = marks.get(step.idx)
        flag = Text("⚑ " + mark.kind, style=_SEV_STYLE.get(mark.severity, "")) if mark else Text("")
        if narrow:
            kind = _SHORT_OP.get(step.operation, step.operation)
            head = Text(f"{kind}{_SOURCE_MARK.get(step.source, '')} ", style="bold")
            head.append(step.name)
            if step.agent and step.operation != "invoke_agent":
                head.append(f"\n@{labels.get(step.idx, step.agent)}", style="magenta")
            if step.idx in handed:
                head.append(f"\n⇢ from {handed[step.idx].from_agent}", style="magenta")
            if usd:
                head.append(f"\n{usd}", style="dim")
            if mark:
                head.append("\n").append_text(flag)
            body = Text()
            if inp:
                body.append(_short(inp, 160))
            if out:
                out = out.removeprefix("→ ")  # chat tool calls already read "→ name(...)"
                body.append(("\n→ " if inp else "→ ") + _short(out, 160))
            if err:
                body.append(("\n" if body.plain else "") + "✗ " + err, style="red")
            table.add_row(str(step.idx), head, body)
        else:
            name = Text(step.name)
            if step.agent and step.operation != "invoke_agent":
                name.append(f" @{labels.get(step.idx, step.agent)}", style="magenta")
            if step.idx in handed:
                name.append(f" ⇢ from {handed[step.idx].from_agent}", style="magenta")
            table.add_row(str(step.idx), op, name, inp, out, err, usd, flag)
    if steps:
        console.print(table)
    elif run.steps:
        console.print("[dim]No steps match the filter.[/]")
    else:
        console.print("[dim]No steps recorded.[/]")
    if filter_note:
        console.print(f"[dim]{_e(filter_note)}[/]")
    jump = failure_line(run, run.run_id)
    if jump is not None:
        console.print(jump)
    if any(s.source != "live" for s in run.steps):
        console.print(
            "[dim]↺ served from the cassette  ✎ patched by the fork  ⊘ blocked  ◇ fake tool[/]"
        )
    no_usage = sum(1 for s in run.steps if s.attributes.get("crashlab.usage.missing"))
    if no_usage:
        console.print(
            f"[dim]cost unknown for {no_usage} streamed call(s): the stream reported no "
            'usage; pass stream_options={"include_usage": True}[/]'
        )


def _checks_table(results: list[CheckResult]) -> Table:
    table = Table(title="checks", title_justify="left", show_header=False, box=None)
    table.add_column("status", no_wrap=True)
    table.add_column("check", style="bold", no_wrap=True)
    table.add_column("message", overflow="fold")
    for r in results:
        table.add_row(Text(r.status, style=_CHECK_STYLE.get(r.status, "")), r.name, r.message or "")
    return table


_LABEL_STYLE = {"NO_FAILURE": "green", "UNKNOWN": "yellow"}


def _diagnosis_panel(d: Diagnosis, run: Run | None = None) -> Panel:
    grid = Table.grid(padding=(0, 2))
    grid.add_column(style="bold", no_wrap=True)
    grid.add_column(overflow="fold")
    label = Text(d.label.value, style=_LABEL_STYLE.get(d.label.value, "bold red"))
    where = (
        run.describe_step(d.failing_step) if run is not None and run.steps
        else f"step {d.failing_step}"
    )  # fmt: skip
    head = (Text(f"{where} · ") if d.failing_step is not None else Text()) + label
    if d.step_window and d.step_window[0] != d.step_window[1]:
        head += Text(f"  (steps {d.step_window[0]}-{d.step_window[1]})", style="dim")
    grid.add_row("verdict", head)
    grid.add_row("confidence", f"{d.confidence:.2f}")
    if d.root_cause:
        grid.add_row("root cause", d.root_cause)
    for i, ev in enumerate(d.evidence):
        quote = " ".join(ev.quote.split())
        quote = quote if len(quote) <= 160 else quote[:159] + "…"
        grid.add_row(
            "evidence" if i == 0 else "",
            Text(f"step {ev.step_idx} {ev.field}: ", style="dim") + Text(repr(quote)),
        )
    if d.secondary:
        grid.add_row("also", ", ".join(s.value for s in d.secondary))
    for i, note in enumerate(d.notes):
        grid.add_row("notes" if i == 0 else "", Text(note, style="yellow"))
    m = d.method or {}
    bits = [d.model or "?"]
    if m.get("input_tokens") is not None:
        bits.append(f"{m.get('input_tokens', 0)}+{m.get('output_tokens', 0)} tokens")
    if m.get("cost_usd") is not None:
        bits.append(_cost_text(m.get("cost_usd")))
    if m.get("seconds") is not None:
        bits.append(f"{m['seconds']:.1f}s")
    if m.get("cached"):
        bits.append("cached")
    grid.add_row("diagnoser", Text(" · ".join(bits), style="dim"))
    return Panel(grid, title="diagnosis", title_align="left")


def _fixes_panel(d: Diagnosis, run: Run) -> Panel:
    from rich.console import Group
    from rich.syntax import Syntax

    from .patch import PatchError, PatchSet

    parts: list[Any] = []
    for f in d.fixes:
        head = Text(f"{f.fix_id}  ", style="bold") + Text(f.kind, style="cyan")
        head += Text(f" → {f.target}")
        if f.test_only:
            head += Text("  (test only: a counterfactual, not a fix)", style="yellow")
        parts.append(head)
        parts.append(Text("  " + f.after))
        if f.rationale:
            parts.append(Text("  why: ", style="dim") + Text(f.rationale))
        if f.expected_effect:
            parts.append(Text("  expect: ", style="dim") + Text(f.expected_effect))
        for n in f.notes:
            parts.append(Text("  note: " + n, style="yellow"))
        if f.as_patch is not None:
            at = f.tried["fork_step"] if f.tried else (f.as_patch.target_step() or 0)
            try:
                diff = PatchSet(patches=[f.as_patch]).render_diff(run, fork_step=at)
                body = "\n".join(diff.splitlines()[1:]).strip()
                if body:
                    parts.append(Syntax(body, "diff", theme="ansi_dark", word_wrap=True))
            except PatchError as exc:
                parts.append(Text(f"  (diff unavailable: {exc})", style="dim"))
        if f.file:
            parts.append(Text("  file: ", style="dim") + Text(f.file))
        if f.tried:
            t = f.tried
            style = _OUTCOME_STYLE.get(t.get("outcome", ""), "")
            line = Text("  tried: fork ") + Text(str(t.get("run_id"))[:10], style="cyan")
            line += Text(f" from step {t.get('fork_step')} → outcome ")
            line += Text(str(t.get("outcome")), style=style)
            if t.get("failed_checks"):
                line += Text(f" (failed: {', '.join(t['failed_checks'])})", style="red")
            if t.get("error"):
                line += Text(f"  error: {t['error']}", style="red")
            parts.append(line)
        parts.append(Text(""))
    for n in d.fix_notes:
        parts.append(Text(n, style="yellow"))
    if not parts:
        parts.append(Text("no fix proposed", style="dim"))
    m = d.fix_method or {}
    if m.get("model"):
        bits = [str(m["model"])]
        if m.get("input_tokens") is not None:
            bits.append(f"{m.get('input_tokens', 0)}+{m.get('output_tokens', 0)} tokens")
        if m.get("cost_usd") is not None:
            bits.append(_cost_text(m["cost_usd"]))
        bits.append(f"{m.get('kept', 0)}/{m.get('proposed', 0)} proposals kept")
        if m.get("cached"):
            bits.append("cached")
        parts.append(Text("fix model: " + " · ".join(bits), style="dim"))
    return Panel(Group(*parts), title="proposed fixes", title_align="left")


def _next_hints(run: Run) -> list[str]:
    rid = run.run_id[:10]
    d = run.diagnosis
    hints: list[str] = []
    if d is None:
        hints.append(f"crashlab diagnose {rid} --model MODEL [--base-url URL --api-key-env VAR]")
        hints.append(f"crashlab diagnose {rid} --heuristic        # no LLM")
    elif d.is_failure and not d.fixes:
        hints.append(f"crashlab fix {rid} --model MODEL           # propose patches")
    elif not d.is_failure and (run.outcome == "fail" or run.status == "error"):
        # the diagnoser found no failure in a failing run (often a small model): no fixes
        hints.append(f"crashlab fix {rid} --no-cache --model STRONGER_MODEL   # diagnose again")
        hints.append(f"crashlab diagnose {rid} --heuristic   # rule-based label, then `fix`")
    for f in (d.fixes if d else [])[:1]:
        if f.file:
            at = f.as_patch.target_step() if f.as_patch is not None else None
            hints.append(f"crashlab fork {rid} --at {at or 0} --patch {f.fix_id}")
        if not f.tried and not run.fix_attempts:
            hints.append(f"crashlab fix {rid} --model MODEL --try     # fork once with {f.fix_id}")
        if not run.fix_attempts:
            hints.append(f"crashlab verify {rid} --fix {f.fix_id} -k 5     # k forks + controls")
        else:
            hints.append(f"crashlab export-test {rid} --fix auto     # pytest regression test")
            hints.append(f"crashlab report {rid} --html report.html  # shareable HTML")
    if run.entrypoint:
        hints.append(f"crashlab replay {rid}                     # strict offline replay")
    return hints


def _print_report(console: Console, run: Run) -> None:
    head = Table.grid(padding=(0, 2))
    head.add_column(style="bold")
    head.add_column(overflow="fold")
    head.add_row("run", f"{run.run_id}  ({run.name})")
    head.add_row(
        "outcome",
        Text(run.outcome, style=_OUTCOME_STYLE.get(run.outcome, ""))
        + Text(f"  status: {run.status}"),
    )
    if run.outcome_reason:
        head.add_row("reason", run.outcome_reason)
    if run.forked_from:
        head.add_row("forked from", f"{run.forked_from} at step {run.fork_step}")
    head.add_row("output", _short(run.output, 160))
    u = run.usage
    head.add_row(
        "usage",
        f"{u.steps} steps · {u.llm_calls} llm · {u.tool_calls} tool · {u.total_tokens} tokens",
    )
    console.print(Panel(head, title="crashlab report", title_align="left"))
    if run.checks:
        console.print(_checks_table(run.checks))
    if run.findings:
        console.print(_findings_table(run.findings))
    if run.diagnosis is not None:
        console.print(_diagnosis_panel(run.diagnosis, run))
        if run.diagnosis.is_failure or run.diagnosis.fixes or run.diagnosis.fix_notes:
            console.print(_fixes_panel(run.diagnosis, run))
    attempts = _attempts_table(run)
    if attempts is not None:
        console.print(attempts)
    _print_hints(console, _next_hints(run))


def _print_hints(console: Console, hints: list[str]) -> None:
    if hints:
        console.print(Text("next:", style="bold"))
        for h in hints:
            console.print(Text("  " + h, style="dim"))


def _verify_hints(v: Any) -> list[str]:
    rid = v.run_id[:10]
    fix = v.fix_id
    if v.verdict in ("VERIFIED", "LIKELY"):
        hints = [f"crashlab export-test {rid} --fix {fix}   # pin it as a pytest regression test"]
        if v.verdict == "LIKELY":
            hints.append(f"crashlab verify {rid} --fix {fix} -k 10   # more trials, narrower CI")
        hints.append(f"crashlab report {rid}   # the patch to copy into your agent's code")
        return hints
    if v.verdict == "REJECTED":
        return [f"crashlab fix {rid} --model MODEL   # propose another fix (told {fix} failed)"]
    return [f"crashlab verify {rid} --fix {fix} -k 10   # more trials"]


_VERDICT_STYLE = {
    "VERIFIED": "bold green",
    "LIKELY": "green",
    "INCONCLUSIVE": "yellow",
    "REJECTED": "bold red",
}


def _local_minute(ts: Any) -> str:
    """An ISO timestamp (stored in UTC) as local time, to the minute."""
    try:
        return parse_iso(str(ts)).astimezone().strftime("%Y-%m-%d %H:%M")
    except ValueError:
        return str(ts or "")[:16]


def _attempts_table(run: Run) -> Table | None:
    if not run.fix_attempts:
        return None
    t = Table(title="Fix attempts (crashlab verify)", title_justify="left")
    # "errored": trials lost to 429s / blocked side effects, so "0/0" is not read as a result
    errored = any(a.get("errored") for a in run.fix_attempts)
    cols = ["when", "fix", "verdict", "patched", "control", "regr."]
    cols += ["errored"] if errored else []
    for col in [*cols, "cost"]:
        t.add_column(col, no_wrap=col in ("fix", "verdict", "patched", "control"))
    for a in run.fix_attempts:
        row = [
            _local_minute(a.get("created_at")),
            f"{a.get('fix_id')}",
            Text(str(a.get("verdict")), style=_VERDICT_STYLE.get(a.get("verdict"), "")),
            str(a.get("patched")),
            str(a.get("control") or "-"),
            str(a.get("regressions")),
        ]
        if errored:
            row.append(str(a.get("errored") or 0))
        t.add_row(*row, _cost_text(a.get("cost_usd") or 0))
    return t


def _arm_text(name: str, a: Any) -> str:
    if a is None:
        return f"{name}: not run"
    out = f"{name}: {a.passes}/{a.n} passed"
    if a.ci95 is not None:
        out += f" (rate {a.rate:.2f}, 95% CI {a.ci95[0]:.2f}-{a.ci95[1]:.2f})"
    if a.pass_hat_k is not None:
        out += f", pass^k {a.pass_hat_k:.2f}"
    if a.errored:
        out += f", {a.errored} errored (not counted)"
    return out


def _side_effect_hint(v: Any) -> str | None:
    """One line naming the way out when side-effect blocks made the verdict uninformative."""
    from .verify.runner import BLOCKED

    blocked = [t for t in v.trials if t.status == "errored" and BLOCKED in (t.error or "")]
    if not blocked or v.verdict in ("VERIFIED", "REJECTED"):
        return None
    tools = sorted(
        {m.group(1) for t in blocked for m in re.finditer(r"(\w+) \(step", t.error or "")}
    )
    name = tools[0] if tools else "<tool>"
    return (
        f"hint: {len(blocked)} trial(s) blocked at side-effect tool {', '.join(tools) or name}: "
        f'add crashlab.fake_tool("{name}", fake_fn) to grade them safely, or rerun with '
        "--allow-live-side-effects against a sandbox"
    )


def _verification_patch_line(v: Any) -> str:
    """fix-id, summary, and provenance digest when present (old verifications: id+summary)."""
    line = f"{v.fix_id}: {v.patch_description}"
    bits = [
        x
        for x in (
            getattr(v, "patch_kind", None),
            getattr(v, "patch_op", None),
            getattr(v, "patch_digest", None),
        )
        if x
    ]
    if bits:
        line += f" [{' '.join(bits)}]"
    return line


def _verification_panel(v: Any) -> Panel:
    from rich.console import Group

    parts: list[Any] = [
        Text("verdict: ", style="bold")
        + Text(v.verdict, style=_VERDICT_STYLE.get(v.verdict, ""))
        + Text(f"   {_verification_patch_line(v)}", style="dim"),
        Text(_arm_text(f"patched ({v.k} forks from step {v.fork_step})", v.patched)),
        Text(_arm_text("control (no patch)", v.control)),
    ]
    if v.regression:
        counts: dict[str, int] = {}
        for r in v.regression:
            counts[r.status] = counts.get(r.status, 0) + 1
        bits = ", ".join(f"{n} {k}" for k, n in sorted(counts.items()))
        parts.append(Text(f"regression: {len(v.regression)} past good run(s): {bits}"))
        for r in v.regression:
            if r.status != "pass":
                st = "red" if r.status == "fail" else "yellow"
                note = " ".join((r.note or "").split())  # provider errors are multi-line
                note = note if len(note) <= 160 else note[:157] + "..."
                parts.append(Text(f"  {r.run_id[:10]} {r.status}: {note}", style=st))
    else:
        parts.append(Text("regression: no past good runs checked", style="dim"))
    for why in v.reasons:
        parts.append(Text("  " + why, style="dim"))
    if hint := _side_effect_hint(v):
        parts.append(Text(hint, style="bold yellow"))
    spend = f"cost {_cost_text(v.cost_usd)} · {v.tokens} tokens"
    if v.max_cost_usd is not None:
        spend += f" · cap {_cost_text(v.max_cost_usd)}"
    parts.append(Text(spend + f" · id {v.verification_id}", style="dim"))
    return Panel(Group(*parts), title="verification", title_align="left")


def _run_verify(
    console, store, run, fix, *, k, control, regress, max_cost, pace=0.0, live_side_effects=False
) -> Any:
    from .verify import VerifyError, verify

    def tick(t: Any) -> None:
        style = {"pass": "green", "fail": "red"}.get(t.status, "yellow")
        rid = (t.run_id or "-")[:10]
        msg = f"  {t.role:<10} {rid}  " + f"[{style}]{t.status}[/]"
        if t.status != "pass" and (t.error or t.failed_checks):
            msg += f" [dim]{_e(t.error or ', '.join(t.failed_checks))[:120]}[/]"
        console.print(msg)

    try:
        return verify(
            run,
            fix,
            k=k,
            control=control,
            regress=regress,
            store_dir=store.root,
            max_cost_usd=max_cost,
            on_trial=tick,
            pace_s=pace,
            allow_live_side_effects=live_side_effects,
        )
    except VerifyError as exc:
        console.print(f"[red]{_e(exc)}[/]")
        raise typer.Exit(code=2) from exc


@app.command("bench")
def bench_cmd(
    model: str | None = typer.Option(None, "--model", "-m", help="Agent + diagnoser model."),
    base_url: str | None = typer.Option(None, "--base-url", help="OpenAI-compatible endpoint."),
    api_key_env: str | None = typer.Option(None, "--api-key-env", help="Env var with the key."),
    tasks: str = typer.Option("refund-bot,sql-analyst", "--tasks", help="Comma list."),
    conditions: str = typer.Option(
        "clean,spec_drop,tool_5xx,schema_drift,misleading_desc", "--conditions", help="Comma list."
    ),
    episodes: int = typer.Option(3, "-n", help="Episodes per task x condition."),
    k: int = typer.Option(3, "-k", help="verify: forks per arm."),
    verify_per_cell: int = typer.Option(1, "--verify-per-cell", help="Fix+verify per cell."),
    pace: float = typer.Option(4.0, "--pace", help="Seconds between LLM calls/episodes."),
    out_dir: Path = typer.Option(Path("bench/results"), "--out-dir"),  # noqa: B008
    runs_dir: Path | None = typer.Option(  # noqa: B008
        None, "--runs-dir", help="Exported episode runs (default bench/runs/seed-<model>)."
    ),
    label: str | None = typer.Option(None, "--label", help="Results label (default: model)."),
    offline: bool = typer.Option(
        False, "--offline", help="Rescore from the exported runs in --runs-dir; no LLM calls."
    ),
) -> None:
    """Seed fault-injection benchmark: each task x (clean + fault) x episode is run live,
    then checked, diagnosed (LLM and heuristic), fixed and verified; or, with --offline,
    rescored from the exported cassettes. Writes bench/results/seed_<model>.json + .md."""
    import tempfile

    from .bench.harness import export_runs, load_runs_dir, run_live, score_runs, write_results

    console = _console()
    slug = re.sub(r"[^a-z0-9]+", "-", (label or model or "offline").lower()).strip("-")
    runs_dir = runs_dir or Path("bench/runs") / f"seed-{slug}"
    stopped = None
    if offline:
        if not runs_dir.is_dir():
            console.print(f"[red]no exported runs in {_e(runs_dir)}[/]")
            raise typer.Exit(code=2)
        with tempfile.TemporaryDirectory() as tmp:
            runs = load_runs_dir(runs_dir, tmp)
            res = score_runs(runs, label=label or slug)
    else:
        if not model:
            console.print("[red]--model is required (or use --offline)[/]")
            raise typer.Exit(code=2)
        key = _key_from(console, api_key_env) or os.environ.get("OPENAI_API_KEY", "")
        store = Store()
        _, ids, stopped = run_live(
            model,
            base_url=base_url or os.environ.get("OPENAI_BASE_URL", ""),
            api_key=key,
            tasks=[t for t in tasks.split(",") if t],
            conditions=[c for c in conditions.split(",") if c],
            episodes=episodes,
            k=k,
            verify_per_cell=verify_per_cell,
            pace_s=pace,
            store_dir=store.root,
            log=lambda m: console.print(_e(m)),
        )
        export_runs(store, ids, runs_dir)
        runs = [store.load_run(i) for i in ids]
        res = score_runs(runs, label=label or model, stopped=stopped)
    j, m = write_results(res, out_dir, slug)
    console.print(
        f"wrote {_e(j)} and {_e(m)}" + (f" (runs: {_e(runs_dir)})" if not offline else "")
    )
    console.print(Text(m.read_text("utf-8")))


@app.command("verify")
def verify_cmd(
    run_ref: str = typer.Argument("last", help="The failing run: id, prefix or 'last'."),
    fix: str = typer.Option(
        "1", "--fix", "-f", "--patch", help="fix-N / N on the diagnosis, or a patch file."
    ),
    k: int = typer.Option(5, "-k", help="Patched forks (and as many unpatched controls)."),
    no_control: bool = typer.Option(False, "--no-control", help="Skip the unpatched controls."),
    regress: str | None = typer.Option(
        None,
        "--regress",
        help="Past good runs to re-run with the patch: ids (comma list), tag:X or none. "
        "Default: passing runs of the same agent (newest 10).",
    ),
    max_cost: float | None = typer.Option(None, "--max-cost", help="Stop at this USD spend."),
    pace: float = typer.Option(0.0, "--pace", help="Seconds to wait between trials."),
    allow_live_side_effects: bool = typer.Option(
        False,
        "--allow-live-side-effects",
        help="Run side_effects=True tools live in the forks (sandboxes only). Without it, "
        "a trial that needs a side-effect call the recording never made is not counted.",
    ),
    as_json: bool = typer.Option(False, "--json", help="Print the verification as JSON."),
) -> None:
    """Verify a fix: fork the failing run k times with the patch and k times without it
    (the noise floor), re-run past good runs with it, and give a verdict with pass rates,
    Wilson 95% intervals and pass^k. Provider errors (429/5xx) are counted separately."""
    console = _console(stderr=as_json)
    store = Store()
    run = _resolve(store, run_ref)
    v = _run_verify(
        console,
        store,
        run,
        fix,
        k=k,
        control=not no_control,
        regress=regress,
        max_cost=max_cost,
        pace=pace,
        live_side_effects=allow_live_side_effects,
    )
    if as_json:
        typer.echo(json.dumps(v.model_dump(mode="json"), indent=2, ensure_ascii=False))
        return
    console.print(_verification_panel(v))
    _print_hints(console, _verify_hints(v))


@app.command("report")
def report_cmd(
    run_ref: str = typer.Argument("last", help="Run id, unique id prefix, or 'last'."),
    html: Path | None = typer.Option(  # noqa: B008
        None, "--html", help="Write a self-contained HTML report to this file instead."
    ),
) -> None:
    """One-screen report of a run: outcome, checks and findings, the stored diagnosis
    (label, step, root cause, quotes), proposed fixes with diffs, verifications, and what
    to run next. --html writes a shareable single file (no external assets)."""
    store = Store()
    run = _resolve(store, run_ref)
    if html is not None:
        from .report_html import write_html
        from .verify import verifications

        out = write_html(run, html, verifications(store, run.run_id))
        _console().print(f"wrote {_e(out)}")
        return
    _print_report(_console(), run)


@app.command("export-test")
def export_test_cmd(
    run_ref: str = typer.Argument("last", help="Run id, unique id prefix, or 'last'."),
    fix: str | None = typer.Option(
        None, "--fix", help="Also pin this fix (fix-N, or 'auto' for the last verified one)."
    ),
    out: Path = typer.Option(  # noqa: B008
        Path("tests/crashlab"),
        "--out",
        "-o",
        help="Output directory, or a .py test file (cassettes/ is created next to it).",
    ),
) -> None:
    """Write an offline pytest regression test for a run: it replays the cassette and
    asserts the @check results; with --fix it also replays a passing patched run with the
    fix re-applied and asserts it still passes. Runs with `pytest` (no keys)."""
    from .export import ExportError, export_test

    console = _console()
    try:
        paths = export_test(run_ref, fix=fix, out_dir=out)
    except (ExportError, RunNotFoundError) as exc:
        console.print(f"[red]{_e(exc)}[/]")
        raise typer.Exit(code=2) from exc
    for path in paths:
        console.print(f"wrote {_e(path)}")
    console.print(f"[dim]run it: pytest {_e(paths[-1])}[/]")
    hint = _export_test_pytest_hint()
    if hint:
        console.print(Text(hint))  # Text(): [pytest] is not Rich markup


def _pytest_is_importable() -> bool:
    import importlib.util

    return importlib.util.find_spec("pytest") is not None


def _export_test_pytest_hint() -> str | None:
    """Install hint when the exported test cannot be run yet. None if pytest is present."""
    if _pytest_is_importable():
        return None
    return (
        "pytest is needed to run the exported test, install with "
        '`pip install pytest` or `pip install "crashlab[pytest]"`.'
    )


def _key_from(console: Console, api_key_env: str | None) -> str | None:
    if not api_key_env:
        return None
    key = os.environ.get(api_key_env)
    if not key:
        console.print(f"[red]${_e(api_key_env)} is not set[/]")
        raise typer.Exit(code=2)
    return key


def _run_fixes(
    console,
    store,
    run,
    *,
    model,
    base_url,
    api_key,
    cache,
    try_it,
    max_fixes,
    hide_input,
    max_chars,
):
    from .diagnose import DiagnoseError, propose_fixes, try_fix

    try:
        fixes = propose_fixes(
            run,
            model,
            base_url=base_url,
            api_key=api_key,
            cache=cache,
            store=store,
            max_fixes=max_fixes,
            hide_input=hide_input,
            max_field=max_chars,
        )
    except DiagnoseError as exc:
        console.print(f"[red]{_e(run.run_id)}: {_e(exc)}[/]")
        raise typer.Exit(code=1) from exc
    if try_it and fixes:
        top = next((f for f in fixes if not f.test_only), fixes[0])
        console.print(f"[dim]trying {_e(top.fix_id)}: forking {_e(run.run_id[:10])} live ...[/]")
        try:
            try_fix(run, top, store=store)
        except Exception as exc:  # the experiment failed to start: report, keep the fixes
            top.tried = {
                "run_id": None,
                "fork_step": None,
                "outcome": "error",
                "failed_checks": [],
                "error": f"{type(exc).__name__}: {exc}"[:300],
            }
        store.save_diagnosis(run, run.diagnosis, (run.diagnosis.method or {}).get("cache_key"))
    return fixes


@app.command("diagnose")
def diagnose_cmd(
    run_refs: list[str] = typer.Argument(  # noqa: B008
        None, help="Run ids / prefixes / 'last' (default: last)."
    ),
    model: str | None = typer.Option(
        None, "--model", "-m", help="Diagnoser model (default: $CRASHLAB_DIAGNOSER_MODEL)."
    ),
    base_url: str | None = typer.Option(
        None,
        "--base-url",
        help="OpenAI-compatible endpoint for the diagnoser (Groq, Gemini, Ollama, vLLM ...).",
    ),
    api_key_env: str | None = typer.Option(
        None,
        "--api-key-env",
        help="Name of the env var that holds the diagnoser's API key (never the key itself).",
    ),
    heuristic: bool = typer.Option(
        False, "--heuristic", help="No LLM call: rule-based diagnosis from checks and findings."
    ),
    no_cache: bool = typer.Option(False, "--no-cache", help="Ask again even if cached."),
    save: bool = typer.Option(True, "--save/--no-save", help="Store the diagnosis with the run."),
    hide_input: list[str] = typer.Option(  # noqa: B008
        [], "--hide-input", help="Run input key to hide from the diagnoser (repeatable)."
    ),
    max_chars: int = typer.Option(600, "--max-chars", help="Truncate trace fields at N chars."),
    show_prompt: bool = typer.Option(
        False, "--show-prompt", help="Print the compacted trace the diagnoser reads; no call."
    ),
    as_json: bool = typer.Option(False, "--json", help="Print the diagnosis as JSON."),
    fix: bool = typer.Option(
        False, "--fix", help="Also propose fixes (a second LLM call) and print the report."
    ),
    try_it: bool = typer.Option(False, "--try", help="With --fix: fork once with fix-1."),
) -> None:
    """Diagnose stored runs: failure label, culprit step, root cause and verbatim evidence
    from one LLM call, validated against the trace (unsupported answers become UNKNOWN)."""
    from .diagnose import DiagnoseError, candidates, compact, diagnose
    from .diagnose.diagnoser import missing_diagnoser_config

    console = _console()
    store = Store()
    api_key = None
    if api_key_env:
        api_key = os.environ.get(api_key_env)
        if not api_key:
            console.print(f"[red]${_e(api_key_env)} is not set[/]")
            raise typer.Exit(code=2)
    if not heuristic and not show_prompt and not fix:
        reason = missing_diagnoser_config(model, base_url, api_key)
        if reason is not None:
            heuristic = True
            note = (
                f"Note: {reason}; using heuristic diagnosis "
                "(pass --model or set $CRASHLAB_DIAGNOSER_MODEL for LLM diagnosis)."
            )
            if as_json:
                typer.echo(note, err=True)
            else:
                console.print(f"[dim]{_e(note)}[/]")
    out: list[dict[str, Any]] = []
    for ref in run_refs or ["last"]:
        run = _resolve(store, ref)
        if show_prompt:
            trace = compact(
                run, candidates=candidates(run), max_field=max_chars, hide_input=hide_input
            )
            typer.echo(trace)
            continue
        try:
            d = diagnose(
                run,
                model,
                base_url=base_url,
                api_key=api_key,
                heuristic=heuristic,
                cache=not no_cache,
                save=save,
                store=store,
                hide_input=hide_input,
                max_field=max_chars,
            )
        except DiagnoseError as exc:
            console.print(f"[red]{_e(run.run_id)}: {_e(exc)}[/]")
            raise typer.Exit(code=1) from exc
        if fix:
            _run_fixes(
                console,
                store,
                run,
                model=model,
                base_url=base_url,
                api_key=api_key,
                cache=not no_cache,
                try_it=try_it,
                max_fixes=3,
                hide_input=hide_input,
                max_chars=max_chars,
            )
            d = run.diagnosis or d
        if as_json:
            out.append(d.model_dump(mode="json"))
        elif fix:
            _print_report(console, run)
        else:
            console.print(f"[bold]{_e(run.run_id)}[/] {_e(run.name)} · outcome {_e(run.outcome)}")
            console.print(_diagnosis_panel(d, run))
            if len(run_refs or ["last"]) == 1:
                _print_hints(console, [h for h in _next_hints(run) if "diagnose" not in h])
    if as_json:
        typer.echo(json.dumps(out[0] if len(out) == 1 else out, indent=2, ensure_ascii=False))


@app.command("fix")
def fix_cmd(
    run_ref: str = typer.Argument("last", help="Run id, unique id prefix, or 'last'."),
    model: str | None = typer.Option(
        None, "--model", "-m", help="Fix model (default: $CRASHLAB_DIAGNOSER_MODEL)."
    ),
    base_url: str | None = typer.Option(None, "--base-url", help="OpenAI-compatible endpoint."),
    api_key_env: str | None = typer.Option(
        None, "--api-key-env", help="Name of the env var holding the API key."
    ),
    try_it: bool = typer.Option(
        False, "--try", help="Fork once with the top fix (live, the agent's own client)."
    ),
    max_fixes: int = typer.Option(3, "--max", help="Keep at most N fixes (1-3)."),
    no_cache: bool = typer.Option(
        False,
        "--no-cache",
        help="Ask the fix model again (keeps a failure diagnosis; see diagnose --no-cache).",
    ),
    hide_input: list[str] = typer.Option(  # noqa: B008
        [], "--hide-input", help="Run input key to hide from the models (repeatable)."
    ),
    max_chars: int = typer.Option(600, "--max-chars", help="Truncate trace fields at N chars."),
    as_json: bool = typer.Option(False, "--json", help="Print the fixes as JSON."),
    verify_it: bool = typer.Option(
        False, "--verify", help="Then verify the top fix (k forks + controls + regression)."
    ),
    k: int = typer.Option(5, "-k", help="With --verify: forks per arm."),
    no_control: bool = typer.Option(False, "--no-control", help="With --verify: no controls."),
    regress: str | None = typer.Option(None, "--regress", help="With --verify: see `verify`."),
    max_cost: float | None = typer.Option(None, "--max-cost", help="With --verify: USD cap."),
    pace: float = typer.Option(0.0, "--pace", help="With --verify: seconds between trials."),
    allow_live_side_effects: bool = typer.Option(
        False, "--allow-live-side-effects", help="With --verify: see `verify`."
    ),
    attempts: int = typer.Option(
        2,
        "--attempts",
        help="With --verify: fixes to try in turn while the verdict is REJECTED (the next "
        "proposal, else a new one that is told what was rejected). 1: only the top fix.",
    ),
) -> None:
    """Propose 1-3 ranked typed patches for a diagnosed run (diagnosing it first if
    needed), validated against the run and saved as patch files for `crashlab fork --patch`.

    Run it again for new proposals: once a fix was verified, the fix model is told which
    fixes were rejected. With --verify, a REJECTED top fix is followed by the next one
    (--attempts)."""
    from .diagnose import DiagnoseError, diagnose

    console = _console()
    store = Store()
    api_key = _key_from(console, api_key_env)
    run = _resolve(store, run_ref)
    # --no-cache asks the fix model again; it keeps a usable diagnosis (re-diagnose with
    # `crashlab diagnose --no-cache`), so a flaky second diagnosis cannot wipe a good one
    if run.diagnosis is None or (no_cache and not run.diagnosis.is_failure):
        try:
            diagnose(
                run,
                model,
                base_url=base_url,
                api_key=api_key,
                cache=not no_cache,
                store=store,
                hide_input=hide_input,
                max_field=max_chars,
            )
        except DiagnoseError as exc:
            console.print(f"[red]{_e(run.run_id)}: {_e(exc)}[/]")
            raise typer.Exit(code=1) from exc
    fixes = _run_fixes(
        console,
        store,
        run,
        model=model,
        base_url=base_url,
        api_key=api_key,
        cache=not no_cache,
        try_it=try_it,
        max_fixes=max(1, min(max_fixes, 3)),
        hide_input=hide_input,
        max_chars=max_chars,
    )
    v = None
    done: list[Any] = []
    out_console = _console(stderr=True) if as_json else console
    tried: set[str] = set()
    for attempt in range(max(1, attempts) if verify_it else 0):
        top = next((f for f in fixes if not f.test_only and f.fix_id not in tried), None)
        if top is None and attempt > 0:
            # every proposal was tried: ask again, the fix model now sees what was rejected
            out_console.print("[dim]asking the fix model for a new proposal ...[/]")
            run = store.load_run(run.run_id)
            fixes = _run_fixes(
                out_console,
                store,
                run,
                model=model,
                base_url=base_url,
                api_key=api_key,
                cache=True,
                try_it=False,
                max_fixes=max(1, min(max_fixes, 3)),
                hide_input=hide_input,
                max_chars=max_chars,
            )
            top = next((f for f in fixes if not f.test_only and f.fix_id not in tried), None)
        if top is None:
            d = store.load_run(run.run_id).diagnosis
            why = ""
            if not done and d is not None and not d.is_failure:
                why = (f": the diagnosis is {d.label.value}, so no fix was proposed (see "
                       "'next:' below)")  # fmt: skip
            out_console.print(f"[yellow]no fix to verify{_e(why)}[/]" if not done else
                              "[yellow]no new fix proposed[/]")  # fmt: skip
            break
        tried.add(top.fix_id)
        if done:
            out_console.print(
                f"[yellow]{_e(done[-1].fix_id)} was REJECTED; trying {_e(top.fix_id)}: "
                f"{_e(top.after[:80])} ({attempt + 1}/{attempts})[/]"
            )
        out_console.print(f"[dim]verifying {_e(top.fix_id)} on {_e(run.run_id[:10])} ...[/]")
        v = _run_verify(
            out_console,
            store,
            run,
            top,
            k=k,
            control=not no_control,
            regress=regress,
            max_cost=max_cost,
            pace=pace,
            live_side_effects=allow_live_side_effects,
        )
        done.append(v)
        if v.verdict != "REJECTED":
            break
    run = store.load_run(run.run_id)
    if as_json:
        out: Any = [f.model_dump(mode="json") for f in fixes]
        if verify_it:
            out = {
                "fixes": out,
                "verification": v.model_dump(mode="json") if v else None,
                "verifications": [x.model_dump(mode="json") for x in done],
            }
        typer.echo(json.dumps(out, indent=2, ensure_ascii=False))
        return
    _print_report(console, run)
    for x in done[:-1]:
        console.print(f"[dim]{_e(x.fix_id)}: {x.verdict} ({_e(x.verification_id)})[/]")
    if v is not None:
        console.print(_verification_panel(v))
    if v is not None and v.verdict == "REJECTED":
        console.print(
            "[yellow]hint: run `crashlab fix` again for a new proposal (it is told which "
            "fixes were rejected), or raise --attempts[/]"
        )


@app.command("replay")
def replay_cmd(
    run_ref: str = typer.Argument("last", help="Run id, unique id prefix, or 'last'."),
    allow_network: bool = typer.Option(
        False, "--allow-network", help="Do not block network connections during the replay."
    ),
) -> None:
    """Re-run a recorded run offline: every LLM and tool call is served from its cassette.

    Exits 1 with a diff when the run does not reproduce (DivergenceError).
    """
    from .replay import DivergenceError, ReplayError, replay

    console = _console()
    store = Store()
    source = _resolve(store, run_ref)
    console.print(
        f"Replaying [cyan]{source.run_id}[/] ({_e(source.name)}, {len(source.steps)} steps)"
        + (" offline" if not allow_network else "")
        + " ..."
    )
    try:
        rep = replay(source, offline=not allow_network, store_dir=store.root)
    except DivergenceError as err:
        console.print(Panel(Text(str(err)), title="[red]replay diverged[/]", title_align="left"))
        if err.replay_run_id:
            console.print(
                f"Diverged replay stored as [cyan]{err.replay_run_id}[/] "
                f"(crashlab show {err.replay_run_id})"
            )
        raise typer.Exit(code=1) from err
    except ReplayError as err:
        console.print(f"[red]cannot replay:[/] {_e(err)}")
        raise typer.Exit(code=2) from err
    served = sum(1 for s in rep.steps if s.source == "cassette")
    if source.status in ("running", "interrupted"):
        console.print(
            f"[green]reproduced[/]: {served}/{len(rep.steps)} steps served from the cassette. "
            f"[yellow]The recording never finished[/] (status {source.status}: its process was "
            "killed or is still running): everything it recorded matched; the replay's "
            + (f"error ({_e(rep.error.type)})" if rep.error else "output")
            + " has nothing to be compared with."
        )
    else:
        console.print(
            f"[green]reproduced[/]: {served}/{len(rep.steps)} steps served from the cassette, "
            + (
                f"same error as recorded ({_e(rep.error.type)})."
                if rep.error
                else "identical requests and output."
            )
        )
    console.print(
        f"replay run [cyan]{rep.run_id}[/] (replay of {source.run_id})  status: "
        f"{rep.status}  outcome: " + f"[{_OUTCOME_STYLE.get(rep.outcome, '')}]{rep.outcome}[/]"
    )
    if rep.checks:
        console.print(_checks_table(rep.checks))


@app.command("check")
def check_cmd(
    run_refs: list[str] = typer.Argument(  # noqa: B008
        None, help="Run ids / prefixes / 'last' (default: last)."
    ),
    all_runs: bool = typer.Option(False, "--all", help="Check every stored run (newest first)."),
    name: str | None = typer.Option(None, "--name", help="With --all: only this agent."),
    save: bool = typer.Option(True, "--save/--no-save", help="Store outcome and findings."),
    findings_only: bool = typer.Option(
        False, "--findings-only", help="Only the runtime checks (skip @crashlab.check oracles)."
    ),
    oracles_only: bool = typer.Option(
        False, "--oracles-only", help="Only the @crashlab.check oracles."
    ),
    max_steps: int | None = typer.Option(None, "--max-steps", help="Budget: steps."),
    max_tokens: int | None = typer.Option(None, "--max-tokens", help="Budget: total tokens."),
    max_cost: float | None = typer.Option(None, "--max-cost", help="Budget: USD."),
    max_seconds: float | None = typer.Option(None, "--max-seconds", help="Budget: wall time."),
    baseline: int | None = typer.Option(
        None, "--baseline", help="Compare tool results with this many other runs (drift)."
    ),
    fail_on: str | None = typer.Option(
        None, "--fail-on", help="Exit 1 if a finding is at least: info, warn, error, critical."
    ),
    rules: str | None = typer.Option(
        "auto",
        "--rules",
        help="Declarative rule file (JSON, TOML or YAML). 'auto' discovers "
        ".crashlab/rules.* or [tool.crashlab.rules] in pyproject.toml; 'off' skips.",
    ),
    as_json: bool = typer.Option(False, "--json", help="Machine-readable results."),
    sarif_path: Path | None = typer.Option(  # noqa: B008
        None,
        "--sarif",
        help="Write a SARIF 2.1.0 log of findings and failed checks.",
        metavar="PATH",
    ),
    github_annotations: bool = typer.Option(
        False,
        "--github-annotations",
        help="Print GitHub Actions workflow commands for findings and failed checks.",
    ),
) -> None:
    """Check stored runs: the @crashlab.check outcome oracles (pass / fail), optional
    declarative rules, and the built-in runtime checks (findings). Exit 1 if an
    oracle or rule fails (or --fail-on hits). --sarif PATH writes a SARIF 2.1.0
    log; --github-annotations prints workflow commands for PR annotations."""
    from .checks import evaluate, replace_findings, resolve_config

    console = _console()
    store = Store()
    if fail_on is not None and fail_on not in _SEVERITIES:
        console.print(f"[red]--fail-on must be one of {', '.join(_SEVERITIES)}[/]")
        raise typer.Exit(code=2)
    if all_runs:
        refs = [r["run_id"] for r in store.list_runs(limit=None, name=name)]
        if not refs:
            if as_json:
                typer.echo("[]")
            else:
                what = f"named {name!r} " if name else ""
                console.print(f"No runs {what}to check in {_e(store.root)}.", style="yellow")
            return
    else:
        refs = list(run_refs or ["last"])
    overrides: dict[str, Any] = {}
    budget = {
        "max_steps": max_steps,
        "max_tokens": max_tokens,
        "max_cost_usd": max_cost,
        "max_seconds": max_seconds,
    }
    if any(v is not None for v in budget.values()):
        overrides["budget"] = {k: v for k, v in budget.items() if v is not None}
    if baseline is not None:
        overrides["suspicious_tool_result"] = {"baseline_runs": baseline}
    loaded_rules = []
    if not findings_only:
        from .assertions import RuleError, load_rules

        try:
            loaded_rules = load_rules(rules)
        except RuleError as exc:
            console.print(f"[red]{_e(exc)}[/]")
            raise typer.Exit(code=2) from exc
    many = len(refs) > 1
    failed = False
    report = []
    checked: list[Run] = []
    summary = Table(title="crashlab check", title_justify="left") if many else None
    if summary is not None:
        for col in ("run", "name", "outcome", "findings"):
            if col == "run":
                summary.add_column(col, no_wrap=True, style="cyan")
            else:
                summary.add_column(col, overflow="fold")
    for ref in refs:
        run = _resolve(store, ref)
        results = None if findings_only else _run_oracles(console, run, quiet=many or as_json)
        found = None
        if not oracles_only:
            cfg = resolve_config(overrides or None, base=run.check_config)
            found = evaluate(run, cfg, store=store)
            replace_findings(run, found)
            run.check_config = cfg.model_dump(mode="json")
            from .pricing import run_cost

            run.usage.cost_usd = run_cost(run)
        if loaded_rules:
            from .assertions import evaluate_rules
            from .verify.oracles import apply_outcome

            extra = evaluate_rules(run, loaded_rules)
            results = list(results or []) + extra
            apply_outcome(run, results)
        if results is not None and run.outcome == "fail":
            failed = True
        if found and fail_on and any(f.rank >= SEVERITY_RANK[fail_on] for f in found):
            failed = True
        if save:
            store.update_run(run)
        checked.append(run)
        report.append(
            {
                "run_id": run.run_id,
                "name": run.name,
                "outcome": run.outcome,
                "outcome_reason": run.outcome_reason,
                "checks": [c.model_dump() for c in run.checks],
                "findings": [f.model_dump(mode="json") for f in (found or [])],
                "cost_usd": run.usage.cost_usd,
            }
        )
        if as_json:
            continue
        if summary is not None:
            kinds = ", ".join(
                f"{f.kind}:{f.severity}" for f in sorted(found or [], key=lambda f: -f.rank)
            )
            summary.add_row(
                run.run_id,
                run.name,
                Text(run.outcome, style=_OUTCOME_STYLE.get(run.outcome, "")),
                kinds or "-",
            )
            continue
        if results:
            console.print(_checks_table(results))
            console.print(
                f"outcome: [{_OUTCOME_STYLE.get(run.outcome, '')}]{run.outcome}[/]"
                + (f"  ({run.outcome_reason})" if run.outcome_reason else "")
            )
        elif results is not None:
            console.print(
                f"No @crashlab.check oracles registered for runs named {_e(repr(run.name))}."
            )
        if found is not None:
            if found:
                console.print(_findings_table(found))
            else:
                console.print("runtime checks: no findings")
    if as_json:
        # --all (or several refs) is always a list, even when the store holds one run
        typer.echo(json.dumps(report if many or all_runs else report[0], indent=2, default=str))
    elif summary is not None:
        console.print(summary)
    if sarif_path is not None or github_annotations:
        from .sarif import apply_cli_outputs, build_sarif

        apply_cli_outputs(
            build_sarif(checked, automation_id="crashlab/check"),
            sarif_path=sarif_path,
            github_annotations=github_annotations,
            as_json=as_json,
            echo=None if as_json else (lambda msg: console.print(msg)),
        )
    if failed:
        raise typer.Exit(code=1)


def _run_oracles(console: Console, run: Run, *, quiet: bool) -> list[CheckResult]:
    from .replay.divergence import ReplayError
    from .replay.engine import resolve_entrypoint
    from .verify.oracles import apply_outcome, checks_for, run_checks

    if run.entrypoint:  # importing the agent's module registers its checks
        from ._import_guard import process_wide
        from .replay.engine import placeholder_credentials

        try:  # a module-level OpenAI() needs a key to be built, not to register checks
            with process_wide(run.entrypoint), placeholder_credentials():
                resolve_entrypoint(run.entrypoint)
        except ReplayError as err:
            if not quiet:
                console.print(f"[yellow]could not import {_e(run.entrypoint)}:[/] {_e(err)}")
    specs = checks_for(run.name)
    if not specs:
        return []
    results = run_checks(run, specs)
    apply_outcome(run, results)
    return results


# --- fork ------------------------------------------------------------------------------


def _json_or_text(value: str) -> Any:
    try:
        return json.loads(value)
    except ValueError:
        return value


def _flag_patches(
    *,
    system_append: str | None,
    system_prepend: str | None,
    system_replace: str | None,
    system_insert_after: tuple[str, str] | None,
    system_sub: tuple[str, str] | None,
    system_delete_line: str | None,
    model: str | None,
    params: list[str],
    tool_description: tuple[str, str] | None,
    tool_result: tuple[int, str] | None,
    message: tuple[int, int, str] | None,
    inject_user: tuple[int, str] | None,
) -> list[Any]:
    from . import patch as P

    out: list[Any] = []
    if system_replace is not None:
        out.append(P.SystemPromptPatch(op="replace", text=system_replace))
    if system_insert_after and system_insert_after[0] is not None:
        anchor, text = system_insert_after
        out.append(P.SystemPromptPatch(op="insert_line", after=anchor, text=text))
    if system_sub and system_sub[0] is not None:
        out.append(P.SystemPromptPatch(op="substitute", old=system_sub[0], text=system_sub[1]))
    if system_delete_line is not None:
        out.append(P.SystemPromptPatch(op="delete_line", match=system_delete_line))
    if system_prepend is not None:
        out.append(P.SystemPromptPatch(op="prepend", text=system_prepend))
    if system_append is not None:
        out.append(P.SystemPromptPatch(op="append", text=system_append))
    if model is not None or params:
        kv: dict[str, Any] = {}
        for item in params:
            key, sep, value = item.partition("=")
            if not sep or not key.strip():
                raise typer.BadParameter(f"--param expects key=value, not {item!r}")
            kv[key.strip()] = _json_or_text(value)
        out.append(P.ModelParamPatch(model=model, params=kv))
    if tool_description and tool_description[0] is not None:
        out.append(
            P.ToolDescriptionPatch(tool=tool_description[0], description=tool_description[1])
        )
    if tool_result and tool_result[0] is not None:
        out.append(P.ToolResultPatch(step=tool_result[0], result=_json_or_text(tool_result[1])))
    if message and message[0] is not None:
        out.append(P.MessagePatch(step=message[0], index=message[1], content=message[2]))
    if inject_user and inject_user[0] is not None:
        out.append(P.InjectMessagePatch(step=inject_user[0], role="user", content=inject_user[1]))
    return out


def _fork_patch(source: Run, ref: str) -> Any:
    """``--patch``: a patch file, or a fix on the run's diagnosis (``fix-1`` / ``1``)."""
    from . import patch as P

    if Path(ref).expanduser().is_file() or source.diagnosis is None:
        return P.load(ref)
    from .verify.runner import VerifyError, resolve_fix

    try:
        f = resolve_fix(source, ref)
    except VerifyError:
        return P.load(ref)  # the file error names the path
    if f.as_patch is None:
        raise ValueError(f"{f.fix_id} has no patch")
    return P.as_patchset(f.as_patch)


@app.command("fork")
def fork_cmd(
    run_ref: str = typer.Argument(
        "last", help="Run id, unique id prefix, or 'last' (or: tree RUN, diff CHILD)."
    ),
    sub_ref: str | None = typer.Argument(
        None, metavar="[RUN]", help="With tree / diff: the run (default: last)."
    ),
    at: int | None = typer.Option(
        None,
        "--at",
        help="Fork step N: steps < N replay from the cassette, LLM calls from N go "
        "live with the patch applied.",
    ),
    patch_files: list[str] | None = typer.Option(  # noqa: B008
        None,
        "--patch",
        "-p",
        help="Patch file (.json / .yaml): one patch, a list, or {patches: [...]}; or a fix "
        "id (fix-1) from `crashlab fix`. Repeatable.",
    ),
    system_append: str | None = typer.Option(
        None, "--system-append", help="Append to the system prompt."
    ),
    system_prepend: str | None = typer.Option(
        None, "--system-prepend", help="Prepend to the system prompt."
    ),
    system_replace: str | None = typer.Option(
        None, "--system-replace", help="Replace the system prompt."
    ),
    system_insert_after: tuple[str, str] | None = typer.Option(
        None,
        "--system-insert-after",
        metavar="ANCHOR TEXT",
        help="Insert TEXT as a new line after the system-prompt line containing ANCHOR.",
    ),
    system_sub: tuple[str, str] | None = typer.Option(
        None,
        "--system-sub",
        metavar="OLD NEW",
        help="Replace OLD with NEW in the system prompt.",
    ),
    system_delete_line: str | None = typer.Option(
        None,
        "--system-delete-line",
        metavar="MATCH",
        help="Delete the system-prompt line containing MATCH.",
    ),
    model: str | None = typer.Option(None, "--model", help="Use this model from step N on."),
    params: list[str] | None = typer.Option(  # noqa: B008
        None,
        "--param",
        metavar="KEY=VALUE",
        help="Request parameter (JSON value), e.g. temperature=0.7. Repeatable.",
    ),
    tool_description: tuple[str, str] | None = typer.Option(
        None,
        "--tool-description",
        metavar="TOOL TEXT",
        help="Replace a tool's description.",
    ),
    tool_result: tuple[int, str] | None = typer.Option(
        None,
        "--tool-result",
        metavar="STEP JSON",
        help="Serve this result at tool step STEP instead of running the tool.",
    ),
    message: tuple[int, int, str] | None = typer.Option(
        None,
        "--message",
        metavar="STEP INDEX TEXT",
        help="Replace message INDEX of the request at chat step STEP.",
    ),
    inject_user: tuple[int, str] | None = typer.Option(
        None,
        "--inject-user",
        metavar="STEP TEXT",
        help="Append a user message to the request at chat step STEP.",
    ),
    tools: str = typer.Option(
        "cassette_if_match",
        "--tools",
        help="cassette_if_match (recorded result for identical calls, else live) or live.",
    ),
    allow_live_side_effects: bool = typer.Option(
        False,
        "--allow-live-side-effects",
        help="Run side_effects=True tools live after the fork step (sandboxes only).",
    ),
    dry_run: bool = typer.Option(False, "--dry-run", help="Show the patch diff, run nothing."),
    save_patch: str | None = typer.Option(
        None, "--save-patch", metavar="FILE", help="Write the combined patch as JSON."
    ),
    set_response: list[str] | None = typer.Option(  # noqa: B008
        None,
        "--set-response",
        metavar="TEXT",
        help="Time travel: the LLM reply at step N is TEXT. Repeat for a what-if batch.",
    ),
    set_tool_result: list[str] | None = typer.Option(  # noqa: B008
        None,
        "--set-tool-result",
        metavar="JSON",
        help="Time travel: the tool result at step N is JSON. Repeat for a what-if batch.",
    ),
    stand_in: str | None = typer.Option(
        None,
        "--stand-in",
        metavar="parent|MODULE:FN",
        help="Answer LLM calls after step N with the parent's replies or a function "
        "instead of going live.",
    ),
    live: bool = typer.Option(
        False, "--live", help="Go live after step N (the default unless --stand-in)."
    ),
    json_out: bool = typer.Option(False, "--json", help="Print the result as JSON."),
) -> None:
    """Fork a run at step N with a patch and continue it live ("what if?").

    Steps before N are served from the cassette exactly; from N on the agent's LLM calls
    go live with the patch applied (keys come from the environment as usual). The fork is
    stored as a new run; compare it with [bold]crashlab diff PARENT FORK[/].

    Time travel: [bold]--set-response[/] / [bold]--set-tool-result[/] edit step N itself
    (repeat for a what-if batch), [bold]--stand-in parent[/] keeps the rest offline;
    [bold]crashlab fork tree RUN[/] shows the fork lineage and [bold]crashlab fork diff
    CHILD[/] compares a fork with its parent.
    """
    from . import cli_fork
    from . import patch as P
    from .replay import DivergenceError, ReplayError, fork

    if run_ref in ("tree", "diff"):
        cli_fork.subcommand(run_ref, sub_ref or "last", json_out=json_out)
        return
    if sub_ref is not None:
        raise typer.BadParameter(f"unexpected extra argument {sub_ref!r}")
    if at is None:
        raise typer.BadParameter("Missing option '--at'", param_hint="'--at'")
    time_travel = bool(set_response or set_tool_result or stand_in or json_out or live)
    console = _console()
    store = Store()
    source = _resolve(store, run_ref)
    if tools not in ("cassette_if_match", "live"):
        raise typer.BadParameter("--tools must be cassette_if_match or live")
    try:
        patches = P.PatchSet()
        for path in patch_files or []:
            patches = patches + _fork_patch(source, path)
        patches = patches + _flag_patches(
            system_append=system_append,
            system_prepend=system_prepend,
            system_replace=system_replace,
            system_insert_after=system_insert_after,
            system_sub=system_sub,
            system_delete_line=system_delete_line,
            model=model,
            params=params or [],
            tool_description=tool_description,
            tool_result=tool_result,
            message=message,
            inject_user=inject_user,
        )
        n = len(source.steps)
        fork_step = at + n if at < 0 else at
        rendered = patches.render_diff(source, fork_step=fork_step)
    except (P.PatchError, ValueError, OSError) as err:
        console.print(f"[red]bad patch:[/] {_e(err)}")
        raise typer.Exit(code=2) from err
    if time_travel:
        cli_fork.time_travel(
            source,
            at=at,
            patches=patches,
            responses=set_response or [],
            tool_results=set_tool_result or [],
            stand_in=stand_in,
            live=live,
            json_out=json_out,
            dry_run=dry_run,
            tools=tools,
            allow_live_side_effects=allow_live_side_effects,
            store=store,
        )
        return
    if save_patch:
        Path(save_patch).write_text(patches.to_json(indent=2) + "\n", encoding="utf-8")
        console.print(f"patch written to {_e(save_patch)}")
    title = f"patch for {source.run_id} at step {fork_step}"
    body = rendered if patches else f"no patch: the fork re-runs live from step {fork_step}"
    console.print(Panel(Text(body), title=title, title_align="left"))
    if dry_run:
        return
    prefix = f"steps 0..{fork_step - 1} from the cassette, " if fork_step else ""
    console.print(
        f"Forking [cyan]{source.run_id}[/] ({_e(source.name)}) at step {fork_step}: "
        f"{prefix}live from step {fork_step} ..."
    )
    try:
        branch = fork(
            source,
            at_step=at,
            patch=patches,
            tools=tools,  # type: ignore[arg-type]
            allow_live_side_effects=allow_live_side_effects,
            store_dir=store.root,
        )
    except DivergenceError as err:
        console.print(
            Panel(Text(str(err)), title="[red]fork prefix diverged[/]", title_align="left")
        )
        raise typer.Exit(code=1) from err
    except (ReplayError, P.PatchError) as err:
        console.print(f"[red]cannot fork:[/] {_e(err)}")
        raise typer.Exit(code=2) from err
    if branch.error:
        console.print(
            f"[red]the fork raised[/] {_e(branch.error.type)}: "
            f"{_e(_short(branch.error.detail, 160))}"
        )
    notes = [f for f in branch.findings if f.kind == "fork"]
    for note in notes:
        console.print(f"[yellow]note[/] {_e(note.message)}")
    found = [f for f in branch.findings if f.kind != "fork" and f.rank >= SEVERITY_RANK["warn"]]
    if found:
        console.print(_findings_table(found, "runtime findings in the fork"))
    _print_outcomes(console, source, branch)
    console.print(
        f"fork run [cyan]{branch.run_id}[/] (fork of {source.run_id} at step {fork_step})  "
        f"compare: crashlab diff {source.run_id} {branch.run_id}"
    )


def _outcome_text(run: Run) -> Text:
    return Text(run.outcome, style=_OUTCOME_STYLE.get(run.outcome, ""))


def _print_outcomes(console: Console, a: Run, b: Run) -> None:
    from .compare import diff

    console.print(
        Text("outcome: ")
        + _outcome_text(a)
        + Text(" -> ")
        + _outcome_text(b)
        + Text(f"   ({b.outcome_reason})" if b.outcome_reason else "")
    )
    rd = diff(a, b)
    if rd.checks:
        console.print(_checks_diff_table(rd))


# --- diff ------------------------------------------------------------------------------

_STEP_STYLE = {
    "same": "green",
    "response": "yellow",
    "request": "yellow",
    "different": "red",
    "only_a": "magenta",
    "only_b": "magenta",
}
_STEP_LABEL = {
    "same": "same",
    "response": "≠ response",
    "request": "≠ request",
    "different": "≠ call",
    "only_a": "only A",
    "only_b": "only B",
}


def _check_cell(result: CheckResult | None) -> Text:
    if result is None:
        return Text("-", style="dim")
    msg = f" {_short(result.message, 70)}" if result.message and result.status != "pass" else ""
    return Text(result.status, style=_CHECK_STYLE.get(result.status, "")) + Text(msg)


def _checks_diff_table(rd: Any) -> Table:
    table = Table(title="checks", title_justify="left")
    table.add_column("check", style="bold", no_wrap=True)
    table.add_column("A", overflow="fold")
    table.add_column("B", overflow="fold")
    for c in rd.checks:
        table.add_row(c.name + (" *" if c.changed else ""), _check_cell(c.a), _check_cell(c.b))
    return table


def _step_cell(step: Step | None) -> str:
    if step is None:
        return ""
    inp, out = _step_io(step)
    mark = _SOURCE_MARK.get(step.source, "")
    tool_io = f"{inp} → {out}" if out else inp
    body = out if step.operation == "chat" else tool_io
    if step.error:
        body += f" [{step.error.type.rsplit('.', 1)[-1]}]"
    return f"{step.operation}{mark} {step.name}: {_short(body, 70)}"


def _usage_rows(a: Run, b: Run) -> list[tuple[str, str, str, str]]:
    def delta(x: float | None, y: float | None, fmt: str = "{:+g}") -> str:
        if x is None or y is None or x == y:
            return ""
        return fmt.format(y - x)

    ua, ub = a.usage, b.usage
    rows = [
        ("steps", str(ua.steps), str(ub.steps), delta(ua.steps, ub.steps)),
        ("llm calls", str(ua.llm_calls), str(ub.llm_calls), delta(ua.llm_calls, ub.llm_calls)),
        ("tool calls", str(ua.tool_calls), str(ub.tool_calls), delta(ua.tool_calls, ub.tool_calls)),
        ("errors", str(ua.errors), str(ub.errors), delta(ua.errors, ub.errors)),
        (
            "tokens in",
            str(ua.input_tokens),
            str(ub.input_tokens),
            delta(ua.input_tokens, ub.input_tokens),
        ),
        (
            "tokens out",
            str(ua.output_tokens),
            str(ub.output_tokens),
            delta(ua.output_tokens, ub.output_tokens),
        ),
        (
            "tokens total",
            str(ua.total_tokens),
            str(ub.total_tokens),
            delta(ua.total_tokens, ub.total_tokens),
        ),
    ]
    from .pricing import run_cost

    ca, cb = run_cost(a), run_cost(b)
    if ua.llm_calls or ub.llm_calls:
        rows.append(("est. cost", _cost_text(ca), _cost_text(cb), delta(ca, cb, "{:+.6f}")))
    if ua.wall_time_ms is not None or ub.wall_time_ms is not None:
        wa, wb = (ua.wall_time_ms or 0) / 1000, (ub.wall_time_ms or 0) / 1000
        rows.append(("wall time", f"{wa:.2f}s", f"{wb:.2f}s", f"{wb - wa:+.2f}s"))
    return rows


def _write_text_path(path: str, text: str) -> Path | None:
    """Write ``text`` to ``path``. ``-`` prints to stdout and returns None."""
    body = text if text.endswith("\n") else text + "\n"
    if path == "-":
        typer.echo(body, nl=False)
        return None
    dest = Path(path)
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(body, "utf-8")
    except OSError as exc:
        _console(stderr=True).print(f"[red]cannot write {_e(path)}: {_e(exc)}[/]")
        raise typer.Exit(code=2) from exc
    return dest


def _write_diff_reports(*, html: str | None, markdown: str | None, diff_result: Any,
                        run_a: Run, run_b: Run, console: Any) -> None:  # fmt: skip
    from .diff_report import render_diff_html, render_diff_markdown

    if html is not None:
        out = _write_text_path(html, render_diff_html(diff_result, run_a, run_b))
        if out is not None and console is not None:
            console.print(f"wrote html {_e(out)}")
    if markdown is not None:
        out = _write_text_path(markdown, render_diff_markdown(diff_result, run_a, run_b))
        if out is not None and console is not None:
            console.print(f"wrote markdown {_e(out)}")


@app.command("diff")
def diff_cmd(
    run_a: str = typer.Argument(..., help="First run (id, prefix or 'last')."),
    run_b: str | None = typer.Argument(
        None, help="Second run. Default: if A is a fork or replay, compare it with its parent."
    ),
    full: bool = typer.Option(False, "--full", help="Show the diff of every differing step."),
    as_json: bool = typer.Option(False, "--json", help="Machine-readable summary."),
    html: str | None = typer.Option(
        None,
        "--html",
        help="Write a self-contained HTML side-by-side report to this file (or - for stdout).",
        metavar="PATH",
    ),
    markdown: str | None = typer.Option(
        None,
        "--markdown",
        help="Write a GitHub-flavored Markdown summary to this file (or - for stdout).",
        metavar="PATH",
    ),
    fail_on_regression: bool = typer.Option(
        False,
        "--fail-on-regression",
        help="Exit 1 if Run B regressed versus Run A (CI).",
    ),
    align: str = typer.Option(
        "index",
        "--align",
        help="Step alignment: 'index' (default, pair steps by index) or 'lcs' "
        "(align by longest common subsequence of step kind and name, so inserted or "
        "removed steps do not shift everything after them).",
    ),
) -> None:
    """Compare two runs: outcome and checks, usage side by side, step-by-step divergence.

    --html writes an interactive, self-contained side-by-side report. --markdown writes a
    GitHub-flavored summary (use - for stdout, e.g. ``gh pr comment --body-file``).
    --fail-on-regression exits 1 when Run B failed, grew a new error/warn finding, or a
    check flipped from pass to fail.
    """
    from .compare import diff
    from .diff_report import has_regression

    console = _console()
    store = Store()
    a = _resolve(store, run_a)
    if run_b is None:
        parent = a.forked_from or a.replay_of
        if parent is None:
            console.print("[red]give two runs[/] (A is not a fork or replay of another run)")
            raise typer.Exit(code=2)
        a, b = _resolve(store, parent), a
    else:
        b = _resolve(store, run_b)
    if align not in ("index", "lcs"):
        console.print(f"[red]--align must be 'index' or 'lcs', not {_e(align)}[/]")
        raise typer.Exit(code=2)
    if align == "lcs":
        from .cli_rundiff import print_aligned_diff
        from .rundiff import diff_runs, render_aligned_html

        ad = diff_runs(a, b)
        if markdown is not None:
            console.print("[yellow]--markdown is only written for --align index[/]")
        if html is not None:
            out = _write_text_path(html, render_aligned_html(ad))
            if out is not None and not as_json:
                console.print(f"wrote html {_e(out)}")
        if as_json:
            typer.echo(json.dumps(ad.to_dict(), indent=2, default=str))
        else:
            print_aligned_diff(console, ad, full=full)
        if fail_on_regression:
            from .diff_report import has_regression

            if has_regression(diff(a, b)):
                raise typer.Exit(code=1)
        return
    rd = diff(a, b)
    _write_diff_reports(html=html, markdown=markdown, diff_result=rd, run_a=a, run_b=b,
                        console=None if as_json else console)  # fmt: skip
    if as_json:
        typer.echo(json.dumps(rd.to_dict(), indent=2, default=str))
        if fail_on_regression and has_regression(rd):
            raise typer.Exit(code=1)
        return

    head = Table(title=f"A {a.run_id}  vs  B {b.run_id}", title_justify="left")
    head.add_column("", style="bold", no_wrap=True)
    head.add_column("A", overflow="fold")
    head.add_column("B", overflow="fold")
    head.add_column("Δ", justify="right", no_wrap=True)
    if rd.relation:
        head.add_row("relation", rd.relation, "", "")
    head.add_row("name", a.name, b.name, "")
    head.add_row(
        "status",
        Text(a.status, style=_STATUS_STYLE.get(a.status, "")),
        Text(b.status, style=_STATUS_STYLE.get(b.status, "")),
        "",
    )
    head.add_row(
        "outcome", _outcome_text(a), _outcome_text(b), "changed" if a.outcome != b.outcome else ""
    )
    if a.outcome_reason or b.outcome_reason:
        head.add_row("reason", a.outcome_reason or "", b.outcome_reason or "", "")
    models_a = ", ".join(dict.fromkeys(s.name for s in a.chat_steps())) or "-"
    models_b = ", ".join(dict.fromkeys(s.name for s in b.chat_steps())) or "-"
    head.add_row("model", models_a, models_b, "")
    for label, va, vb, dv in _usage_rows(a, b):
        head.add_row(label, va, vb, dv)
    if a.patch or b.patch:
        head.add_row("patch", a.patch_description or "", b.patch_description or "", "")
    head.add_row("output", _short(a.output, 80), _short(b.output, 80), "")
    console.print(head)
    if rd.checks:
        console.print(_checks_diff_table(rd))
    if rd.findings:
        ft = Table(title="runtime findings", title_justify="left")
        ft.add_column("kind", style="bold", no_wrap=True)
        ft.add_column("A", overflow="fold")
        ft.add_column("B", overflow="fold")
        for fd in rd.findings:
            cells = []
            for fs, worst in ((fd.a, fd.worst_a), (fd.b, fd.worst_b)):
                text = (
                    Text(f"{len(fs)} {worst}", style=_SEV_STYLE.get(worst or "", ""))
                    if fs
                    else Text("-", style="dim")
                )
                if fs:
                    text += Text(f" ({fs[0].message[:70]})", style="dim")
                cells.append(text)
            ft.add_row(fd.kind + (" *" if fd.changed else ""), *cells)
        console.print(ft)

    steps = Table(title="steps", title_justify="left")
    steps.add_column("idx", justify="right", style="cyan")
    steps.add_column("A", overflow="fold")
    steps.add_column("B", overflow="fold")
    steps.add_column("", no_wrap=True)
    for sd in rd.steps:
        label = _STEP_LABEL[sd.status]
        if sd.fields and sd.status in ("request", "response"):
            label += " (" + ", ".join(sd.fields[:3]) + ")"
        steps.add_row(
            str(sd.idx),
            _step_cell(sd.a),
            _step_cell(sd.b),
            Text(label, style=_STEP_STYLE[sd.status]),
        )
    if rd.steps:
        console.print(steps)
    shown = [s for s in rd.steps if not s.same and s.detail()]
    for sd in shown if full else shown[:1]:
        console.print(
            Panel(
                Text(sd.detail()),
                title=f"step {sd.idx}: {_STEP_LABEL[sd.status]}",
                title_align="left",
            )
        )
    console.print(rd.summary())
    if fail_on_regression and has_regression(rd):
        raise typer.Exit(code=1)


@app.command("flakes")
def flakes_cmd(
    name: str | None = typer.Option(None, "--name", help="Only runs of this agent name."),
    limit: int = typer.Option(500, "--limit", "-n", help="Newest runs to scan (0 = all)."),
    min_runs: int = typer.Option(2, "--min-runs", help="Runs of one input needed (>= 2)."),
    min_severity: str = typer.Option(
        "warn", "--min-severity", help="Lowest finding severity that counts as bad."
    ),
    across_versions: bool = typer.Option(
        False, "--across-versions", help="Group runs of different code versions together."
    ),
    show_all: bool = typer.Option(False, "--all", help="Also list inputs that never varied."),
    as_json: bool = typer.Option(False, "--json", help="Print JSON."),
    fail_on_flaky: bool = typer.Option(
        False, "--fail-on-flaky", help="Exit 1 when a flaky input is found (CI)."
    ),
) -> None:
    """Find flaky inputs: the same agent, input and code version passing in some runs
    and failing (raising, a check, a finding) in others."""
    from .flakes import find_flakes, render_text

    try:
        groups = find_flakes(Store(), name=name, limit=limit or None, min_runs=min_runs,
                             min_severity=min_severity, across_versions=across_versions,
                             include_stable=True)  # fmt: skip
    except ValueError as exc:
        _console(stderr=True).print(f"[red]{_e(exc)}[/]")
        raise typer.Exit(code=2) from exc
    if as_json:
        shown = groups if show_all else [g for g in groups if g.flaky]
        typer.echo(json.dumps([g.to_dict() for g in shown], indent=2, default=str))
    else:
        for line in render_text(groups, show_stable=show_all):
            typer.echo(line)
    if fail_on_flaky and any(g.flaky for g in groups):
        raise typer.Exit(code=1)


# --- export / import -------------------------------------------------------------------


@app.command("export")
def export_cmd(
    run_ref: str = typer.Argument("last", help="Run id, unique id prefix, or 'last'."),
    output: Path | None = typer.Option(  # noqa: B008
        None,
        "--output",
        "-o",
        help="File to write (default: <run_id>.jsonl or .otel.json / .otlp.json / .trace.json).",
    ),
    fmt: str | None = typer.Option(
        None,
        "--format",
        help="jsonl (portable cassette, default), otlp-json or otel (OTLP/JSON), "
        "or chrome-trace (Perfetto / chrome://tracing).",
    ),
    otlp: bool = typer.Option(
        False, "--otlp", help="Send the run as an OpenTelemetry trace over OTLP/HTTP JSON."
    ),
    endpoint: str | None = typer.Option(
        None,
        "--endpoint",
        help="With --otlp: collector URL (default: OTEL_EXPORTER_OTLP_* env or http://localhost:4318).",
    ),
    headers: list[str] | None = typer.Option(  # noqa: B008
        None,
        "--headers",
        "--header",
        help="With --otlp: HTTP header as key=value (repeatable).",
        metavar="KEY=VALUE",
    ),
    otlp_content: str | None = typer.Option(
        None,
        "--content",
        help="OTLP content: tools (default), all (also LLM messages and run input/output), "
        "or none.",
    ),
    max_attr_length: int | None = typer.Option(
        None,
        "--max-attr-length",
        min=1,
        help="OTLP: truncate string attributes to this many characters (default 1024).",
    ),
    service_name: str | None = typer.Option(
        None, "--service-name", help="OTLP: service.name (default: OTEL_SERVICE_NAME or crashlab)."
    ),
    otlp_timeout: float | None = typer.Option(
        None, "--timeout", help="With --otlp: HTTP timeout in seconds (default 10)."
    ),
    otlp_encoding: str | None = typer.Option(
        None,
        "--otlp-encoding",
        help="With --otlp: auto (default; JSON, then protobuf if the collector returns 415), "
        "json or protobuf.",
    ),
    no_children: bool = typer.Option(
        False, "--no-children", help="OTLP: export only this run, without linked child runs."
    ),
) -> None:
    """Write one run as JSONL, OTLP/JSON or a Chrome trace, or send it over OTLP/HTTP.

    JSONL is the shareable cassette (redaction runs again on the way out). otel and
    chrome-trace include linked child runs when they are in the store.
    """

    def usage(message: str) -> None:
        _console(stderr=True).print(f"[red]{message}[/]")
        raise typer.Exit(code=2)

    requested = (fmt or "jsonl").strip().lower().replace("_", "-")
    if otlp:
        if fmt is not None and requested not in ("otlp-json", "otlp", "otlp/json"):
            usage("--otlp cannot be combined with this --format")
        if output is not None:
            usage("--otlp sends the trace; use --format otlp-json -o FILE to write a file")
    elif endpoint is not None or headers or otlp_timeout is not None or otlp_encoding is not None:
        usage("--endpoint, --headers, --timeout and --otlp-encoding require --otlp")
    if otlp or requested == "otlp-json":
        from .cli_otlp import handle

        handle(
            run_ref,
            output,
            send=otlp,
            endpoint=endpoint,
            headers=headers,
            content=otlp_content,
            max_attr_length=max_attr_length,
            service_name=service_name,
            timeout=otlp_timeout,
            no_children=no_children,
            encoding=otlp_encoding,
        )
        return
    if (
        otlp_content is not None
        or max_attr_length is not None
        or service_name is not None
        or no_children
    ):
        usage(
            "--content, --max-attr-length, --service-name and --no-children require "
            "--otlp or --format otlp-json"
        )
    fmt = fmt or "jsonl"

    from .store import export_run

    kind = fmt.strip().lower().replace("_", "-")
    aliases = {
        "jsonl": "jsonl",
        "otel": "otel",
        "otlp": "otel",
        "otlp/json": "otel",
        "chrome-trace": "chrome-trace",
        "chrome": "chrome-trace",
        "perfetto": "chrome-trace",
    }
    if kind not in aliases:
        _console().print("[red]--format must be jsonl, otel, otlp-json or chrome-trace[/]")
        raise typer.Exit(code=2)
    kind = aliases[kind]
    store = Store()
    try:
        run_id = store.resolve_run_id(run_ref)
    except RunNotFoundError as exc:
        _console().print(f"[red]{_e(exc)}[/]")
        raise typer.Exit(code=1) from exc
    if kind == "jsonl":
        path = export_run(store, run_id, output or Path(f"{run_id}.jsonl"))
        _console().print(f"exported {run_id} -> {_e(path)}")
        return
    run = store.load_run(run_id)
    if kind == "otel":
        from .otel import to_otlp

        payload = to_otlp(run, store=store)
        dest = output or Path(f"{run_id}.otel.json")
    else:
        from .otel import to_chrome_trace

        payload = to_chrome_trace(run, store=store)
        dest = output or Path(f"{run_id}.trace.json")
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str) + "\n", "utf-8")
    _console().print(f"exported {run_id} ({kind}) -> {_e(dest)}")


_IMPORT_FORMATS = ("auto", "jsonl", "otel", "langfuse", "openinference", "langsmith")
_IMPORT_SUFFIXES = (".json", ".jsonl", ".zip")


def _is_crashlab_jsonl(path: Path) -> bool:
    """The file's first line is a crashlab export header (or is not JSON at all, in which
    case the JSONL importer gives the error message it always did)."""
    try:
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    head = json.loads(line)
                    return not isinstance(head, dict) or head.get("type") == "crashlab.run"
    except (OSError, ValueError):
        return True
    return True


@app.command("import")
def import_cmd(
    paths: list[Path] = typer.Argument(  # noqa: B008
        ...,
        help="Exported .jsonl files, .crashlab.zip bundles, or traces from another tool "
        "(.json / .jsonl, or a directory of them).",
    ),
    replace: bool = typer.Option(False, "--replace", help="Overwrite runs that already exist."),
    fmt: str = typer.Option(
        "auto",
        "--format",
        help="auto, jsonl (a crashlab export), otel (OTLP/JSON GenAI), langfuse, "
        "openinference (Arize Phoenix) or langsmith. auto detects it.",
    ),
    as_json: bool = typer.Option(False, "--json", help="Print the imported runs as JSON."),
) -> None:
    """Add exported runs, or traces from other tools, to the store ($CRASHLAB_DIR or ./.crashlab).

    A ``.zip`` / ``.crashlab.zip`` path is imported as a debug bundle
    (``crashlab unbundle``). Traces from OpenTelemetry GenAI (OTLP/JSON), Langfuse,
    OpenInference / Arize Phoenix and LangSmith become runs you can ``show``,
    ``diagnose``, ``check`` and ``eval`` (see docs/importing-traces.md). ``--replace``
    overwrites runs that are already there.
    """
    from .ingest import IngestError, load_path, save_runs
    from .store import import_run

    console = _console()
    if fmt not in _IMPORT_FORMATS:
        console.print(f"[red]--format must be one of {', '.join(_IMPORT_FORMATS)}[/]")
        raise typer.Exit(code=2)
    store = Store()
    files: list[Path] = []
    for path in paths:
        if path.is_dir():
            found = sorted(
                p for p in path.iterdir() if p.is_file() and p.suffix.lower() in _IMPORT_SUFFIXES
            )
            if not found:
                console.print(
                    f"[red]{_e(path)}: is a directory with no .json, .jsonl or .zip files[/]"
                )
                raise typer.Exit(code=2)
            files.extend(found)
        elif path.is_file():
            files.append(path)
        else:
            console.print(f"[red]{_e(path)}: no such file[/]")
            raise typer.Exit(code=2)
    done: list[dict[str, Any]] = []
    for path in files:
        if path.suffix.lower() == ".zip":
            from .bundle import BundleError, import_bundle

            try:
                ids = import_bundle(store, path)
            except (OSError, ValueError, BundleError) as err:
                console.print(f"[red]{_e(path)}: {_e(err)}[/]")
                raise typer.Exit(code=2) from err
            for run_id in ids:
                done.append(
                    {"run_id": run_id, "added": True, "path": str(path), "format": "bundle"}
                )
                if not as_json:
                    console.print(f"imported: {run_id}  ({_e(path)})")
            continue
        if fmt == "jsonl" or (
            fmt == "auto" and path.suffix.lower() == ".jsonl" and _is_crashlab_jsonl(path)
        ):
            try:
                run_id, added = import_run(store, path, replace=replace)
            except (OSError, ValueError) as err:
                console.print(f"[red]{_e(path)}: {_e(err)}[/]")
                raise typer.Exit(code=2) from err
            done.append({"run_id": run_id, "added": added, "path": str(path), "format": "jsonl"})
            if not as_json:
                console.print(f"{'imported' if added else 'already there'}: {run_id}  ({_e(path)})")
            continue
        try:
            runs = load_path(path, fmt)
            saved = save_runs(store, runs, replace=replace)
        except (OSError, ValueError, IngestError) as err:
            console.print(f"[red]{_e(path)}: {_e(err)}[/]")
            raise typer.Exit(code=2) from err
        for run, (run_id, added) in zip(runs, saved, strict=True):
            source = (run.env.get("metadata") or {}).get("source")
            done.append(
                {
                    "run_id": run_id,
                    "added": added,
                    "path": str(path),
                    "format": source,
                    "name": run.name,
                    "steps": len(run.steps),
                }  # fmt: skip
            )
            if not as_json:
                console.print(
                    f"{'imported' if added else 'already there'}: {run_id}  "
                    f"({_e(path)}, {source}, {len(run.steps)} steps)"
                )
    if as_json:
        typer.echo(json.dumps({"store": str(store.root), "runs": done}, indent=2))
        return
    console.print(f"store: {_e(store.root)}")


def _unwrap(doc: str) -> str:
    """A docstring as help text: paragraphs kept, hard line breaks inside them joined
    (rich then wraps to the terminal; the source wrap made ragged lines)."""
    import inspect as _inspect

    paras = re.split(r"\n\s*\n", _inspect.cleandoc(doc))
    return "\n\n".join(" ".join(p.split()) for p in paras if p.strip())


def _first_sentence(text: str, limit: int = 60) -> str:
    """The command list's one-liner: the first sentence (not split at "e.g."), cut at a
    word boundary."""
    first = text.split("\n\n", 1)[0]
    m = re.match(r"(.+?(?<!e\.g)(?<!i\.e)\.)(\s+[A-Z(`]|$)", first)
    out = m.group(1).rstrip(".") if m else first
    if len(out) > limit:
        out = out[: limit - 1].rsplit(" ", 1)[0].rstrip(",;:") + "…"
    return out


# `crashlab --help`: the commands grouped in the order a failing run is handled
_HELP_PANELS = (
    (
        "Inspect",
        (
            "ls",
            "show",
            "context",
            "audit-tools",
            "search",
            "cluster",
            "watch",
            "report",
            "diff",
            "check",
            "flakes",
            "stats",
            "anomalies",
            "top",
            "optimize",
            "timeline",
            "ui",
            "view",
        ),
    ),  # fmt: skip
    ("Store", ("tag", "rm", "prune", "audit-secrets", "redact-run")),
    ("Ops", ("doctor", "init", "profile", "mcp-server")),
    (
        "Diagnose and fix",
        (
            "triage",
            "bisect",
            "diagnose",
            "fix",
            "verify",
            "repair",
            "export-test",
            "guard-report",
            "memory",
            "state",
            "agents",
            "blame",
        ),
    ),
    (
        "Evaluate",
        (
            "eval",
            "sweep",
            "rules",
            "score",
            "judge",
            "simulate",
            "baseline",
            "prompts",
            "contracts",
        ),
    ),
    ("Replay and fork", ("replay", "fork", "stress", "fuzz", "proxy")),
    (
        "Share and benchmark",
        ("export", "import", "sarif", "bundle", "unbundle", "dataset", "bench", "ci-summary"),
    ),
)


def _tidy_command_help(info: Any) -> None:
    doc = info.help or (info.callback.__doc__ if getattr(info, "callback", None) else None)
    if not doc:
        return
    info.help = _unwrap(doc)
    if info.short_help is None:
        info.short_help = _first_sentence(info.help)


def _tidy_help(typer_app: typer.Typer) -> None:
    order = {name: i for i, (_, names) in enumerate(_HELP_PANELS) for name in names}
    panel = {name: title for title, names in _HELP_PANELS for name in names}
    rank = [n for _, names in _HELP_PANELS for n in names]
    typer_app.registered_commands.sort(
        key=lambda c: (order.get(c.name or "", 99), rank.index(c.name) if c.name in rank else 99)
    )

    def _apply_help(info, *, callback=None) -> None:
        if info.name in panel and not isinstance(info.rich_help_panel, str):
            info.rich_help_panel = panel[info.name]
        doc = info.help or (callback.__doc__ if callback else None)
        if not doc:
            return
        info.help = _unwrap(doc)
        if info.short_help is None:
            info.short_help = _first_sentence(info.help)

    for info in getattr(typer_app, "registered_groups", []):
        typ = getattr(info, "typer_instance", None)
        if typ is not None:
            for sub in typ.registered_commands:
                _tidy_command_help(sub)

    for info in typer_app.registered_commands:
        _apply_help(info, callback=info.callback)
    for info in getattr(typer_app, "registered_groups", []):
        inst = getattr(info, "typer_instance", None)
        _apply_help(info, callback=inst)


from . import cli_anomaly as _cli_anomaly  # noqa: E402,F401  registers anomalies
from . import cli_audit as _cli_audit  # noqa: E402,F401  registers context / audit-tools
from . import cli_baseline as _cli_baseline  # noqa: E402,F401  registers baseline
from . import cli_bisect as _cli_bisect  # noqa: E402,F401  registers bisect
from . import cli_bundle as _cli_bundle  # noqa: E402,F401  registers bundle / unbundle / audit-secrets / redact-run
from . import cli_chaos as _cli_chaos  # noqa: E402,F401  registers stress
from . import cli_ci_summary as _cli_ci_summary  # noqa: E402,F401  registers ci-summary
from . import cli_contracts as _cli_contracts  # noqa: E402,F401  registers contracts
from . import cli_debug as _cli_debug  # noqa: E402,F401  registers search / cluster / watch
from . import cli_eval as _cli_eval  # noqa: E402,F401  registers eval / sweep
from . import cli_fork as _cli_fork  # noqa: E402,F401  fork tree / fork diff / time travel
from . import cli_fuzz as _cli_fuzz  # noqa: E402,F401  registers dataset / fuzz
from . import cli_guard as _cli_guard  # noqa: E402,F401  registers guard-report
from . import cli_judges as _cli_judges  # noqa: E402,F401  registers judge
from . import cli_mcp_server as _cli_mcp_server  # noqa: E402,F401  registers mcp-server
from . import cli_memory as _cli_memory  # noqa: E402,F401  registers memory / state
from . import cli_multiagent as _cli_multiagent  # noqa: E402,F401  registers agents / blame
from . import cli_obs as _cli_obs  # noqa: E402,F401  registers stats / timeline / ui
from . import cli_ops as _cli_ops  # noqa: E402,F401  registers doctor / init / profile
from . import cli_optimize as _cli_optimize  # noqa: E402,F401  registers optimize
from . import cli_prompts as _cli_prompts  # noqa: E402,F401  registers prompts
from . import cli_proxy as _cli_proxy  # noqa: E402,F401  registers proxy
from . import cli_repair as _cli_repair  # noqa: E402,F401  registers repair
from . import cli_rubrics as _cli_rubrics  # noqa: E402,F401  registers score
from . import cli_rules as _cli_rules  # noqa: E402,F401  registers rules
from . import cli_sarif as _cli_sarif  # noqa: E402,F401  registers sarif
from . import cli_sim as _cli_sim  # noqa: E402,F401  registers simulate
from . import cli_store as _cli_store  # noqa: E402,F401  registers tag / rm / prune
from . import cli_top as _cli_top  # noqa: E402,F401  registers top
from . import cli_view as _cli_view  # noqa: E402,F401  registers view

_tidy_help(app)
_tidy_help(_cli_baseline.baseline_app)
_tidy_help(_cli_fuzz.dataset_app)


def run() -> None:
    """Console entry point: ``app`` plus clean one-line errors for an unusable store."""
    from .store import StoreError

    try:
        app()
    except StoreError as exc:
        _console().print(f"[red]{_e(exc)}[/]")
        raise SystemExit(2) from None


if __name__ == "__main__":  # pragma: no cover
    run()
