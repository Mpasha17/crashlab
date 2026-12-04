"""``crashlab agents`` and ``crashlab blame``: multi-agent graphs, handoffs and blame."""

from __future__ import annotations

import json
from typing import Any

import typer
from rich.tree import Tree

from .cli import Table, _console, _cost_text, _e, app
from .store import RunNotFoundError, Store


def _load(run_ref: str, as_json: bool, console: Any) -> Any:
    try:
        return Store().load_run(run_ref)
    except RunNotFoundError as exc:
        if as_json:
            typer.echo(json.dumps({"ok": False, "error": str(exc)}, indent=2))
        else:
            console.print(f"[red]{_e(str(exc))}[/]")
        raise typer.Exit(code=2) from exc


_STATUS_STYLE = {"ok": "green", "error": "red", "no_result": "yellow", "dropped": "red"}


def _edge_label(e: Any) -> str:
    style = _STATUS_STYLE.get(e.status, "white")
    text = f"[{style}]{e.kind}[/]"
    if e.status != "ok":
        text += f" [{style}]({e.status.replace('_', ' ')})[/]"
    if e.message:
        text += f' [dim]"{_e(e.message[:70])}"[/]'
    if e.result:
        text += f" [dim]-> {_e(e.result[:50])}[/]"
    return text


def _node_label(n: Any) -> str:
    if n.kind == "run":
        return f"[bold]{_e(n.name)}[/] [dim](run)[/]"
    bits = [f"{n.llm_calls} llm", f"{n.tool_calls} tool"]
    if n.errors:
        bits.append(f"[red]{n.errors} error(s)[/]")
    return f"[bold]{_e(n.name)}[/] [dim]({', '.join(bits)})[/]"


def _grow(tree: Tree, graph: Any, name: str, seen: set[str]) -> None:
    for e in graph.children(name):
        child = graph.nodes.get(e.to_agent)
        label = f"{_edge_label(e)} → "
        if child is None:
            tree.add(label + f"[red]{_e(e.to_agent)}[/] [dim](never ran)[/]")
        elif e.to_agent in seen:
            tree.add(label + f"[bold]{_e(e.to_agent)}[/] [dim](↩ shown above)[/]")
        else:
            branch = tree.add(label + _node_label(child))
            _grow(branch, graph, e.to_agent, seen | {e.to_agent})


@app.command("agents")
def agents_cmd(
    run_ref: str = typer.Argument("last", help="Run id, unique prefix, or 'last'."),
    as_json: bool = typer.Option(False, "--json", help="Print the graph and findings as JSON."),
    mermaid: bool = typer.Option(False, "--mermaid", help="Print the graph as a Mermaid diagram."),
    dot: bool = typer.Option(False, "--dot", help="Print the graph as Graphviz DOT."),
    strict: bool = typer.Option(
        False, "--strict", help="Exit 1 when multi-agent problems are found."
    ),
) -> None:
    """Show which agents took part in a run, who handed work to whom, and what went wrong.

    Rebuilds the agent graph from the recording (handoffs, agents called as tools,
    sub-agents labelled with crashlab.agent): a tree of agents with the message passed on
    each edge, a per-agent table of steps, tokens, cost and errors, and the multiagent.*
    findings (handoff ping-pong, dropped handoffs, context lost across a handoff, runaway
    and orphan agents). --mermaid and --dot print only the diagram. Exit 0 (1 with
    --strict when there are findings), 2 if the run does not exist.
    """
    from .multiagent import analyze, build_graph

    console = _console(stderr=as_json)
    run = _load(run_ref, as_json, console)
    graph = build_graph(run)
    if mermaid or dot:
        if mermaid:
            typer.echo(graph.mermaid(), nl=False)
        if dot:
            typer.echo(graph.dot(), nl=False)
        return
    findings = [a.finding for a in analyze(run, graph)]
    if as_json:
        typer.echo(json.dumps({"ok": not findings, "run_id": run.run_id, "name": run.name,
                               "graph": graph.to_dict(),
                               "findings": [f.model_dump(mode="json") for f in findings]},
                              indent=2, default=str))  # fmt: skip
        raise typer.Exit(code=1 if strict and findings else 0)
    if not graph.nodes:
        console.print(
            f"no agent labels in run {_e(run.run_id)} ({_e(run.name)}); label sub-agents "
            "with `with crashlab.agent(name):` or crashlab.wrap(client, agent=...)"
        )
        return
    entry = graph.nodes.get(graph.entry) if graph.entry else None
    tree = Tree(f"agent graph: {_e(run.run_id)} ({_e(run.name)})")
    seen = {graph.entry} if graph.entry else set()
    root = tree.add(_node_label(entry)) if entry is not None else tree
    if graph.entry:
        _grow(root, graph, graph.entry, seen)
    shown = set(seen) | {e.to_agent for e in graph.edges}
    for name, node in graph.nodes.items():
        if name not in shown:
            branch = tree.add(_node_label(node) + " [yellow](not connected)[/]")
            _grow(branch, graph, name, {name})
    console.print(tree)
    table = Table(title="agents")
    for col in ("agent", "steps", "llm", "tools", "tokens", "cost", "errors", "first error"):
        table.add_column(col)
    for n in graph.nodes.values():
        if n.kind != "agent":
            continue
        cost = _cost_text(n.cost_usd) if n.cost_usd is not None else ""
        first = "" if n.first_error is None else f"step {n.first_error}"
        errors = f"[red]{n.errors}[/]" if n.errors else "0"
        table.add_row(
            _e(n.name), str(len(n.steps)), str(n.llm_calls), str(n.tool_calls),
            str(n.total_tokens or ""), cost, errors, first,
        )  # fmt: skip
    console.print(table)
    if not graph.edges:
        console.print("[dim]no handoffs or delegations recorded between these agents[/]")
    if not findings:
        console.print("no multi-agent problems")
        return
    ftable = Table(title="multi-agent findings")
    for col in ("kind", "severity", "steps", "what"):
        ftable.add_column(col)
    for f in findings:
        ftable.add_row(
            _e(f.kind), f.severity, ", ".join(str(i) for i in f.steps[:6]), _e(f.message)
        )
    console.print(ftable)
    raise typer.Exit(code=1 if strict else 0)


@app.command("blame")
def blame_cmd(
    run_ref: str = typer.Argument("last", help="Run id, unique prefix, or 'last'."),
    as_json: bool = typer.Option(False, "--json", help="Print the ranking as JSON."),
) -> None:
    """Rank which agent first introduced the error in a failed multi-agent run.

    Takes each agent's first faulty step (an error, an error-level finding, or a handoff it
    dropped or passed on without context) and follows the handoff and delegation edges: a
    fault that an upstream agent's earlier fault explains is propagated, the rest are root
    causes, ranked by how much damage follows from them. Exit 0 when there is something to
    blame or nothing failed, 1 when the run failed but no agent can be blamed, 2 if the run
    does not exist.
    """
    from .multiagent import blame

    console = _console(stderr=as_json)
    run = _load(run_ref, as_json, console)
    report = blame(run)
    unexplained = report.failed and not report.ranking
    if as_json:
        typer.echo(json.dumps({"ok": not unexplained, **report.to_dict()}, indent=2, default=str))
        raise typer.Exit(code=1 if unexplained else 0)
    if not report.ranking:
        console.print(
            f"{_e(report.note or 'nothing to blame')} (run {_e(run.run_id)}, {_e(run.name)})"
        )
        raise typer.Exit(code=1 if unexplained else 0)
    table = Table(title=f"blame: {run.run_id} ({run.name})")
    for col in ("rank", "agent", "share", "role", "first fault", "why"):
        table.add_column(col)
    for i, b in enumerate(report.ranking, 1):
        role = b.role if b.caused_by is None else f"{b.role} (from {b.caused_by})"
        fault = "" if b.first_fault is None else f"step {b.first_fault}"
        table.add_row(str(i), _e(b.agent), f"{b.score:.0%}", _e(role), fault, _e(b.reason))
    console.print(table)
    top = report.ranking[0]
    tail = f"; downstream: {', '.join(top.downstream)}" if top.downstream else ""
    console.print(f"most likely: [bold]{_e(top.agent)}[/]{_e(tail)}")
    if report.note:
        console.print(f"[dim]{_e(report.note)}[/]")
