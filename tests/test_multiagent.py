# ruff: noqa: E501
"""Multi-agent debugging: agent graph, multiagent.* detectors, blame, crashlab agents / blame."""

from __future__ import annotations

import json
import re
from typing import Any

import pytest
from typer.testing import CliRunner

import crashlab
from crashlab import multiagent as ma
from crashlab.checks import ChecksConfig, evaluate
from crashlab.checks.detectors import KINDS
from crashlab.cli import app
from crashlab.models import ErrorInfo, Finding, Run, Step
from crashlab.store import Store

runner = CliRunner()
_ANSI = re.compile(r"\x1b\[[0-9;]*m")
MA_KINDS = (
    "multiagent.ping_pong",
    "multiagent.dropped_handoff",
    "multiagent.context_lost",
    "multiagent.runaway_agent",
    "multiagent.orphan_agent",
)
USER = {
    "role": "user",
    "parts": [{"type": "text", "content": "Refund order A100 for priya@example.com"}],
}


def _plain(text: str) -> str:
    return _ANSI.sub("", text)


def _call(cid: str, name: str, args: Any = None) -> dict[str, Any]:
    return {"role": "assistant", "parts": [{"type": "tool_call", "id": cid, "name": name,
                                             "arguments": args or {}}]}  # fmt: skip


def _answer(cid: str, out: str) -> dict[str, Any]:
    return {"role": "tool", "parts": [{"type": "tool_call_response", "id": cid, "response": out}]}


def _text(role: str, text: str) -> dict[str, Any]:
    return {"role": role, "parts": [{"type": "text", "content": text}]}


def _chat(idx: int, agent: str | None, messages: list[dict[str, Any]], *,
          call: tuple[str, str] | tuple[str, str, dict] | None = None, text: str = "",
          tokens: tuple[int, int] | None = None, error: bool = False,
          cost: float | None = None, span: str | None = None,
          parent: str | None = None, status: int | None = None) -> Step:  # fmt: skip
    resp: dict[str, Any] = {"messages": [], "tool_calls": []}
    if call:
        args = call[2] if len(call) > 2 else {}
        resp["tool_calls"] = [
            {"id": call[0], "type": "function", "name": call[1], "arguments": args}
        ]
        resp["messages"] = [_call(call[0], call[1], args)]
    if text:
        resp["messages"] = [_text("assistant", text)]
    attrs: dict[str, Any] = {"gen_ai.request.model": "m"}
    if agent:
        attrs["gen_ai.agent.name"] = agent
    if tokens:
        attrs["gen_ai.usage.input_tokens"], attrs["gen_ai.usage.output_tokens"] = tokens
    if cost is not None:
        attrs["crashlab.usage.cost_usd"] = cost
    return Step(
        run_id="r", idx=idx, span_id=span or f"s{idx}", parent_span_id=parent, operation="chat",
        name="m", request_hash="h", request={"system": f"You are {agent}.", "messages": messages},
        response=None if error else resp, attributes=attrs,
        error=ErrorInfo(type="APIError" if status is None else "openai.RateLimitError",
                        message="boom" if status is None else f"Error code: {status}",
                        status_code=status) if error else None,
    )  # fmt: skip


def _tool(idx: int, agent: str | None, name: str, *, cid: str | None = None, args: Any = None,
          result: Any = "ok", error: str | None = None, span: str | None = None,
          parent: str | None = None) -> Step:  # fmt: skip
    attrs: dict[str, Any] = {}
    if agent:
        attrs["gen_ai.agent.name"] = agent
    if cid:
        attrs["gen_ai.tool.call.id"] = cid
    return Step(
        run_id="r", idx=idx, span_id=span or f"t{idx}", parent_span_id=parent,
        operation="execute_tool", name=name, request_hash="h", request={"args": args or {}},
        response=None if error else {"result": result}, attributes=attrs,
        error=ErrorInfo(type="ToolError", message=error, is_tool_error=True) if error else None,
    )  # fmt: skip


def _invoke(idx: int, agent: str, *, args: Any = None, result: Any = "done", error: str | None = None,
            span: str | None = None, parent: str | None = None) -> Step:  # fmt: skip
    return Step(
        run_id="r", idx=idx, span_id=span or f"i{idx}", parent_span_id=parent,
        operation="invoke_agent", name=agent, request_hash="h", request={"args": args or {}},
        response=None if error else {"result": result},
        attributes={"gen_ai.agent.name": agent},
        error=ErrorInfo(type="RuntimeError", message=error) if error else None,
    )  # fmt: skip


def _run(steps: list[Step], **kw: Any) -> Run:
    kw.setdefault("status", "ok")
    return Run(run_id="r", name="support", entrypoint="x:y", steps=steps, **kw)


def _kinds(run: Run, cfg: Any = None) -> list[str]:
    return [
        f.kind for f in evaluate(run, cfg or ChecksConfig()) if f.kind.startswith("multiagent.")
    ]


def _oa_handoff(*, full_history: bool = True) -> Run:
    """triage hands the conversation to refunds (OpenAI Agents SDK shape). Without
    ``full_history`` the receiver starts a fresh conversation that lacks the user's facts."""
    h = [USER, _call("c1", "transfer_to_refunds"), _answer("c1", '{"assistant": "refunds"}')]
    first = h if full_history else [_text("user", "please help")]
    return _run(
        [
            _chat(0, "triage", [USER], call=("c1", "transfer_to_refunds"), tokens=(100, 10)),
            _chat(1, "refunds", first, call=("c2", "lookup_order"), tokens=(200, 20)),
            _tool(2, "refunds", "lookup_order", cid="c2", args={"order_id": "A100"}),
            _chat(
                3,
                "refunds",
                first + [_call("c2", "lookup_order"), _answer("c2", "40")],
                text="Refunded 40.",
                tokens=(300, 30),
            ),
        ]
    )


def _chain(pairs: list[tuple[str, str]]) -> Run:
    """A chain of handoffs: each agent's turn hands to the next one."""
    hist: list[dict[str, Any]] = [USER]
    steps: list[Step] = []
    for i, (a, b) in enumerate(pairs):
        cid = f"c{i}"
        steps.append(_chat(i, a, list(hist), call=(cid, f"transfer_to_{b}")))
        hist += [_call(cid, f"transfer_to_{b}"), _answer(cid, f'{{"assistant": "{b}"}}')]
    last = pairs[-1][1]
    steps.append(_chat(len(pairs), last, list(hist), text="done"))
    return _run(steps)


# --- graph ------------------------------------------------------------------------------


def test_graph_nodes_edges_and_message() -> None:
    g = ma.build_graph(_oa_handoff())
    assert list(g.nodes) == ["triage", "refunds"] and g.entry == "triage"
    refunds = g.nodes["refunds"]
    assert refunds.steps == [1, 2, 3] and refunds.llm_calls == 2 and refunds.tool_calls == 1
    assert refunds.total_tokens == 550 and g.nodes["triage"].total_tokens == 110
    (e,) = g.edges
    assert (e.kind, e.from_agent, e.to_agent, e.tool, e.status) == (
        "handoff",
        "triage",
        "refunds",
        "transfer_to_refunds",
        "ok",
    )
    assert (e.via_step, e.step) == (0, 1) and "A100" in e.message
    assert json.loads(json.dumps(g.to_dict()))["entry"] == "triage"


def test_graph_without_agent_labels_is_empty() -> None:
    g = ma.build_graph(_run([_chat(0, None, [USER], text="hi")]))
    assert g.nodes == {} and g.edges == [] and ma.analyze(_run([_chat(0, None, [USER])])) == []


def test_graph_counts_errors_and_first_error() -> None:
    run = _run([
        _chat(0, "a", [USER], call=("c", "t")),
        _tool(1, "a", "t", cid="c", error="nope"),
        _chat(2, "b", [USER], text="x", error=True),
    ])  # fmt: skip
    g = ma.build_graph(run)
    assert (g.nodes["a"].errors, g.nodes["a"].first_error) == (1, 1)
    assert (g.nodes["b"].errors, g.nodes["b"].first_error) == (1, 2)


def test_delegations_from_invoke_agent_spans_and_nesting() -> None:
    run = _run([
        _invoke(0, "research", args={"message": "find A100"}, result="A100 is paid", span="i0"),
        _chat(1, "research", [_text("user", "find A100")], text="found", parent="i0"),
        _invoke(2, "writer", args={"message": "draft"}, result="draft!", span="i2"),
        _invoke(3, "editor", args={"message": "polish"}, result="polished", span="i3", parent="i2"),
        _chat(4, "editor", [_text("user", "polish")], text="ok", parent="i3"),
    ])  # fmt: skip
    g = ma.build_graph(run)
    edges = {(e.from_agent, e.to_agent): e for e in g.edges}
    assert set(edges) == {("support", "research"), ("support", "writer"), ("writer", "editor")}
    assert all(e.kind == "delegation" and e.status == "ok" for e in g.edges)
    assert edges[("support", "research")].message == "find A100"
    assert edges[("support", "research")].result == "A100 is paid"
    assert g.nodes["support"].kind == "run" and g.entry == "support"
    assert g.nodes["research"].steps == [1]  # the wrapper span is not an agent step


def test_agent_called_as_tool_is_a_delegation() -> None:
    run = _run([
        _chat(0, "manager", [USER], call=("c1", "ask_researcher", {"task": "look up A100"})),
        _tool(1, "manager", "ask_researcher", cid="c1", args={"task": "look up A100"}, result="paid"),
        _chat(2, "researcher", [_text("user", "look up A100")], text="paid"),
    ])  # fmt: skip
    (e,) = ma.build_graph(run).edges
    assert (e.kind, e.from_agent, e.to_agent, e.message, e.result) == (
        "delegation",
        "manager",
        "researcher",
        "look up A100",
        "paid",
    )


def test_declared_handoff_spans_are_edges() -> None:
    """OpenAI Agents SDK handoff spans (crashlab.handoff.from / .to) with no inferable chain."""
    decl = Step(run_id="r", idx=1, span_id="h1", operation="custom", name="triage -> refunds",
                request_hash="h", request={"from_agent": "triage", "to_agent": "refunds"},
                response={"result": {}}, attributes={"crashlab.handoff.from": "triage",
                "crashlab.handoff.to": "refunds", "gen_ai.agent.name": "triage"})  # fmt: skip
    run = _run([_chat(0, "triage", [USER], text="routing"), decl,
                _chat(2, "refunds", [_text("user", "x")], text="ok")])  # fmt: skip
    (e,) = ma.build_graph(run).edges
    assert (e.kind, e.from_agent, e.to_agent, e.status, e.step) == (
        "handoff",
        "triage",
        "refunds",
        "ok",
        2,
    )


def test_mermaid_and_dot() -> None:
    g = ma.build_graph(_oa_handoff())
    mm = g.mermaid()
    assert mm.startswith("flowchart LR") and 'a0["triage' in mm and "-->" in mm and "handoff" in mm
    dot = g.dot()
    assert dot.startswith("digraph agents {") and "a0 -> a1" in dot and dot.rstrip().endswith("}")


# --- detectors --------------------------------------------------------------------------


def test_kinds_registered_and_config_switches() -> None:
    assert set(MA_KINDS) <= set(KINDS)
    cfg = ChecksConfig.model_validate({"multiagent": False})
    assert _kinds(_chain([("a", "b"), ("b", "a"), ("a", "b"), ("b", "a")]), cfg) == []
    cfg = ChecksConfig.model_validate({"multiagent": {"ping_pong": {"min_repeats": 3}}})
    assert "multiagent.ping_pong" not in _kinds(
        _chain([("a", "b"), ("b", "a"), ("a", "b"), ("b", "a")]), cfg
    )


def test_ping_pong_loop_found_and_a_single_round_trip_is_fine() -> None:
    loop = _chain([("triage", "billing"), ("billing", "triage")] * 3)
    fs = [a for a in ma.analyze(loop) if a.finding.kind == "multiagent.ping_pong"]
    assert len(fs) == 1
    f = fs[0].finding
    assert (
        f.severity == "error"
        and "triage -> billing -> triage" in f.message
        and "3 times" in f.message
    )
    longer = _chain([("triage", "billing"), ("billing", "triage")] * 4)
    assert ma.multiagent_findings(longer)[0].severity == "critical"
    ok = _chain([("triage", "billing"), ("billing", "triage"), ("triage", "refunds")])
    assert "multiagent.ping_pong" not in _kinds(ok)


def test_ping_pong_three_agent_cycle() -> None:
    run = _chain([("a", "b"), ("b", "c"), ("c", "a")] * 2)
    f = next(x for x in ma.multiagent_findings(run) if x.kind == "multiagent.ping_pong")
    assert "a -> b -> c -> a" in f.message and f.severity == "error"


def test_dropped_handoff_nobody_picked_it_up() -> None:
    run = _run([
        _chat(0, "triage", [USER], call=("c1", "transfer_to_billing")),
        _chat(1, "refunds", [_text("user", "unrelated")], text="hi"),
    ])  # fmt: skip
    (f,) = [x for x in ma.multiagent_findings(run) if x.kind == "multiagent.dropped_handoff"]
    assert f.severity == "error" and "triage handed off to billing" in f.message and f.step == 0
    assert (
        f.evidence and f.evidence[0].step_idx == 0 and "transfer_to_billing" in f.evidence[0].quote
    )


def test_dropped_delegation_no_result_and_failure() -> None:
    run = _run([
        _invoke(0, "research", result="", span="i0"),
        _chat(1, "research", [_text("user", "x")], text="found", parent="i0"),
        _invoke(2, "writer", error="writer crashed", span="i2"),
        _chat(3, "writer", [_text("user", "y")], text="x", parent="i2"),
    ])  # fmt: skip
    msgs = {
        f.message: f.severity
        for f in ma.multiagent_findings(run)
        if f.kind == "multiagent.dropped_handoff"
    }
    assert any("got no result back" in m and s == "warn" for m, s in msgs.items())
    assert any("failed: writer crashed" in m and s == "error" for m, s in msgs.items())


def test_a_normal_handoff_is_not_dropped() -> None:
    assert "multiagent.dropped_handoff" not in _kinds(_oa_handoff())


def test_context_lost_across_a_delegation() -> None:
    run = _run([
        _chat(0, "manager", [USER], call=("c1", "ask_researcher", {"task": "process the refund"})),
        _tool(1, "manager", "ask_researcher", cid="c1", args={"task": "process the refund"}, result="done"),
        _chat(2, "researcher", [_text("user", "process the refund")], text="done"),
    ])  # fmt: skip
    (f,) = [x for x in ma.multiagent_findings(run) if x.kind == "multiagent.context_lost"]
    assert f.severity == "error" and "A100" in f.message and "priya@example.com" in f.message
    assert f.step == 2 and f.steps == [1, 2]
    assert all(
        e.quote in json.dumps(USER) or e.quote in "Refund order A100 for priya@example.com"
        for e in f.evidence
    )


def test_context_kept_means_no_finding_and_lost_in_a_handoff() -> None:
    assert "multiagent.context_lost" not in _kinds(_oa_handoff(full_history=True))
    lost = [x for x in ma.multiagent_findings(_oa_handoff(full_history=False))
            if x.kind == "multiagent.context_lost"]  # fmt: skip
    assert len(lost) == 1 and "triage -> refunds" in lost[0].message
    cfg = ChecksConfig.model_validate(
        {"multiagent": {"context_lost": {"ignore_kinds": ["id", "email"]}}}
    )
    assert "multiagent.context_lost" not in _kinds(_oa_handoff(full_history=False), cfg)


def test_the_fact_passed_in_the_message_is_not_lost() -> None:
    run = _run([
        _chat(0, "manager", [USER], call=("c1", "ask_researcher", {"task": "refund A100, email priya@example.com"})),
        _tool(1, "manager", "ask_researcher", cid="c1", args={"task": "refund A100, email priya@example.com"}),
        _chat(2, "researcher", [_text("user", "refund A100, email priya@example.com")], text="done"),
    ])  # fmt: skip
    assert "multiagent.context_lost" not in _kinds(run)


def _fanout(sizes: list[int], costs: list[float | None] | None = None) -> Run:
    steps: list[Step] = []
    idx = 0
    for n, agent in enumerate(f"w{i}" for i in range(len(sizes))):
        steps.append(_invoke(idx, agent, args={"message": f"job {n}"}, span=f"i{n}"))
        idx += 1
        for k in range(sizes[n]):
            c = costs[n] if costs else None
            steps.append(_chat(idx, agent, [_text("user", f"job {n} step {k}")], text="x", tokens=(10, 5),
                               cost=c, parent=f"i{n}"))  # fmt: skip
            idx += 1
    return _run(steps)


def test_runaway_sub_agent_by_steps_and_by_cost() -> None:
    (f,) = [
        x
        for x in ma.multiagent_findings(_fanout([2, 3, 12]))
        if x.kind == "multiagent.runaway_agent"
    ]
    assert f.key == "w2" and "12 steps" in f.message and f.severity == "warn"
    run = _fanout([3, 3, 3], [0.01, 0.01, 0.2])
    (c,) = [x for x in ma.multiagent_findings(run) if x.kind == "multiagent.runaway_agent"]
    assert c.key == "w2" and "$" in c.message
    assert "multiagent.runaway_agent" not in _kinds(_fanout([3, 4, 5]))
    assert "multiagent.runaway_agent" not in _kinds(_fanout([4]))  # no siblings to compare with


def test_the_entry_agent_is_never_a_runaway() -> None:
    assert not [
        f for f in ma.multiagent_findings(_oa_handoff()) if f.kind == "multiagent.runaway_agent"
    ]


def test_orphan_agent() -> None:
    run = _oa_handoff()
    run.steps.append(_chat(4, "stray", [_text("user", "hello")], text="hi"))
    (f,) = [x for x in ma.multiagent_findings(run) if x.kind == "multiagent.orphan_agent"]
    assert f.key == "stray" and f.severity == "info" and "nothing handed work" in f.message
    assert "multiagent.orphan_agent" not in _kinds(_oa_handoff())


def test_no_edges_means_no_orphan_claims() -> None:
    run = _run([_chat(0, "a", [USER], text="x"), _chat(1, "b", [USER], text="y")])
    assert ma.multiagent_findings(run) == []


def test_findings_are_deduplicated_by_the_engine_and_flow_to_run_findings() -> None:
    run = _chain([("triage", "billing"), ("billing", "triage")] * 3)
    found = evaluate(run, ChecksConfig())
    assert [f.kind for f in found].count("multiagent.ping_pong") == 1


def test_broken_step_shapes_never_crash() -> None:
    odd = Step(run_id="r", idx=0, span_id="s", operation="chat", name="m",
               request={"messages": ["str", {"role": None}, {"content": [1, {"text": 5}]}]},
               response={"messages": [None], "tool_calls": [None, {"id": 1}, {"name": "transfer_to_x"}]},
               request_hash="h", attributes={"gen_ai.agent.name": "a"})  # fmt: skip
    other = odd.model_copy(update={"idx": 1, "attributes": {"gen_ai.agent.name": "b"}})
    ma.analyze(_run([odd, other]))
    ma.blame(_run([odd, other]))


# --- blame ------------------------------------------------------------------------------


def test_blame_first_faulty_agent_and_propagation() -> None:
    h = [USER, _call("c1", "transfer_to_writer"), _answer("c1", "ok")]
    run = _run([
        _chat(0, "researcher", [USER], call=("t1", "search")),
        _tool(1, "researcher", "search", cid="t1", error="search backend down"),
        _chat(2, "researcher", [USER], call=("c1", "transfer_to_writer")),
        _chat(3, "writer", h, text="x", error=True),
    ], status="error")  # fmt: skip
    report = ma.blame(run)
    assert report.failed
    first, second = report.ranking
    assert (first.agent, first.role, first.first_fault) == ("researcher", "root cause", 1)
    assert first.downstream == ["writer"] and "search backend down" in first.reason
    assert (second.agent, second.role, second.caused_by) == ("writer", "propagated", "researcher")
    assert first.score > second.score and abs(sum(b.score for b in report.ranking) - 1) < 1e-6


def test_blame_child_failure_surfaces_in_the_parent_but_the_child_is_the_cause() -> None:
    run = _run([
        _chat(0, "manager", [USER], call=("c1", "ask_worker", {"task": "go"})),
        _tool(1, "manager", "ask_worker", cid="c1", args={"task": "go"}, error="worker failed"),
        _chat(2, "worker", [_text("user", "go")], call=("w1", "db")),
        _tool(3, "worker", "db", cid="w1", error="connection refused"),
    ], status="error")  # fmt: skip
    top = ma.blame(run).ranking[0]
    assert top.agent == "worker" and top.role == "root cause"
    manager = next(b for b in ma.blame(run).ranking if b.agent == "manager")
    assert manager.role == "propagated" and manager.caused_by == "worker"


def test_blame_sender_that_lost_context_is_blamed_over_the_receiver() -> None:
    run = _oa_handoff(full_history=False)
    run.steps.append(_tool(4, "refunds", "issue_refund", error="order id missing"))
    run.status = "error"
    ranking = ma.blame(run).ranking
    assert ranking[0].agent == "triage" and "context_lost" in ranking[0].reason
    refunds = next(b for b in ranking if b.agent == "refunds")
    assert refunds.role == "propagated" and refunds.caused_by == "triage"


def test_blame_uses_error_level_findings_and_ignores_warnings() -> None:
    run = _run([
        _chat(0, "a", [USER], text="x"),
        _chat(1, "b", [USER], text="y"),
    ], status="error", findings=[Finding(kind="budget", severity="error", step=1, steps=[1], message="over budget"),
                                 Finding(kind="empty_reply", severity="warn", step=0, steps=[0], message="meh")])  # fmt: skip
    ranking = ma.blame(run).ranking
    assert [b.agent for b in ranking] == ["b"] and "[budget]" in ranking[0].reason


def test_blame_notes_for_clean_and_unexplained_runs() -> None:
    clean = ma.blame(_oa_handoff())
    assert not clean.failed and clean.ranking == [] and "no faulty steps" in (clean.note or "")
    unexplained = ma.blame(_run([_chat(0, "a", [USER], text="x")], status="error"))
    assert (
        unexplained.failed and unexplained.ranking == [] and "no step" in (unexplained.note or "")
    )
    assert ma.blame(_run([_chat(0, None, [USER], text="x")])).note.startswith("no agent labels")  # type: ignore[union-attr]


def test_blame_two_independent_root_causes_split_the_blame() -> None:
    run = _run([
        _chat(0, "a", [USER], text="x", error=True),
        _chat(1, "b", [USER], text="y", error=True),
    ], status="error")  # fmt: skip
    ranking = ma.blame(run).ranking
    assert [b.agent for b in ranking] == ["a", "b"] and all(b.role == "root cause" for b in ranking)
    assert ranking[0].score == pytest.approx(0.5)


# --- crashlab.agent(name) ---------------------------------------------------------------


@crashlab.tool()
def lookup(order_id: str) -> dict:
    return {"total": 15.0}


@crashlab.tool()
def explode() -> dict:
    raise RuntimeError("kaboom")


def test_agent_context_manager_records_delegations_and_labels() -> None:
    @crashlab.agent(name="support")
    def support() -> str:
        with crashlab.agent("researcher", message="look up A1") as span:
            out = lookup("A1")
            span.result = out
        with crashlab.agent("writer"):
            lookup("A2")
        return "ok"

    support()
    run = Store().load_run("last")
    assert [s.operation for s in run.steps] == [
        "invoke_agent",
        "execute_tool",
        "invoke_agent",
        "execute_tool",
    ]
    assert run.steps[1].agent == "researcher" and run.steps[3].agent == "writer"
    g = ma.build_graph(run)
    edges = {(e.from_agent, e.to_agent): e for e in g.edges}
    assert set(edges) == {("support", "researcher"), ("support", "writer")}
    assert edges["support", "researcher"].message == "look up A1" and "15" in (
        edges["support", "researcher"].result or ""
    )


def test_agent_context_manager_nests_and_records_errors() -> None:
    @crashlab.agent(name="support")
    def support() -> None:
        with crashlab.agent("outer"):
            with crashlab.agent("inner"):
                explode()

    with pytest.raises(RuntimeError):
        support()
    run = Store().load_run("last")
    g = ma.build_graph(run)
    assert {(e.from_agent, e.to_agent) for e in g.edges} == {
        ("support", "outer"),
        ("outer", "inner"),
    }
    assert [e.status for e in g.edges] == ["error", "error"]
    assert ma.blame(run).ranking[0].agent == "inner"


def test_agent_context_manager_without_a_run_only_labels() -> None:
    with crashlab.agent("solo") as span:
        assert crashlab.context.current_agent() == "solo"
        span.result = 1
    assert crashlab.context.current_agent() is None
    with pytest.raises(ValueError):
        crashlab.agent("  ")


def test_agent_name_works_as_a_decorator_and_the_old_forms_still_work() -> None:
    @crashlab.agent("helper")
    def helper() -> str:
        return "x"

    @crashlab.agent
    def bare() -> str:
        return "y"

    @crashlab.agent(name="named")
    def named() -> str:
        return helper() + "!"

    assert helper() == "x" and bare() == "y"
    assert named() == "x!"
    run = Store().load_run("last")
    assert run.name == "named" and [s.name for s in run.steps] == ["helper"]


# --- CLI --------------------------------------------------------------------------------


def _save(run: Run) -> str:
    run = run.model_copy(update={"run_id": "01MULTIAGENT00000000000000"})
    run.steps = [s.model_copy(update={"run_id": run.run_id}) for s in run.steps]
    store = Store()
    store.begin_run(run)
    for s in run.steps:
        store.add_step(s)
    store.end_run(run)
    return run.run_id


def test_help_is_ansi_clean_and_listed() -> None:
    res = runner.invoke(app, ["agents", "--help"])
    out = _plain(res.output)
    assert res.exit_code == 0 and all(
        o in out for o in ("--json", "--mermaid", "--dot", "--strict")
    )
    assert "who handed work to whom" in " ".join(out.split())
    res = runner.invoke(app, ["blame", "--help"])
    assert res.exit_code == 0 and "introduced the error" in " ".join(_plain(res.output).split())
    top = _plain(runner.invoke(app, ["--help"]).output)
    assert "agents" in top and "blame" in top


def test_cli_agents_tree_table_and_findings() -> None:
    _save(_oa_handoff(full_history=False))
    res = runner.invoke(app, ["agents", "last"], env={"COLUMNS": "200"})
    out = _plain(res.output)
    assert res.exit_code == 0
    assert "agent graph" in out and "triage" in out and "refunds" in out and "handoff" in out
    assert "multiagent.context_lost" in out and "first error" in out
    res = runner.invoke(app, ["agents", "last", "--strict"], env={"COLUMNS": "200"})
    assert res.exit_code == 1


def test_cli_agents_table_has_no_leaked_rich_markup() -> None:
    _save(_oa_handoff(full_history=False))
    res = runner.invoke(app, ["agents", "last"], env={"COLUMNS": "200"})
    out = _plain(res.output)
    assert "[red]" not in out and "[/]" not in out, out


def test_cli_agents_clean_run_and_json() -> None:
    _save(_oa_handoff())
    res = runner.invoke(app, ["agents", "last", "--strict"], env={"COLUMNS": "200"})
    assert res.exit_code == 0 and "no multi-agent problems" in _plain(res.output)
    res = runner.invoke(app, ["agents", "last", "--json"])
    data = json.loads(res.output)
    assert res.exit_code == 0 and data["ok"] and data["findings"] == []
    assert [n["name"] for n in data["graph"]["nodes"]] == ["triage", "refunds"]
    assert data["graph"]["edges"][0]["kind"] == "handoff"


def test_cli_agents_mermaid_dot_and_missing_run() -> None:
    _save(_oa_handoff())
    res = runner.invoke(app, ["agents", "last", "--mermaid"])
    assert res.exit_code == 0 and res.output.startswith("flowchart LR")
    res = runner.invoke(app, ["agents", "last", "--dot"])
    assert res.exit_code == 0 and res.output.startswith("digraph agents")
    res = runner.invoke(app, ["agents", "nope-not-a-run"])
    assert res.exit_code == 2
    res = runner.invoke(app, ["agents", "nope-not-a-run", "--json"])
    assert res.exit_code == 2 and json.loads(res.output)["ok"] is False
    res = runner.invoke(app, ["blame", "nope-not-a-run"])
    assert res.exit_code == 2


def test_cli_agents_unlabelled_run() -> None:
    _save(_run([_chat(0, None, [USER], text="hi")]))
    res = runner.invoke(app, ["agents", "last"], env={"COLUMNS": "200"})
    assert res.exit_code == 0 and "no agent labels" in " ".join(_plain(res.output).split())


def test_cli_blame_table_json_and_clean() -> None:
    run = _oa_handoff(full_history=False)
    run.steps.append(_tool(4, "refunds", "issue_refund", error="order id missing"))
    run.status = "error"
    _save(run)
    res = runner.invoke(app, ["blame", "last"], env={"COLUMNS": "200"})
    out = _plain(res.output)
    assert (
        res.exit_code == 0
        and "blame:" in out
        and "root cause" in out
        and "most likely: triage" in out
    )
    res = runner.invoke(app, ["blame", "last", "--json"])
    data = json.loads(res.output)
    assert data["ok"] and data["failed"] and data["ranking"][0]["agent"] == "triage"
    assert data["ranking"][1]["caused_by"] == "triage"


def test_cli_blame_unexplained_failure_exits_1_and_clean_run_exits_0() -> None:
    _save(_run([_chat(0, "a", [USER], text="x")], status="error"))
    res = runner.invoke(app, ["blame", "last", "--json"])
    assert res.exit_code == 1 and json.loads(res.output)["ok"] is False
    Store().delete_run("01MULTIAGENT00000000000000")
    _save(_oa_handoff())
    res = runner.invoke(app, ["blame", "last"], env={"COLUMNS": "200"})
    assert res.exit_code == 0 and "no faulty steps" in " ".join(_plain(res.output).split())


# --- recovered transient errors (retried 429 / 5xx / timeouts) --------------------------


def _fanout_with_retries(retried: int) -> Run:
    """w0 / w1 do 2 steps of work; w2 does 2 too, but each is preceded by ``retried`` 429s."""
    steps: list[Step] = []
    idx = 0
    for n, agent in enumerate(("w0", "w1", "w2")):
        steps.append(_invoke(idx, agent, args={"message": f"job {n}"}, span=f"i{n}"))
        idx += 1
        for k in range(2):
            if agent == "w2":
                for _ in range(retried):
                    steps.append(_chat(idx, agent, [_text("user", f"job {n} step {k}")], error=True,
                                       status=429, parent=f"i{n}"))  # fmt: skip
                    idx += 1
            steps.append(_chat(idx, agent, [_text("user", f"job {n} step {k}")], text="x",
                               tokens=(10, 5), parent=f"i{n}"))  # fmt: skip
            idx += 1
    return _run(steps)


def test_runaway_ignores_recovered_429_retries() -> None:
    noisy = _fanout_with_retries(5)  # 12 recorded chat steps for w2, only 2 of them real
    assert not [f for f in ma.multiagent_findings(noisy) if f.kind == "multiagent.runaway_agent"]
    assert ma.recovered_errors(noisy)  # the retried attempts were recognised


def test_runaway_still_counts_unrecovered_errors() -> None:
    steps = [_invoke(0, "w0", span="i0"), _chat(1, "w0", [USER], text="x", parent="i0"),
             _invoke(2, "w1", span="i1"), _chat(3, "w1", [USER], text="x", parent="i1"),
             _invoke(4, "w2", span="i2")]  # fmt: skip
    steps += [_chat(5 + k, "w2", [USER], error=True, status=429, parent="i2") for k in range(12)]
    assert ma.recovered_errors(_run(steps)) == set()  # never succeeded: not "recovered"
    (f,) = [x for x in ma.multiagent_findings(_run(steps)) if x.kind == "multiagent.runaway_agent"]
    assert f.key == "w2"


def test_blame_ignores_recovered_429_on_a_passing_run() -> None:
    run = _run([
        _chat(0, "support", [USER], error=True, status=429),
        _chat(1, "support", [USER], text="hi"),
        _chat(2, "sim", [USER], error=True, status=429),
        _chat(3, "sim", [USER], text="ok"),
    ])  # fmt: skip
    report = ma.blame(run)
    assert report.ranking == [] and report.note == "no faulty steps found"


def test_blame_a_real_error_still_counts_next_to_recovered_ones() -> None:
    run = _run([
        _chat(0, "support", [USER], error=True, status=429),
        _chat(1, "support", [USER], text="hi"),
        _chat(2, "sim", [USER], error=True),  # a plain failure that never recovers
    ], status="error")  # fmt: skip
    assert [b.agent for b in ma.blame(run).ranking] == ["sim"]


def test_blame_counts_a_failed_check_and_blames_the_entry_agent() -> None:
    from crashlab.models import CheckResult

    run = _run([
        _chat(0, "support", [USER], error=True, status=429),
        _chat(1, "support", [USER], text="refunded"),
        _chat(2, "sim", [USER], error=True, status=429),
        _chat(3, "sim", [USER], text="thanks"),  # the simulator acts last
    ], checks=[CheckResult(name="grader", status="fail", message="refund was not allowed")])  # fmt: skip
    report = ma.blame(run)
    assert report.failed
    (top,) = report.ranking
    assert top.agent == "support" and top.first_fault == 1
    assert "grader" in top.reason and "refund was not allowed" in top.reason
