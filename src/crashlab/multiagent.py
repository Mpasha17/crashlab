"""Multi-agent debugging: the agent graph of a run, five ``multiagent.*`` detectors and blame.

A run that several agents took part in (OpenAI Agents SDK handoffs, agents used as tools,
CrewAI / LangGraph / smolagents / PydanticAI roles, your own ``with crashlab.agent("x")``)
records every step with ``gen_ai.agent.name``. :func:`build_graph` turns that into

* **nodes**: one per agent, with its steps, LLM / tool calls, tokens, cost and errors;
* **edges**: handoffs (the conversation moves on to another agent) and delegations (an
  agent runs another as a sub-task), with the message passed and what came back.

Detectors (run by ``crashlab check`` and while recording, configure under
``[tool.crashlab.checks.multiagent]``):

``multiagent.ping_pong``       agents hand the work back and forth in a cycle
``multiagent.dropped_handoff`` handed over or delegated, but nothing came of it
``multiagent.context_lost``    key facts of the sender are missing from the receiver's input
``multiagent.runaway_agent``   a sub-agent's steps or cost far above its siblings
``multiagent.orphan_agent``    an agent no handoff or delegation connects to the rest

:func:`blame` ranks which agent introduced the error of a failed run. Everything is
heuristic and works from the recording, so it also works on older runs; findings carry
verbatim evidence.
"""

from __future__ import annotations

import contextlib
import json
import re
from collections import defaultdict
from dataclasses import dataclass, field
from statistics import median
from typing import Any

from .checks.detectors import Detector, History, as_text, excerpt
from .models import Evidence, Finding, Run, Step

HANDOFF_FROM = "crashlab.handoff.from"
HANDOFF_TO = "crashlab.handoff.to"
_MSG_CAP = 300

# --- the graph -------------------------------------------------------------------------


@dataclass
class AgentNode:
    name: str
    kind: str = "agent"  # "agent", or "run" for the virtual entry of top-level delegations
    steps: list[int] = field(default_factory=list)
    llm_calls: int = 0
    tool_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    cost_usd: float | None = None
    errors: int = 0
    first_error: int | None = None
    duration_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "steps": list(self.steps),
            "llm_calls": self.llm_calls,
            "tool_calls": self.tool_calls,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
            "cost_usd": self.cost_usd,
            "errors": self.errors,
            "first_error": self.first_error,
            "duration_ms": round(self.duration_ms, 1),
        }


@dataclass
class AgentEdge:
    kind: str  # "handoff" | "delegation"
    from_agent: str
    to_agent: str
    step: int | None  # first step of the receiver (handoff) / the delegation step
    via_step: int | None  # step of the sender that made the call (None: unknown)
    tool: str | None = None
    message: str = ""  # what was passed on
    result: str | None = None  # what came back (delegations)
    status: str = "ok"  # "ok" | "error" | "no_result" | "dropped"
    error: str | None = None
    call_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {k: getattr(self, k) for k in (
            "kind", "from_agent", "to_agent", "step", "via_step", "tool", "message", "result",
            "status", "error", "call_id")}  # fmt: skip


@dataclass
class AgentGraph:
    run_id: str
    name: str
    nodes: dict[str, AgentNode] = field(default_factory=dict)
    edges: list[AgentEdge] = field(default_factory=list)
    entry: str | None = None

    def children(self, name: str) -> list[AgentEdge]:
        return [e for e in self.edges if e.from_agent == name]

    def incoming(self, name: str) -> list[AgentEdge]:
        return [e for e in self.edges if e.to_agent == name]

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "name": self.name,
            "entry": self.entry,
            "nodes": [n.to_dict() for n in self.nodes.values()],
            "edges": [e.to_dict() for e in self.edges],
        }

    def mermaid(self) -> str:
        ids = {n: f"a{i}" for i, n in enumerate(self.nodes)}
        out = ["flowchart LR"]
        for name, node in self.nodes.items():
            label = _mm(name) + (f"<br/>{node.llm_calls} llm, {node.tool_calls} tool"
                                 if node.kind == "agent" else "")  # fmt: skip
            out.append(f'    {ids[name]}["{label}"]')
        for e in self.edges:
            if e.from_agent not in ids or e.to_agent not in ids:
                continue
            text = e.kind + (f": {_short(e.message, 40)}" if e.message else "")
            arrow = "-.->" if e.status != "ok" else "-->"
            out.append(f'    {ids[e.from_agent]} {arrow}|"{_mm(text)}"| {ids[e.to_agent]}')
        return "\n".join(out) + "\n"

    def dot(self) -> str:
        ids = {n: f"a{i}" for i, n in enumerate(self.nodes)}
        out = ["digraph agents {", "  rankdir=LR;", "  node [shape=box];"]
        for name, node in self.nodes.items():
            label = _dq(name) + (f"\\n{node.llm_calls} llm, {node.tool_calls} tool"
                                 if node.kind == "agent" else "")  # fmt: skip
            out.append(f'  {ids[name]} [label="{label}"];')
        for e in self.edges:
            if e.from_agent not in ids or e.to_agent not in ids:
                continue
            text = e.kind + (f": {_short(e.message, 40)}" if e.message else "")
            style = ", style=dashed" if e.status != "ok" else ""
            out.append(f'  {ids[e.from_agent]} -> {ids[e.to_agent]} [label="{_dq(text)}"{style}];')
        out.append("}")
        return "\n".join(out) + "\n"


def _mm(text: str) -> str:
    return re.sub(r'["\n\r]', " ", text).replace("<", "&lt;").replace(">", "&gt;")


def _dq(text: str) -> str:
    return text.replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ")


def _short(text: str, width: int) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= width else text[: width - 1] + "…"


def _norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def _text_of(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, default=str)


def _args_text(args: Any) -> str:
    """What a call passed on: a lone string argument as-is, else compact JSON."""
    if isinstance(args, dict):
        if not args:
            return ""
        if len(args) == 1 and isinstance(next(iter(args.values())), str):
            return next(iter(args.values()))
    return _text_of(args)


def _msg_text(msg: Any) -> str:
    if not isinstance(msg, dict):
        return _text_of(msg)
    out: list[str] = []
    content = msg.get("content")
    if isinstance(content, str):
        out.append(content)
    elif isinstance(content, list):
        for p in content:
            out.append(
                p if isinstance(p, str) else _text_of(p.get("text")) if isinstance(p, dict) else ""
            )
    for p in msg.get("parts") or []:
        if not isinstance(p, dict):
            continue
        if p.get("type") == "text":
            out.append(_text_of(p.get("content", p.get("text"))))
        elif p.get("type") == "tool_call_response":
            out.append(_text_of(p.get("response", p.get("result"))))
        elif p.get("type") == "tool_call":
            out.append(_text_of(p.get("arguments")))
    return "\n".join(t for t in out if t)


def _msg_role(msg: Any) -> str:
    if not isinstance(msg, dict):
        return "other"
    role = str(msg.get("role") or "").lower()
    if msg.get("tool_call_id") or any(
        isinstance(p, dict) and p.get("type") == "tool_call_response"
        for p in msg.get("parts") or []
    ):
        return "tool"
    return role or "other"


def _is_empty(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return not value.strip()
    if isinstance(value, (list, dict, tuple)):
        return not value
    return False


def _calls_of(step: Step) -> list[tuple[str, str, Any]]:
    out: list[tuple[str, str, Any]] = []
    for c in (step.response or {}).get("tool_calls") or []:
        if not isinstance(c, dict):
            continue
        name = c.get("name") or (c.get("function") or {}).get("name")
        args = c.get("arguments", (c.get("function") or {}).get("arguments"))
        if name:
            out.append((str(c.get("id") or ""), str(name), args))
    return out


_HANDOFF_TOOL = re.compile(
    r"^(?:transfer_to_|transfer_|handoff_to_|hand_off_to_|handoff_|delegate_to_|delegate_)(?P<to>\w+)$"
    r"|^(?P<bare>handoff|hand_off|transfer|delegate|delegate_work)$",
    re.I,
)
_TOOL_AGENT_PREFIX = re.compile(r"^(?:ask_|call_|consult_|run_|use_|invoke_)", re.I)


def _resolve_agent(label: str, known: dict[str, str]) -> str | None:
    """A tool-name suffix (``refunds``, ``RefundsAgent``) to a known agent name."""
    n = _norm(label)
    if not n:
        return None
    if n in known:
        return known[n]
    for key, name in known.items():
        if (key.startswith(n) or n.startswith(key)) and min(len(key), len(n)) >= 3:
            return name
    return None


def _step_cost(step: Step) -> float | None:
    from .pricing import step_cost

    raw = (step.attributes or {}).get("crashlab.usage.cost_usd")
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return float(raw)
    try:
        return step_cost(step)
    except Exception:
        return None


def _tokens(step: Step) -> tuple[int, int, int] | None:
    a = step.attributes or {}

    def num(k: str) -> int | None:
        v = a.get(k)
        return int(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None

    inp, out, total = (num("gen_ai.usage.input_tokens"), num("gen_ai.usage.output_tokens"),
                       num("crashlab.usage.total_tokens"))  # fmt: skip
    if inp is None and out is None and total is None:
        return None
    inp, out = inp or 0, out or 0
    return inp, out, total if total is not None else inp + out


_TRANSIENT_STATUS = frozenset({408, 409, 425, 429, 500, 502, 503, 504, 529})
_TRANSIENT_NAME = ("timeout", "ratelimit", "rate_limit", "connectionerror", "apiconnection",
                   "overloaded", "serviceunavailable", "internalserver")  # fmt: skip


def _is_transient_error(step: Step) -> bool:
    e = step.error
    if e is None:
        return False
    code = e.status_code
    if isinstance(code, int) and not isinstance(code, bool):
        return code in _TRANSIENT_STATUS
    name = (e.type or "").lower()
    if any(k in name for k in _TRANSIENT_NAME):
        return True
    return bool(re.search(r"\b(?:429|rate.?limit|timed? ?out)\b", e.message or "", re.I))


def recovered_errors(run: Run) -> set[int]:
    """Step indexes of failed LLM calls (429 / 5xx / timeout) that a later call of the same
    agent then succeeded after: a retried attempt, not a fault of the agent nor real work."""
    chats = [s for s in sorted(run.steps, key=lambda s: s.idx) if s.operation == "chat"]
    out: set[int] = set()
    for i, s in enumerate(chats):
        if _is_transient_error(s) and any(
            c.error is None and c.agent == s.agent for c in chats[i + 1 :]
        ):
            out.add(s.idx)
    return out


def build_graph(run: Run) -> AgentGraph:
    """The agent graph of ``run``: nodes per ``gen_ai.agent.name``, edges from handoffs
    (inferred from the recording, plus declared ``crashlab.handoff.*`` steps and
    ``transfer_to_*`` tool calls), ``invoke_agent`` delegations (``crashlab.agent``) and
    agents called as tools. Empty when no step carries an agent label."""
    steps = sorted(run.steps, key=lambda s: s.idx)
    graph = AgentGraph(run_id=run.run_id, name=run.name)
    names = list(dict.fromkeys(s.agent for s in steps if s.agent))
    if not names:
        return graph
    by_span = {s.span_id: s for s in steps}
    known = {_norm(n): n for n in names}

    for s in steps:
        if s.agent is None:
            continue
        node = graph.nodes.setdefault(s.agent, AgentNode(s.agent))
        node.duration_ms += s.duration_ms or 0.0
        if s.error is not None:
            node.errors += 1
        if s.operation == "invoke_agent":
            # a wrapper span: the sub-agent's own steps are the real work; its error is
            # kept as a fallback fault when the sub-agent raised outside any recorded call
            if s.error is not None and node.first_error is None:
                node.first_error = -s.idx - 1  # sentinel: wrapper-only error
            continue
        node.steps.append(s.idx)
        if s.operation == "chat":
            node.llm_calls += 1
            tk = _tokens(s)
            if tk is not None:
                node.input_tokens += tk[0]
                node.output_tokens += tk[1]
                node.total_tokens += tk[2]
                c = _step_cost(s)
                if c is not None:
                    node.cost_usd = (node.cost_usd or 0.0) + c
        elif s.operation == "execute_tool":
            node.tool_calls += 1
        if s.error is not None and (node.first_error is None or node.first_error < 0):
            node.first_error = s.idx
    for node in graph.nodes.values():  # wrapper-only errors: report the wrapper step
        if node.first_error is not None and node.first_error < 0:
            node.first_error = -node.first_error - 1

    def first_step_after(agent: str, idx: int) -> Step | None:
        return next((s for s in steps if s.idx > idx and s.agent == agent
                     and s.operation != "invoke_agent"), None)  # fmt: skip

    def sender_chat(agent: str, idx: int) -> Step | None:
        return next((s for s in reversed(steps) if s.idx <= idx and s.agent == agent
                     and s.operation == "chat"), None)  # fmt: skip

    def pass_text(args: Any, child_first: Step | None) -> str:
        t = _args_text(args)
        if t.strip():
            return _short(t, _MSG_CAP)
        if child_first is not None:
            msgs = (child_first.request or {}).get("messages") or []
            for want in ("user", "tool", "other"):
                for m in reversed(msgs):
                    if _msg_role(m) == want and _msg_text(m).strip():
                        return _short(_msg_text(m), _MSG_CAP)
        return ""

    # 1. handoffs inferred from the conversation
    inferred = run.handoffs() if len(names) > 1 else []
    matched_calls: set[str] = set()
    for h in inferred:
        first = next((s for s in steps if s.idx == h.step), None)
        via = next((s for s in steps if s.idx == h.via_step), None)
        args = next((a for cid, _n, a in _calls_of(via) if cid == h.call_id), None) if via else None
        graph.edges.append(
            AgentEdge("handoff", h.from_agent, h.to_agent, h.step, h.via_step, h.tool,
                      pass_text(args, first), call_id=h.call_id)
        )  # fmt: skip
        matched_calls.add(h.call_id)

    def has_edge(frm: str, to: str, via: int | None, step: int | None) -> bool:
        for e in graph.edges:
            if e.kind != "handoff" or (e.from_agent, e.to_agent) != (frm, to):
                continue
            if via is not None and e.via_step == via:
                return True
            if (
                step is not None
                and e.step is not None
                and e.step >= step
                and not any(
                    s.agent == frm and s.operation == "chat" and step <= s.idx < e.step
                    for s in steps
                )
            ):
                return True
        return False

    # 2. declared handoffs (OpenAI Agents SDK handoff spans) not already inferred
    for s in steps:
        if s.operation != "custom":
            continue
        to_raw, from_raw = s.attributes.get(HANDOFF_TO), s.attributes.get(HANDOFF_FROM)
        if not isinstance(to_raw, str) or to_raw in ("", "?"):
            continue
        frm = from_raw if isinstance(from_raw, str) and from_raw not in ("", "?") else s.agent
        to = _resolve_agent(to_raw, known) or to_raw
        if frm is None:
            continue
        sc = sender_chat(frm, s.idx)
        via = sc.idx if sc is not None else None
        nxt = first_step_after(to, s.idx)
        if has_edge(frm, to, None, s.idx) or (via is not None and has_edge(frm, to, via, None)):
            continue
        if nxt is None:
            graph.nodes.setdefault(to, AgentNode(to))
        graph.edges.append(AgentEdge(
            "handoff", frm, to, nxt.idx if nxt else None, via, s.name,
            pass_text(s.request, nxt), status="ok" if nxt else "dropped",
            error=None if nxt else f"{to} never ran after the handoff"))  # fmt: skip

    # 3. transfer_to_* style tool calls nobody picked up (or picked up in a fresh context)
    for s in steps:
        if s.operation != "chat" or s.agent is None:
            continue
        for cid, name, args in _calls_of(s):
            m = _HANDOFF_TOOL.match(name)
            if not m or (cid and cid in matched_calls):
                continue
            target_raw = m.group("to") or ""
            if not target_raw and isinstance(args, dict):
                target_raw = next((str(v) for v in args.values() if isinstance(v, str)), "")
            to = _resolve_agent(target_raw, known) if target_raw else None
            if to == s.agent:
                continue
            nxt = first_step_after(to, s.idx) if to else None
            if to and has_edge(s.agent, to, s.idx, None):
                continue
            if to and nxt is not None and has_edge(s.agent, to, None, s.idx):
                continue
            label = to or target_raw or "?"
            if nxt is None:
                graph.nodes.setdefault(label, AgentNode(label))
            graph.edges.append(AgentEdge(
                "handoff", s.agent, label, nxt.idx if nxt else None, s.idx, name,
                pass_text(args, nxt), status="ok" if nxt else "dropped",
                error=None if nxt else f"{label} never ran after the handoff",
                call_id=cid or None,
            ))  # fmt: skip

    # 4. delegations: invoke_agent spans (crashlab.agent) and agents called as tools
    def enclosing(step: Step) -> str | None:
        seen: set[str] = set()
        cur = by_span.get(step.parent_span_id or "")
        while cur is not None and cur.span_id not in seen:
            seen.add(cur.span_id)
            if cur.agent:
                return cur.agent
            cur = by_span.get(cur.parent_span_id or "")
        return None

    def under(step: Step, ancestor: Step) -> bool:
        seen: set[str] = set()
        cur = by_span.get(step.parent_span_id or "")
        while cur is not None and cur.span_id not in seen:
            if cur.span_id == ancestor.span_id:
                return True
            seen.add(cur.span_id)
            cur = by_span.get(cur.parent_span_id or "")
        return False

    invokes = [s for s in steps if s.operation == "invoke_agent"]
    root_name = f"{run.name}"
    for s in invokes:
        child = s.agent or s.name
        parent = enclosing(s)
        if parent is None:
            parent = root_name
            graph.nodes.setdefault(root_name, AgentNode(root_name, kind="run"))
        if parent == child:
            continue
        graph.nodes.setdefault(child, AgentNode(child))
        result = (s.response or {}).get("result")
        status = "error" if s.error is not None else ("no_result" if _is_empty(result) else "ok")
        inner = next((x for x in steps if x.agent == child and x.operation != "invoke_agent"
                      and under(x, s)), None)  # fmt: skip
        graph.edges.append(AgentEdge(
            "delegation", parent, child, s.idx, None, s.name,
            pass_text((s.request or {}).get("args"), inner),
            None if _is_empty(result) else _short(_text_of(result), _MSG_CAP), status,
            s.error.message if s.error is not None else None))  # fmt: skip
    for s in steps:
        if s.operation != "execute_tool" or s.agent is None:
            continue
        key = _TOOL_AGENT_PREFIX.sub("", s.name)
        child = _resolve_agent(key, known) if len(_norm(key)) >= 3 else None
        if child is None or child == s.agent or _HANDOFF_TOOL.match(s.name):
            continue
        if any(under(x, s) for x in invokes):
            continue
        result = (s.response or {}).get("result")
        status = "error" if s.error is not None else ("no_result" if _is_empty(result) else "ok")
        inner = next((x for x in steps if x.agent == child and x.idx > s.idx
                      and x.operation != "invoke_agent"), None)  # fmt: skip
        graph.edges.append(AgentEdge(
            "delegation", s.agent, child, s.idx, s.idx, s.name,
            pass_text(s.request.get("args"), inner),
            None if _is_empty(result) else _short(_text_of(result), _MSG_CAP), status,
            s.error.message if s.error is not None else None))  # fmt: skip

    graph.edges.sort(key=lambda e: e.step if e.step is not None else (e.via_step or 0))
    incoming = {e.to_agent for e in graph.edges}
    roots = [n for n, nd in graph.nodes.items() if n not in incoming]
    entry = next((n for n in roots if graph.nodes[n].kind == "run"), None)
    if entry is None:
        entry = min(roots or list(graph.nodes), key=lambda n: min(
            graph.nodes[n].steps or [10**9]))  # fmt: skip
    graph.entry = entry
    return graph


# --- facts passed across an edge --------------------------------------------------------


def _fact_text(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", value.lower())


def _request_text(step: Step) -> str:
    req = step.request or {}
    parts = [_text_of(req.get("system"))]
    for m in req.get("messages") or []:
        parts.append(_msg_text(m))
    if not req.get("messages") and req.get("args") is not None:
        parts.append(_text_of(req.get("args")))
    return "\n".join(p for p in parts if p)


@dataclass
class LostFact:
    kind: str
    label: str
    value: str
    step: int  # sender step the fact was quoted from
    quote: str


def lost_facts(run: Run, graph: AgentGraph, edge: AgentEdge, *, limit: int = 12) -> list[LostFact]:
    """Facts (ids, emails, dates, amounts ...) the sender had that the receiver's first
    request lacks. Nothing for an edge whose receiver never ran or sender is the run."""
    from .memory import extract_facts

    node = graph.nodes.get(edge.from_agent)
    if node is None or node.kind != "agent" or edge.step is None:
        return []
    steps = sorted(run.steps, key=lambda s: s.idx)
    recv = next((s for s in steps if s.agent == edge.to_agent and s.operation != "invoke_agent"
                 and s.idx >= edge.step), None)  # fmt: skip
    if recv is None:
        return []
    child_text = _request_text(recv) + "\n" + edge.message
    child_low, child_norm = child_text.lower(), _fact_text(child_text)
    bound = edge.via_step if edge.via_step is not None else edge.step
    sender = [s for s in steps if s.agent == edge.from_agent and s.idx <= bound
              and s.operation == "chat"]  # fmt: skip
    seen_msgs: set[str] = set()
    facts: dict[tuple[str, str], LostFact] = {}
    for s in sender:
        for m in (s.request or {}).get("messages") or []:
            role = _msg_role(m)
            if role not in ("user", "tool"):
                continue
            text = _msg_text(m)
            if not text or text in seen_msgs:
                continue
            seen_msgs.add(text)
            for f in extract_facts(text, speaker="user"):
                key = (f.kind, f.label + ":" + f.norm)
                if key in facts:
                    continue
                facts[key] = LostFact(f.kind, f.label, f.value, s.idx,
                                      excerpt(text, max(f.start - 30, 0), 120))  # fmt: skip
    lost: list[LostFact] = []
    for f in facts.values():
        norm = _fact_text(f.value)
        if f.value.lower() in child_low or (norm and norm in child_norm):
            continue
        if f.kind == "count" and len(norm) < 2:
            continue
        lost.append(f)
    return lost[:limit]


# --- detectors --------------------------------------------------------------------------


@dataclass
class AgentFinding:
    """A multi-agent finding plus the agent it is attributed to (for blame)."""

    finding: Finding
    agent: str | None
    blame_step: int | None = None


def _ping_pong(graph: AgentGraph, cfg: Any) -> list[AgentFinding]:
    hand = [e for e in graph.edges if e.kind == "handoff" and e.status == "ok"]
    seq = [(e.from_agent, e.to_agent) for e in hand]
    out: list[AgentFinding] = []
    i = 0
    max_cycle = max(2, int(getattr(cfg, "max_cycle", 3)))
    need = max(2, int(getattr(cfg, "min_repeats", 2)))
    while i < len(seq):
        best: tuple[int, int] | None = None
        for p in range(2, max_cycle + 1):
            if i + p > len(seq) or seq[i + p - 1][1] != seq[i][0]:
                continue
            pat, reps = seq[i : i + p], 1
            while seq[i + reps * p : i + (reps + 1) * p] == pat:
                reps += 1
            if reps >= need and (best is None or reps * p > best[0] * best[1]):
                best = (reps, p)
        if best is None:
            i += 1
            continue
        reps, p = best
        region = hand[i : i + reps * p]
        agents = list(dict.fromkeys(a for e in region for a in (e.from_agent, e.to_agent)))
        sev = "critical" if reps >= need * 2 else "error"
        msg = (f"agents handed the work around in a loop: {' -> '.join(agents + [agents[0]])} "
               f"repeated {reps} times ({len(region)} handoffs)")  # fmt: skip
        steps = sorted({x for e in region for x in (e.via_step, e.step) if x is not None})
        second = region[p]  # the first handoff that repeats an earlier one
        out.append(AgentFinding(
            Finding(kind="multiagent.ping_pong", severity=sev, step=steps[0] if steps else None,
                    steps=steps, message=msg, key=f"loop:{'>'.join(agents)}@{region[0].step}"),
            second.from_agent,
            second.via_step if second.via_step is not None else second.step,
        ))  # fmt: skip
        i += reps * p
    return out


def _dropped(graph: AgentGraph, run: Run, cfg: Any) -> list[AgentFinding]:
    out: list[AgentFinding] = []
    by_idx = {s.idx: s for s in run.steps}
    for e in graph.edges:
        if e.status == "ok":
            continue
        if e.kind == "handoff":
            msg = f"{e.from_agent} handed off to {e.to_agent} but {e.error or 'nothing came of it'}"
            sev = "error"
        elif e.status == "error":
            why = _short(e.error or "", 120)
            msg = f"{e.from_agent} delegated to {e.to_agent} and it failed: {why}"
            sev = "error"
        else:
            msg = f"{e.from_agent} delegated to {e.to_agent} but got no result back"
            sev = "warn"
        anchor = e.via_step if e.via_step is not None else e.step
        step = by_idx.get(anchor) if anchor is not None else None
        ev: list[Evidence] = []
        if step is not None:
            field_, val = ("response.tool_calls", step.response) if step.operation == "chat" else (
                "request.args", step.request)  # fmt: skip
            ev.append(Evidence(step_idx=step.idx, field=field_, quote=excerpt(as_text(val))))
        steps = [x for x in (e.via_step, e.step) if x is not None]
        out.append(
            AgentFinding(
                Finding(
                    kind="multiagent.dropped_handoff",
                    severity=sev,
                    step=anchor,
                    steps=steps,
                    message=msg,
                    evidence=ev,
                    key=f"{e.kind}:{e.from_agent}>{e.to_agent}@{anchor}",
                ),
                e.from_agent if e.kind == "handoff" else e.to_agent,
                anchor,
            )
        )
    return out


def _context_lost(graph: AgentGraph, run: Run, cfg: Any) -> list[AgentFinding]:
    out: list[AgentFinding] = []
    skip = set(getattr(cfg, "ignore_kinds", []) or [])
    min_lost = max(1, int(getattr(cfg, "min_lost", 1)))
    by_idx = {s.idx: s for s in run.steps}
    for e in graph.edges:
        if e.status == "dropped" or e.step is None:
            continue
        lost = [f for f in lost_facts(run, graph, e) if f.kind not in skip]
        if len(lost) < min_lost:
            continue
        recv = next((s for s in sorted(run.steps, key=lambda s: s.idx) if s.agent == e.to_agent
                     and s.operation != "invoke_agent" and s.idx >= e.step), None)  # fmt: skip
        hard = any(f.kind in ("id", "email", "phone", "date", "money") for f in lost)
        what = ", ".join(f"{f.label} {f.value!r}" for f in lost[:4])
        more = f" (+{len(lost) - 4} more)" if len(lost) > 4 else ""
        ev = [Evidence(step_idx=f.step, field="request.messages", quote=f.quote)
              for f in lost[:3] if f.step in by_idx]  # fmt: skip
        step = recv.idx if recv is not None else e.step
        out.append(AgentFinding(
            Finding(kind="multiagent.context_lost", severity="error" if hard else "warn",
                    step=step, steps=[x for x in (e.via_step, step) if x is not None],
                    message=f"{e.from_agent} -> {e.to_agent} ({e.kind}): the receiver's input "
                            f"lacks what the sender knew: {what}{more}",
                    evidence=ev, key=f"{e.kind}:{e.from_agent}>{e.to_agent}@{step}"),
            e.from_agent, e.via_step if e.via_step is not None else step))  # fmt: skip
    return out


def _runaway(graph: AgentGraph, run: Run, cfg: Any) -> list[AgentFinding]:
    factor = float(getattr(cfg, "factor", 3.0))
    min_steps = int(getattr(cfg, "min_steps", 6))
    min_cost = float(getattr(cfg, "min_cost_usd", 0.001))
    agents = [n for n in graph.nodes.values() if n.kind == "agent" and n.llm_calls + n.tool_calls]
    if graph.edges:
        subs = [n for n in agents if graph.incoming(n.name)]
    else:
        subs = [n for n in agents if n.name != graph.entry]
        if graph.entry in graph.nodes and graph.nodes[graph.entry] in agents and not subs:
            subs = []
    out: list[AgentFinding] = []
    skip = recovered_errors(run)  # retried 429 / 5xx / timeouts are not steps of work

    def work(n: AgentNode) -> list[int]:
        return [i for i in n.steps if i not in skip]

    for n in subs:
        parents = {e.from_agent for e in graph.incoming(n.name)}
        sibs = [m for m in subs if m is not n and (not parents or not parents.isdisjoint(
            {e.from_agent for e in graph.incoming(m.name)}))]  # fmt: skip
        if not sibs:
            sibs = [m for m in subs if m is not n]
        if not sibs:
            continue
        reasons: list[str] = []
        n_steps = work(n)
        med_steps = median(len(work(m)) for m in sibs)
        if len(n_steps) >= min_steps and len(n_steps) >= factor * max(med_steps, 1):
            reasons.append(f"{len(n_steps)} steps vs a median of {med_steps:g} for its siblings")
        costs = [m.cost_usd for m in sibs if m.cost_usd is not None]
        if n.cost_usd is not None and costs:
            med_cost = median(costs)
            if n.cost_usd >= min_cost and med_cost > 0 and n.cost_usd >= factor * med_cost:
                reasons.append(f"${n.cost_usd:.4f} vs a median of ${med_cost:.4f}")
        if not reasons:
            continue
        out.append(AgentFinding(
            Finding(kind="multiagent.runaway_agent", severity="warn", step=n_steps[0],
                    steps=n_steps[:20], message=f"agent {n.name} ran away: " + "; ".join(reasons),
                    key=n.name),
            n.name, None))  # fmt: skip
    return out


def _orphans(graph: AgentGraph, run: Run, cfg: Any) -> list[AgentFinding]:
    if not graph.edges:
        return []  # no handoff or delegation recorded: the graph says nothing about links
    out: list[AgentFinding] = []
    for n in graph.nodes.values():
        if n.kind != "agent" or n.name == graph.entry or not n.steps:
            continue
        if graph.incoming(n.name):
            continue
        linked = (
            "only hands off to others" if graph.children(n.name) else "no handoff or delegation"
        )
        out.append(AgentFinding(
            Finding(kind="multiagent.orphan_agent", severity="info", step=n.steps[0],
                    steps=n.steps[:20], key=n.name,
                    message=f"agent {n.name} ran ({len(n.steps)} steps) but nothing handed work "
                            f"to it ({linked})"),
            None, None))  # fmt: skip
    return out


_ANALYSES = {
    "ping_pong": lambda g, r, c: _ping_pong(g, c),
    "dropped_handoff": _dropped,
    "context_lost": _context_lost,
    "runaway_agent": _runaway,
    "orphan_agent": _orphans,
}


def analyze(run: Run, graph: AgentGraph | None = None, cfg: Any = None) -> list[AgentFinding]:
    """All ``multiagent.*`` findings for ``run`` (attributed to agents), ``cfg`` a
    :class:`~crashlab.checks.config.MultiAgentConfig` (defaults when None)."""
    from .checks.config import MultiAgentConfig

    cfg = cfg or MultiAgentConfig()
    graph = graph or build_graph(run)
    if len(graph.nodes) < 2:
        return []
    out: list[AgentFinding] = []
    for name, fn in _ANALYSES.items():
        sub = getattr(cfg, name, None)
        if sub is not None and not sub.enabled:
            continue
        out.extend(fn(graph, run, sub))
    return out


def multiagent_findings(run: Run, cfg: Any = None) -> list[Finding]:
    return [a.finding for a in analyze(run, cfg=cfg)]


class _MultiAgentDetector(Detector):
    def on_end(self, run: Run, h: History) -> list[Finding]:
        cached = getattr(h, "_ma_findings", None)
        if cached is None or cached[0] != len(h.steps):
            view = run if len(run.steps) == len(h.steps) else run.model_copy(
                update={"steps": list(h.steps)})  # fmt: skip
            cached = (len(h.steps), [a.finding for a in analyze(view, cfg=self.cfg_root)])
            h._ma_findings = cached  # type: ignore[attr-defined]
        return [f for f in cached[1] if f.kind == self.kind]


def _detector(kind: str) -> type[_MultiAgentDetector]:
    return type(f"MultiAgent_{kind}", (_MultiAgentDetector,), {"kind": f"multiagent.{kind}"})


def build_detectors(cfg: Any) -> list[Detector]:
    """The enabled ``multiagent.*`` detectors for a ``MultiAgentConfig``."""
    out: list[Detector] = []
    for name in _ANALYSES:
        sub = getattr(cfg, name)
        if sub.enabled:
            d = _detector(name)(sub)
            d.cfg_root = cfg  # type: ignore[attr-defined]
            out.append(d)
    return out


# --- blame ------------------------------------------------------------------------------


@dataclass
class Blame:
    agent: str
    score: float  # share of the blame, 0..1 (sums to 1 over all faulty agents)
    role: str  # "root cause" | "propagated"
    first_fault: int | None
    reason: str
    caused_by: str | None = None
    downstream: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        d = {k: getattr(self, k) for k in (
            "agent", "role", "first_fault", "reason", "caused_by", "downstream")}  # fmt: skip
        d["score"] = round(self.score, 3)
        return d


@dataclass
class BlameReport:
    run_id: str
    name: str
    failed: bool
    ranking: list[Blame]
    note: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"run_id": self.run_id, "name": self.name, "failed": self.failed,
                "note": self.note, "ranking": [b.to_dict() for b in self.ranking]}  # fmt: skip


def _is_failed(run: Run) -> bool:
    return run.status == "error" or run.outcome == "fail" or any(
        c.status != "pass" for c in run.checks)  # fmt: skip


def blame(run: Run, graph: AgentGraph | None = None, cfg: Any = None) -> BlameReport:
    """Rank the agents of a (failed) run by how likely each introduced the error.

    Each agent's first faulty step is its first recorded error (sub-agent wrappers only as a
    fallback), or the step of an error-level finding of the run, or a ``multiagent.*``
    finding attributed to it (a sender that lost context or dropped a handoff). A fault is
    *propagated* when a handoff / delegation edge explains it: the sender faulted first (it
    passed on bad state), or the fault is the call into a sub-agent that itself failed.
    The rest are root causes; each is credited for the faults downstream of it."""
    graph = graph or build_graph(run)
    failed = _is_failed(run)
    steps = sorted(run.steps, key=lambda s: s.idx)
    if len(graph.nodes) < 1:
        note = "no agent labels on this run's steps (use crashlab.agent / agent_scope)"
        return BlameReport(run.run_id, run.name, failed, [], note)
    faults: dict[str, tuple[int, str]] = {}
    wrapper: dict[str, tuple[int, str]] = {}

    def add(agent: str | None, idx: int | None, why: str, store: dict) -> None:
        if agent is None or idx is None:
            return
        if agent not in store or idx < store[agent][0]:
            store[agent] = (idx, why)

    recovered = recovered_errors(run)  # retried 429 / 5xx / timeouts are not faults
    for s in steps:
        if s.error is None or s.agent is None or s.idx in recovered:
            continue
        why = (
            f"step {s.idx} ({s.operation} {s.name}): {s.error.type}: {_short(s.error.message, 100)}"
        )
        add(s.agent, s.idx, why, wrapper if s.operation == "invoke_agent" else faults)
    wrapper_only = {a for a in wrapper if a not in faults}
    for a in wrapper_only:
        faults[a] = wrapper[a]
    agent_of = {s.idx: s.agent for s in steps}
    for f in run.findings:
        if f.kind.startswith("multiagent.") or f.rank < 2:
            continue
        idx = f.step if f.step is not None else (f.steps[0] if f.steps else None)
        add(agent_of.get(idx), idx, f"step {idx} [{f.kind}]: {_short(f.message, 100)}", faults)
    for a in analyze(run, graph, cfg):
        if a.finding.kind in ("multiagent.runaway_agent", "multiagent.orphan_agent"):
            continue
        add(
            a.agent,
            a.blame_step,
            f"step {a.blame_step} [{a.finding.kind}]: {_short(a.finding.message, 100)}",
            faults,
        )
    # a failed outcome oracle (@crashlab.check) judges the run's final result: it points at the
    # agent that produced it (the last chat / tool step that is not a retried failure)
    bad_checks = [c for c in run.checks if c.status != "pass"]
    if bad_checks:
        live = [s for s in steps if s.agent and s.operation != "invoke_agent"
                and s.idx not in recovered]  # fmt: skip
        # the entry agent owns the run's result; fall back to whoever acted last
        final = next(
            (s for s in reversed(live) if s.agent == graph.entry), live[-1] if live else None
        )
        if final is not None:
            c = bad_checks[0]
            extra = f" (+{len(bad_checks) - 1} more)" if len(bad_checks) > 1 else ""
            add(final.agent, final.idx,
                f"step {final.idx} [check {c.name}: {c.status}]: "
                f"{_short(c.message or 'failed', 100)}{extra}", faults)  # fmt: skip
    if not faults:
        note = ("the run failed but no step, finding or handoff points at an agent"
                if failed else "no faulty steps found")  # fmt: skip
        return BlameReport(run.run_id, run.name, failed, [], note)

    cause: dict[str, str] = {}
    for e in graph.edges:
        if e.status == "dropped" and e.to_agent not in faults:
            continue
        a, b = e.from_agent, e.to_agent
        # the fault is the call into a failing sub-agent: it was caused by that agent
        if a in faults and b in faults and e.kind == "delegation" and (
            a in wrapper_only or e.step is not None and faults[a][0] == e.step
            or e.via_step is not None and faults[a][0] == e.via_step):  # fmt: skip
            cause.setdefault(a, b)
        # the sender faulted before the receiver did: it passed on bad state
        elif a in faults and b in faults and faults[a][0] < faults[b][0]:
            cause.setdefault(b, a)

    # break cycles: a cause chain must end
    def root_of(x: str) -> str:
        seen: set[str] = set()
        while x in cause and x not in seen:
            seen.add(x)
            x = cause[x]
        return x

    for a in list(cause):
        if root_of(a) in cause:  # cycle: keep the earliest fault as the root
            members = {a}
            x = cause[a]
            while x not in members:
                members.add(x)
                x = cause[x]
            keep = min(members, key=lambda m: faults[m][0])
            cause.pop(keep, None)
    roots = {a: root_of(a) for a in faults}
    down: dict[str, list[str]] = defaultdict(list)
    for a, r in roots.items():
        if a != r:
            down[r].append(a)
    raw: dict[str, float] = {}
    for a in faults:
        raw[a] = (1.0 + 0.5 * len(down[a])) if roots[a] == a else 0.1
    total = sum(raw.values()) or 1.0
    ranking = [
        Blame(
            a,
            raw[a] / total,
            "root cause" if roots[a] == a else "propagated",
            faults[a][0],
            faults[a][1],
            cause.get(a),
            sorted(down[a], key=lambda x: faults[x][0]),
        )
        for a in faults
    ]
    ranking.sort(key=lambda b: (-b.score, b.first_fault if b.first_fault is not None else 10**9))
    note = None if failed else "the run did not fail; these are the faults it had anyway"
    return BlameReport(run.run_id, run.name, failed, ranking, note)


# --- crashlab.agent("name") as a context manager / decorator ------------------------------


class AgentSpan:
    """``with crashlab.agent("researcher"): ...`` labels everything recorded inside with
    that agent (like :func:`crashlab.agent_scope`) and, in a recorded run, adds an
    ``invoke_agent`` step so the block shows up as a delegation of the enclosing agent::

        with crashlab.agent("researcher", message="find the order") as span:
            answer = research(...)
            span.result = answer

    Also a decorator: ``@crashlab.agent("researcher")``. Works in ``with`` and ``async
    with``. ``message`` (what the parent passed on) and ``span.result`` are shown on the
    edge of ``crashlab agents``."""

    def __init__(self, name: str, *, message: Any = None) -> None:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("crashlab.agent(name): name must be a non-empty string")
        self.name = name
        self.message = message
        self.result: Any = None
        self._stack: list[Any] = []

    def __enter__(self) -> AgentSpan:
        from .capture._steps import begin_step
        from .context import AGENT_ATTR, agent_scope

        stack = contextlib.ExitStack()
        pending = begin_step(
            "invoke_agent", self.name,
            {"args": {} if self.message is None else {"message": _json_safe(self.message)}},
            attributes={AGENT_ATTR: self.name},
        )  # fmt: skip
        try:
            if pending is not None:
                pending.replay_source()
                stack.enter_context(pending.activate())
            stack.enter_context(agent_scope(self.name))
        except BaseException:
            stack.close()
            raise
        self._stack.append((stack, pending))
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        stack, pending = self._stack.pop()
        stack.close()
        if pending is not None and not pending.done:
            if exc is not None:
                pending.fail(exc)
            else:
                pending.finish({"result": _json_safe(self.result)})
        return False

    async def __aenter__(self) -> AgentSpan:
        return self.__enter__()

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        return self.__exit__(exc_type, exc, tb)

    def __call__(self, fn: Any) -> Any:
        from .capture.agent import agent

        return agent(name=self.name)(fn)


def _json_safe(value: Any) -> Any:
    from .capture.normalize import to_jsonable

    return to_jsonable(value)
