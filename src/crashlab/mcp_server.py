"""``crashlab mcp-server``: crashlab as a Model Context Protocol server.

Coding agents (Cursor, Claude Code, Codex ...) connect over stdio and debug failed agent
runs themselves: list and inspect runs, diagnose, check, diff, triage, search, read fleet
stats and anomalies, and ask for a fix. This is the opposite direction of
:mod:`crashlab.integrations.mcp`, which *records* the calls of an MCP client.

The protocol is implemented by hand (JSON-RPC 2.0, newline-delimited JSON on stdin /
stdout, logs on stderr only), so the server needs no ``mcp`` package and never uses one
if it is installed. It is read-only: no tool writes to the store or calls an LLM. The two
tools that run user code (``verify_patch``, ``replay_run``) exist only with
``allow_exec=True``. Every payload goes through the secret redaction of
:mod:`crashlab.bundle` and is cut to a size cap before it is returned.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from typing import IO, Any

from ._version import __version__

PROTOCOL_VERSION = "2025-06-18"
SUPPORTED_VERSIONS = ("2025-06-18", "2025-03-26", "2024-11-05")
SERVER_NAME = "crashlab"
MAX_BYTES = 60_000  # a tool result / resource is cut to about this many characters
URI_PREFIX = "crashlab://runs/"

# JSON-RPC error codes
PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603
RESOURCE_NOT_FOUND = -32002

INSTRUCTIONS = (
    "crashlab records AI agent runs (LLM calls, tool calls, errors). Start with triage or "
    "list_runs, then show_run, diagnose_run and check_run on a failing run, get_step for "
    "one step in full, diff_runs against a good run, and suggest_fix. Run ids accept a "
    "unique prefix or 'last'. All output is redacted and truncated. The server is "
    "read-only."
)


class ToolError(Exception):
    """A failure the caller can act on; returned as a tool result with ``isError``."""


class RpcError(Exception):
    def __init__(self, code: int, message: str, data: Any = None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.data = data


def log(msg: str) -> None:
    print(f"crashlab mcp-server: {msg}", file=sys.stderr, flush=True)


# --- payload safety --------------------------------------------------------------------


def _jsonable(obj: Any) -> Any:
    """A JSON-safe copy: models, dataclasses, datetimes, sets, bytes, anything else."""
    try:
        from pydantic import BaseModel
    except ImportError:  # pragma: no cover
        BaseModel = ()  # type: ignore[assignment,misc]  # noqa: N806
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        return obj if obj == obj and obj not in (float("inf"), float("-inf")) else None
    if isinstance(obj, BaseModel):
        return _jsonable(obj.model_dump(mode="json"))
    if isinstance(obj, datetime):
        return obj.isoformat()
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set, frozenset)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, bytes):
        return f"<{len(obj)} bytes>"
    if hasattr(obj, "to_dict"):
        try:
            return _jsonable(obj.to_dict())
        except Exception:  # pragma: no cover
            pass
    if hasattr(obj, "__dataclass_fields__"):
        from dataclasses import asdict

        return _jsonable(asdict(obj))
    if hasattr(obj, "value") and isinstance(getattr(obj, "value", None), (str, int)):
        return obj.value  # enums
    return str(obj)


def redact(obj: Any) -> Any:
    """Mask secrets (API keys, tokens, ...) in every string of ``obj``; reuses the
    detectors behind ``crashlab bundle`` / ``audit-secrets``. Fails closed."""
    data = _jsonable(obj)
    try:
        from .bundle import _redact_obj

        out, _ = _redact_obj(data, include_pii=False)
        return out
    except Exception as exc:  # pragma: no cover - never leak on a redaction bug
        log(f"redaction failed ({type(exc).__name__}); withholding the payload")
        return {"error": "redaction failed; payload withheld"}


def _shrink(obj: Any, str_cap: int, list_cap: int, depth: int = 0) -> Any:
    if isinstance(obj, str):
        if len(obj) > str_cap:
            return obj[:str_cap] + f"...[+{len(obj) - str_cap} chars]"
        return obj
    if isinstance(obj, list):
        out = [_shrink(v, str_cap, list_cap, depth + 1) for v in obj[:list_cap]]
        if len(obj) > list_cap:
            out.append(f"...[+{len(obj) - list_cap} more items]")
        return out
    if isinstance(obj, dict):
        return {k: _shrink(v, str_cap, list_cap, depth + 1) for k, v in obj.items()}
    return obj


def render(obj: Any, limit: int = MAX_BYTES) -> tuple[str, bool]:
    """Redacted JSON text of ``obj`` no longer than about ``limit`` characters.
    Returns ``(text, truncated)``; long strings and lists are cut progressively."""
    data = redact(obj)
    text = json.dumps(data, ensure_ascii=True, default=str)
    if len(text) <= limit:
        return text, False
    for str_cap, list_cap in ((4000, 100), (1500, 50), (600, 25), (200, 12), (80, 6)):
        text = json.dumps(_shrink(data, str_cap, list_cap), ensure_ascii=True, default=str)
        if len(text) <= limit:
            if isinstance(data, dict):
                shrunk = _shrink(data, str_cap, list_cap)
                shrunk["_truncated"] = True
                text = json.dumps(shrunk, ensure_ascii=True, default=str)
                if len(text) <= limit:
                    return text, True
            else:
                return text, True
    return json.dumps({"_truncated": True, "preview": text[: max(limit - 60, 0)]}), True


# --- tool implementations --------------------------------------------------------------


def _preview(value: Any, n: int = 300) -> str:
    text = value if isinstance(value, str) else json.dumps(_jsonable(value), default=str)
    return text if len(text) <= n else text[:n] + "..."


def _last_text(messages: Any) -> str:
    if not isinstance(messages, list) or not messages:
        return ""
    msg = messages[-1]
    if not isinstance(msg, dict):
        return _preview(msg)
    parts = msg.get("parts")
    if isinstance(parts, list):
        bits = []
        for p in parts:
            if isinstance(p, dict):
                if p.get("type") == "tool_call":
                    bits.append(f"tool_call {p.get('name')}({_preview(p.get('arguments'), 120)})")
                else:
                    bits.append(str(p.get("content", "")))
        return _preview(" | ".join(bits))
    return _preview(msg.get("content", ""))


def _step_digest(step: Any) -> dict[str, Any]:
    d: dict[str, Any] = {
        "idx": step.idx,
        "operation": step.operation,
        "name": step.name,
        "source": step.source,
        "duration_ms": round(step.duration_ms, 1),
    }
    if step.agent:
        d["agent"] = step.agent
    if step.error is not None:
        d["error"] = {"type": step.error.type, "message": _preview(step.error.message, 300)}
    if step.operation == "execute_tool":
        d["args"] = _preview(step.request.get("args", {}), 200)
        if step.response is not None:
            d["result"] = _preview(step.response.get("result"), 300)
    elif step.operation == "chat":
        d["last_input"] = _last_text(step.request.get("messages"))
        if step.response:
            d["output"] = _last_text(step.response.get("messages"))
            if step.response.get("finish_reason"):
                d["finish_reason"] = step.response.get("finish_reason")
    return d


def _run_summary(run: Any) -> dict[str, Any]:
    diag = run.diagnosis
    return {
        "run_id": run.run_id,
        "name": run.name,
        "status": run.status,
        "outcome": run.outcome,
        "outcome_reason": run.outcome_reason,
        "error": run.error.model_dump(mode="json", exclude={"traceback"}) if run.error else None,
        "started_at": run.started_at.isoformat(),
        "ended_at": run.ended_at.isoformat() if run.ended_at else None,
        "input": run.input,
        "output": run.output,
        "usage": run.usage.model_dump(mode="json"),
        "tags": run.tags,
        "forked_from": run.forked_from,
        "fork_step": run.fork_step,
        "replay_of": run.replay_of,
        "step_count": len(run.steps),
        "findings": [
            {"kind": f.kind, "severity": f.severity, "steps": f.steps, "message": f.message}
            for f in run.findings
        ],
        "checks": [c.model_dump(mode="json") for c in run.checks],
        "diagnosis": (
            {
                "label": diag.label.value,
                "failing_step": diag.failing_step,
                "root_cause": diag.root_cause,
                "confidence": diag.confidence,
                "model": diag.model,
                "fixes": len(diag.fixes),
            }
            if diag
            else None
        ),
    }


def _str(args: dict[str, Any], key: str, default: str | None = None) -> str | None:
    v = args.get(key, default)
    if v is None:
        return None
    if not isinstance(v, str):
        raise ToolError(f"'{key}' must be a string")
    return v


def _int(args: dict[str, Any], key: str, default: int, lo: int = 0, hi: int = 10_000) -> int:
    v = args.get(key, default)
    if isinstance(v, bool) or not isinstance(v, int):
        raise ToolError(f"'{key}' must be an integer")
    return max(lo, min(hi, v))


def _bool(args: dict[str, Any], key: str, default: bool = False) -> bool:
    v = args.get(key, default)
    if not isinstance(v, bool):
        raise ToolError(f"'{key}' must be true or false")
    return v


def _since(args: dict[str, Any]) -> datetime | None:
    value = _str(args, "since")
    if not value:
        return None
    from ._runscan import parse_since

    try:
        return parse_since(value)
    except ValueError as exc:
        raise ToolError(str(exc)) from None


@dataclass
class Tool:
    name: str
    description: str
    properties: dict[str, Any]
    required: tuple[str, ...]
    handler: Callable[[Server, dict[str, Any]], Any]
    exec_only: bool = False

    def schema(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "inputSchema": {
                "type": "object",
                "properties": self.properties,
                "required": list(self.required),
                "additionalProperties": False,
            },
            "annotations": {
                "title": self.name,
                "readOnlyHint": not self.exec_only,
                "destructiveHint": False,
                "idempotentHint": not self.exec_only,
                "openWorldHint": False,
            },
        }


_RUN = {"type": "string", "description": "Run id, unique id prefix, or 'last'."}
_NAME = {"type": "string", "description": "Only runs of this agent name."}
_SINCE = {"type": "string", "description": "Relative window (30m, 2h, 7d, 1w) or ISO date."}
_LIMIT = {"type": "integer", "description": "Maximum number of items."}


def t_list_runs(srv: Server, a: dict[str, Any]) -> Any:
    from ._runscan import _as_utc

    status = _str(a, "status")
    since = _since(a)
    limit = _int(a, "limit", 20, 1, 500)
    rows = srv.store.list_runs(
        limit=None, name=_str(a, "name"), flagged="warn" if _bool(a, "flagged") else None
    )
    out = []
    for r in rows:
        if status and r.get("status") != status:
            continue
        if since is not None:
            started = _as_utc(r.get("started_at"))
            if started is None or started < since:
                continue
        out.append(
            {
                k: r.get(k)
                for k in (
                    "run_id",
                    "name",
                    "status",
                    "outcome",
                    "steps",
                    "total_tokens",
                    "cost_usd",
                    "flag_count",
                    "max_severity",
                    "started_at",
                )  # fmt: skip
            }
        )
        if len(out) >= limit:
            break
    return {"count": len(out), "runs": out}


def t_show_run(srv: Server, a: dict[str, Any]) -> Any:
    run = srv.load(_str(a, "run", "last"))
    max_steps = _int(a, "max_steps", 60, 0, 1000)
    data = _run_summary(run)
    data["steps"] = [_step_digest(s) for s in run.steps[:max_steps]]
    if len(run.steps) > max_steps:
        data["steps_omitted"] = len(run.steps) - max_steps
    data["hint"] = "get_step returns one step in full."
    return data


def t_get_step(srv: Server, a: dict[str, Any]) -> Any:
    run = srv.load(_str(a, "run", "last"))
    return srv.step_payload(run, _int(a, "index", 0, 0, 10**9), a.get("index") is not None)


def t_diagnose_run(srv: Server, a: dict[str, Any]) -> Any:
    run = srv.load(_str(a, "run", "last"))
    return srv.heuristic_diagnosis(run)


def t_check_run(srv: Server, a: dict[str, Any]) -> Any:
    from .checks import evaluate, resolve_config

    run = srv.load(_str(a, "run", "last"))
    cfg = resolve_config(None, base=run.check_config)
    found = evaluate(run, cfg, store=srv.store)  # in memory: nothing is saved
    return {
        "run_id": run.run_id,
        "outcome": run.outcome,
        "findings": [f.model_dump(mode="json") for f in found],
        "stored_findings": len(run.findings),
        "checks": [c.model_dump(mode="json") for c in run.checks],
        "note": "Findings are computed now and not stored (the server is read-only).",
    }


def t_diff_runs(srv: Server, a: dict[str, Any]) -> Any:
    from .compare import diff

    run_a = srv.load(_str(a, "run_a", "last"))
    ref_b = _str(a, "run_b")
    if ref_b is None:
        parent = run_a.forked_from or run_a.replay_of
        if parent is None:
            raise ToolError("give run_b (run_a is not a fork or replay of another run)")
        run_a, run_b = srv.load(parent), run_a
    else:
        run_b = srv.load(ref_b)
    return diff(run_a, run_b).to_dict()


def t_triage(srv: Server, a: dict[str, Any]) -> Any:
    from .triage import triage_runs

    res = triage_runs(
        store=srv.store,
        name=_str(a, "name"),
        since=_since(a),
        flagged=_bool(a, "flagged"),
        limit=_int(a, "limit", 10, 1, 100),
        save=False,
    )
    return res.to_dict()


def t_search_runs(srv: Server, a: dict[str, Any]) -> Any:
    from .search import search_runs

    res = search_runs(
        _str(a, "query"),
        store=srv.store,
        tool=_str(a, "tool"),
        model=_str(a, "model"),
        check=_str(a, "check"),
        label=_str(a, "label"),
        errors=_bool(a, "errors"),
        status=_str(a, "status"),
        outcome=_str(a, "outcome"),
        name=_str(a, "name"),
        since=_since(a),
        regex=_bool(a, "regex"),
        limit=_int(a, "limit", 20, 1, 200),
        max_hits_per_run=_int(a, "max_hits_per_run", 5, 1, 50),
    )
    return res.to_dict()


def t_fleet_stats(srv: Server, a: dict[str, Any]) -> Any:
    from .stats import compute_stats

    return compute_stats(
        srv.store,
        since=_str(a, "since"),
        name=_str(a, "name"),
        limit=_int(a, "limit", 500, 1, 5000),
    ).to_dict()


def t_anomalies(srv: Server, a: dict[str, Any]) -> Any:
    try:
        from .anomaly import scan_anomalies
    except ImportError:  # pragma: no cover
        raise ToolError("anomaly detection is not available in this crashlab") from None
    metric = a.get("metric")
    if metric is not None and not (
        isinstance(metric, str)
        or (isinstance(metric, list) and all(isinstance(m, str) for m in metric))
    ):
        raise ToolError("'metric' must be a string or a list of strings")
    try:
        rep = scan_anomalies(
            srv.store,
            metric,
            since=_str(a, "since"),
            name=_str(a, "name"),
            direction=_str(a, "direction", "high") or "high",
            min_runs=_int(a, "min_runs", 8, 3, 1000),
        )
    except ValueError as exc:
        raise ToolError(str(exc)) from None
    data = rep.to_dict()
    limit = _int(a, "limit", 30, 1, 500)
    if isinstance(data.get("anomalies"), list) and len(data["anomalies"]) > limit:
        data["anomalies_omitted"] = len(data["anomalies"]) - limit
        data["anomalies"] = data["anomalies"][:limit]
    return data


def t_suggest_fix(srv: Server, a: dict[str, Any]) -> Any:
    run = srv.load(_str(a, "run", "last"))
    diag = srv.heuristic_diagnosis(run)
    out: dict[str, Any] = {"run_id": run.run_id, "diagnosis": diag, "fixes": [], "repairs": []}
    stored = run.diagnosis.fixes if run.diagnosis else []
    for f in stored:
        out["fixes"].append(
            {
                "fix_id": f.fix_id,
                "rank": f.rank,
                "kind": f.kind,
                "target": f.target,
                "before": f.before,
                "after": f.after,
                "rationale": f.rationale,
                "expected_effect": f.expected_effect,
                "test_only": f.test_only,
                "tried": f.tried,
            }
        )
    try:
        from .repair import repairs

        out["repairs"] = repairs(run.run_id, store_dir=srv.store.root)[:5]
    except Exception:
        pass
    root = diag.get("root_cause") or ""
    if not out["fixes"]:
        out["suggestion"] = (
            f"No stored patch for this run. Diagnosis: {diag.get('label')} at step "
            f"{diag.get('failing_step')}: {root} Fix the cause in your agent's prompt, tool "
            f"description or error handling, then re-run. To have crashlab propose patches "
            f"with an LLM run `crashlab fix {run.run_id}` (needs a model; not done here)."
        )
    else:
        out["suggestion"] = (
            "Stored patches are listed in 'fixes'; check one with `crashlab verify "
            f"{run.run_id} --fix 1` (or the verify_patch tool when the server runs with "
            "--allow-exec)."
        )
    return out


def t_verify_patch(srv: Server, a: dict[str, Any]) -> Any:
    from .verify import verify

    run = srv.load(_str(a, "run", "last"))
    fix = a.get("fix", 1)
    if not isinstance(fix, (str, int)) or isinstance(fix, bool):
        raise ToolError("'fix' must be a fix id / number or a patch file path")
    try:
        v = verify(run, fix, k=_int(a, "k", 3, 1, 20), store_dir=srv.store.root)
    except Exception as exc:
        raise ToolError(f"verify failed: {type(exc).__name__}: {exc}") from None
    return v.model_dump(mode="json")


def t_replay_run(srv: Server, a: dict[str, Any]) -> Any:
    from .replay import replay

    run = srv.load(_str(a, "run", "last"))
    try:
        rep = replay(run, offline=True, store_dir=srv.store.root)
    except Exception as exc:
        raise ToolError(f"replay failed: {type(exc).__name__}: {exc}") from None
    return {
        "replay_run_id": rep.run_id,
        "replay_of": run.run_id,
        "status": rep.status,
        "outcome": rep.outcome,
        "steps": len(rep.steps),
        "served_from_cassette": sum(1 for s in rep.steps if s.source == "cassette"),
        "error": rep.error.model_dump(mode="json", exclude={"traceback"}) if rep.error else None,
    }


TOOLS: tuple[Tool, ...] = (
    Tool("list_runs", "List recorded agent runs, newest first, with status, outcome, cost.",
         {"name": _NAME, "status": {"type": "string",
          "enum": ["running", "ok", "error", "interrupted"]},
          "since": _SINCE,
          "flagged": {"type": "boolean", "description": "Only runs with findings."},
          "limit": _LIMIT}, (), t_list_runs),
    Tool("show_run", "One run: summary (status, outcome, usage, findings, diagnosis) and a "
         "digest of its steps. Secrets are redacted.",
         {"run": _RUN, "max_steps": {"type": "integer", "description": "Steps to include."}},
         (), t_show_run),
    Tool("get_step", "One step of a run in full: request, response, error, attributes.",
         {"run": _RUN, "index": {"type": "integer", "description": "Step index (idx)."}},
         ("index",), t_get_step),
    Tool("diagnose_run", "Heuristic (rule-based, no LLM) diagnosis of a run: failure label, "
         "culprit step, root cause and evidence.", {"run": _RUN}, (), t_diagnose_run),
    Tool("check_run", "Run crashlab's runtime checks on a run and return the findings "
         "(loops, tool errors ignored, budget, groundedness ...). Nothing is stored.",
         {"run": _RUN}, (), t_check_run),
    Tool("diff_runs", "Compare two runs step by step: outcome, usage, first divergence, "
         "tool sequence, findings. Omit run_b to compare a fork or replay with its parent.",
         {"run_a": _RUN, "run_b": _RUN}, ("run_a",), t_diff_runs),
    Tool("triage", "Cluster failed runs by failure signature, ranked by size, each with a "
         "heuristic diagnosis of its representative.",
         {"name": _NAME, "since": _SINCE, "flagged": {"type": "boolean"}, "limit": _LIMIT},
         (), t_triage),
    Tool("search_runs", "Search stored runs (prompts, outputs, tool args and results, errors) "
         "with optional filters.",
         {"query": {"type": "string"}, "tool": {"type": "string"}, "model": {"type": "string"},
          "check": {"type": "string"}, "label": {"type": "string"},
          "errors": {"type": "boolean"}, "status": {"type": "string"},
          "outcome": {"type": "string"}, "name": _NAME, "since": _SINCE,
          "regex": {"type": "boolean"}, "limit": _LIMIT,
          "max_hits_per_run": {"type": "integer"}}, (), t_search_runs),
    Tool("fleet_stats", "Fleet health: pass rate, cost, latency percentiles, tool error rates.",
         {"since": _SINCE, "name": _NAME, "limit": _LIMIT}, (), t_fleet_stats),
    Tool("anomalies", "Unusually expensive, slow, large or failing runs, shifts and steps "
         "compared with their peers.",
         {"metric": {"type": ["string", "array"], "items": {"type": "string"}},
          "since": _SINCE, "name": _NAME,
          "direction": {"type": "string", "enum": ["high", "low", "both"]},
          "min_runs": {"type": "integer"}, "limit": _LIMIT}, (), t_anomalies),
    Tool("suggest_fix", "Diagnosis plus the patches already stored for the run and its past "
         "repair attempts. Offline: no model call, nothing written.",
         {"run": _RUN}, (), t_suggest_fix),
    Tool("verify_patch", "Fork the run k times with a stored fix (and without, as controls) "
         "and give a verdict. Runs the agent's code; writes forks to the store.",
         {"run": _RUN, "fix": {"type": ["string", "integer"],
                               "description": "Fix id / number, or a patch file path."},
          "k": {"type": "integer"}}, (), t_verify_patch, exec_only=True),
    Tool("replay_run", "Re-execute a run offline from its recording and report whether it "
         "reproduces. Runs the agent's code; writes the replay to the store.",
         {"run": _RUN}, (), t_replay_run, exec_only=True),
)  # fmt: skip


# --- server ----------------------------------------------------------------------------


class Server:
    """The protocol handler. ``handle(message)`` maps one JSON-RPC message to its
    response (``None`` for a notification)."""

    def __init__(
        self,
        store: Any = None,
        *,
        allow_exec: bool = False,
        max_bytes: int = MAX_BYTES,
    ) -> None:
        from .store import Store

        self.store = store if hasattr(store, "list_runs") else Store(store)
        self.allow_exec = allow_exec
        self.max_bytes = max_bytes
        self.protocol = PROTOCOL_VERSION
        self.initialized = False

    # helpers used by the tools
    def load(self, ref: str | None) -> Any:
        from .store import RunNotFoundError

        try:
            return self.store.load_run(ref or "last")
        except RunNotFoundError as exc:
            raise ToolError(str(exc)) from None
        except (ValueError, OSError) as exc:
            raise ToolError(f"cannot load run {ref!r}: {exc}") from None

    def heuristic_diagnosis(self, run: Any) -> dict[str, Any]:
        from .diagnose import diagnose

        d = diagnose(run, heuristic=True, save=False, store=None, cache=False)
        data = d.model_dump(mode="json", exclude={"fixes"})
        data["failure"] = d.is_failure
        return data

    def step_payload(self, run: Any, idx: int, given: bool) -> dict[str, Any]:
        if not given:
            raise ToolError("'index' is required")
        step = next((s for s in run.steps if s.idx == idx), None)
        if step is None:
            raise ToolError(f"run {run.run_id} has no step {idx} ({len(run.steps)} steps)")
        data = step.model_dump(mode="json", exclude={"raw_request", "raw_response"})
        if data.get("error"):
            data["error"].pop("traceback", None)
        return data

    def tools(self) -> list[Tool]:
        return [t for t in TOOLS if self.allow_exec or not t.exec_only]

    # protocol
    def handle(self, msg: Any) -> dict[str, Any] | None:
        if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0":
            return self._error(None, INVALID_REQUEST, "not a JSON-RPC 2.0 message")
        method = msg.get("method")
        has_id = "id" in msg
        mid = msg.get("id")
        if not isinstance(method, str):
            if has_id and ("result" in msg or "error" in msg):
                return None  # a response to a request we never send
            return self._error(mid if has_id else None, INVALID_REQUEST, "missing method")
        if has_id and (isinstance(mid, bool) or not isinstance(mid, (str, int, float))):
            return self._error(None, INVALID_REQUEST, "id must be a string or a number")
        params = msg.get("params")
        if params is None:
            params = {}
        if not isinstance(params, dict):
            return self._error(mid, INVALID_PARAMS, "params must be an object") if has_id else None
        if not has_id:
            self._notification(method, params)
            return None
        try:
            return {"jsonrpc": "2.0", "id": mid, "result": self._request(method, params)}
        except RpcError as exc:
            return self._error(mid, exc.code, exc.message, exc.data)
        except Exception as exc:
            log(f"internal error in {method}: {type(exc).__name__}: {exc}")
            return self._error(mid, INTERNAL_ERROR, f"internal error: {type(exc).__name__}")

    @staticmethod
    def _error(mid: Any, code: int, message: str, data: Any = None) -> dict[str, Any]:
        err: dict[str, Any] = {"code": code, "message": message}
        if data is not None:
            err["data"] = data
        return {"jsonrpc": "2.0", "id": mid, "error": err}

    def _notification(self, method: str, params: dict[str, Any]) -> None:
        if method == "notifications/initialized":
            self.initialized = True
        elif method == "notifications/cancelled":
            log(f"request cancelled: {params.get('requestId')}")
        # any other notification is ignored, as the spec says

    def _request(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        if method == "initialize":
            return self._initialize(params)
        if method == "ping":
            return {}
        if method == "tools/list":
            return {"tools": [t.schema() for t in self.tools()]}
        if method == "tools/call":
            return self._call_tool(params)
        if method == "resources/list":
            return self._list_resources()
        if method == "resources/templates/list":
            return {
                "resourceTemplates": [
                    {
                        "uriTemplate": URI_PREFIX + "{id}",
                        "name": "run",
                        "description": "A recorded run: summary and step digest.",
                        "mimeType": "application/json",
                    },
                    {
                        "uriTemplate": URI_PREFIX + "{id}/steps/{n}",
                        "name": "step",
                        "description": "One step of a run in full.",
                        "mimeType": "application/json",
                    },
                ]
            }
        if method == "resources/read":
            return self._read_resource(params)
        raise RpcError(METHOD_NOT_FOUND, f"method not found: {method}")

    def _initialize(self, params: dict[str, Any]) -> dict[str, Any]:
        wanted = params.get("protocolVersion")
        self.protocol = wanted if wanted in SUPPORTED_VERSIONS else PROTOCOL_VERSION
        return {
            "protocolVersion": self.protocol,
            "capabilities": {
                "tools": {"listChanged": False},
                "resources": {"subscribe": False, "listChanged": False},
            },
            "serverInfo": {"name": SERVER_NAME, "title": "crashlab", "version": __version__},
            "instructions": INSTRUCTIONS
            + (" verify_patch and replay_run run user code and are enabled." if self.allow_exec
               else " verify_patch and replay_run are disabled (start with --allow-exec)."),
        }  # fmt: skip

    def _call_tool(self, params: dict[str, Any]) -> dict[str, Any]:
        name = params.get("name")
        args = params.get("arguments")
        if args is None:
            args = {}
        if not isinstance(name, str) or not isinstance(args, dict):
            raise RpcError(INVALID_PARAMS, "tools/call needs a name and an arguments object")
        tool = next((t for t in TOOLS if t.name == name), None)
        if tool is None:
            raise RpcError(INVALID_PARAMS, f"unknown tool: {name}")
        if tool.exec_only and not self.allow_exec:
            return self._tool_result(
                {"error": f"{name} runs user code and is disabled; start the server with "
                          "--allow-exec to enable it."}, error=True)  # fmt: skip
        unknown = sorted(set(args) - set(tool.properties))
        if unknown:
            return self._tool_result({"error": f"unknown argument(s): {', '.join(unknown)}"}, True)
        missing = [r for r in tool.required if r not in args]
        if missing:
            return self._tool_result({"error": f"missing argument(s): {', '.join(missing)}"}, True)
        try:
            return self._tool_result(tool.handler(self, args))
        except ToolError as exc:
            return self._tool_result({"error": str(exc)}, True)
        except Exception as exc:
            log(f"tool {name} failed: {type(exc).__name__}: {exc}")
            return self._tool_result({"error": f"{type(exc).__name__}: {exc}"}, True)

    def _tool_result(self, payload: Any, error: bool = False) -> dict[str, Any]:
        text, truncated = render(payload, self.max_bytes)
        result: dict[str, Any] = {"content": [{"type": "text", "text": text}], "isError": error}
        if self.protocol >= "2025-06-18" and not truncated:
            data = json.loads(text)
            result["structuredContent"] = data if isinstance(data, dict) else {"result": data}
        return result

    def _list_resources(self) -> dict[str, Any]:
        rows = self.store.list_runs(limit=100)
        return {
            "resources": [
                {
                    "uri": f"{URI_PREFIX}{r['run_id']}",
                    "name": f"{r['name']} {r['run_id'][:10]}",
                    "description": f"{r['status']} / {r['outcome']}, {r['steps']} steps, "
                    f"started {r['started_at']}",
                    "mimeType": "application/json",
                }
                for r in rows
            ]
        }

    def _read_resource(self, params: dict[str, Any]) -> dict[str, Any]:
        uri = params.get("uri")
        if not isinstance(uri, str):
            raise RpcError(INVALID_PARAMS, "resources/read needs a uri")
        if not uri.startswith(URI_PREFIX):
            raise RpcError(RESOURCE_NOT_FOUND, f"resource not found: {uri}", {"uri": uri})
        parts = uri[len(URI_PREFIX) :].split("/")
        try:
            if len(parts) == 1 and parts[0]:
                payload = t_show_run(self, {"run": parts[0]})
            elif len(parts) == 3 and parts[1] == "steps" and parts[2].isdigit():
                run = self.load(parts[0])
                payload = self.step_payload(run, int(parts[2]), True)
            else:
                raise RpcError(RESOURCE_NOT_FOUND, f"resource not found: {uri}", {"uri": uri})
        except ToolError as exc:
            raise RpcError(RESOURCE_NOT_FOUND, str(exc), {"uri": uri}) from None
        text, _ = render(payload, self.max_bytes)
        return {"contents": [{"uri": uri, "mimeType": "application/json", "text": text}]}

    # transport
    def handle_line(self, line: str) -> str | None:
        """One line of input to one line of output (or ``None``). Handles batches."""
        line = line.strip().lstrip("\ufeff")
        if not line:
            return None
        try:
            msg = json.loads(line)
        except ValueError:
            return json.dumps(self._error(None, PARSE_ERROR, "parse error"))
        if isinstance(msg, list):
            if not msg:
                return json.dumps(self._error(None, INVALID_REQUEST, "empty batch"))
            replies = [r for r in (self.handle(m) for m in msg) if r is not None]
            return json.dumps(replies, ensure_ascii=True) if replies else None
        reply = self.handle(msg)
        return json.dumps(reply, ensure_ascii=True) if reply is not None else None

    def serve(self, stdin: IO[str] | None = None, stdout: IO[str] | None = None) -> None:
        """Read newline-delimited JSON-RPC from ``stdin`` until EOF, answer on ``stdout``."""
        stdin = stdin or sys.stdin
        stdout = stdout or sys.stdout
        for line in stdin:
            reply = self.handle_line(line)
            if reply is not None:
                stdout.write(reply + "\n")
                stdout.flush()


def serve(
    store: Any = None,
    *,
    allow_exec: bool = False,
    stdin: IO[str] | None = None,
    stdout: IO[str] | None = None,
) -> None:
    """Run the server on stdio (or the given text streams) until the client closes it."""
    if stdin is None:
        stdin = sys.stdin
        if hasattr(stdin, "reconfigure"):
            stdin.reconfigure(encoding="utf-8", errors="replace")
    if stdout is None:
        # the protocol channel: nothing else may ever be printed to it
        stdout = sys.stdout
        if hasattr(stdout, "reconfigure"):
            stdout.reconfigure(encoding="utf-8", newline="\n")
    srv = Server(store, allow_exec=allow_exec)
    log(
        f"ready (store {srv.store.root}, "
        f"{'exec tools enabled' if allow_exec else 'read-only'}, protocol {PROTOCOL_VERSION})"
    )
    srv.serve(stdin, stdout)


# --- client config snippets ------------------------------------------------------------

CLIENTS = ("cursor", "claude", "codex")


def print_config(client: str, store: str | None = None, allow_exec: bool = False) -> str:
    """The snippet to paste into ``client``'s MCP configuration."""
    args = ["mcp-server"]
    if store:
        args += ["--store", store]
    if allow_exec:
        args.append("--allow-exec")
    if client == "cursor":  # .cursor/mcp.json
        return json.dumps(
            {"mcpServers": {"crashlab": {"command": "crashlab", "args": args}}}, indent=2
        )
    if client == "claude":  # .mcp.json, or `claude mcp add`
        return json.dumps(
            {"mcpServers": {"crashlab": {"type": "stdio", "command": "crashlab", "args": args}}},
            indent=2,
        )
    if client == "codex":  # ~/.codex/config.toml
        arr = ", ".join(json.dumps(a) for a in args)
        return f'[mcp_servers.crashlab]\ncommand = "crashlab"\nargs = [{arr}]\n'
    raise ValueError(f"unknown client {client!r}: use one of {', '.join(CLIENTS)}")
