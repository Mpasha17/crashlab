"""``crashlab view``: a local, read-only web viewer for recorded runs.

A stdlib ``http.server.ThreadingHTTPServer`` (127.0.0.1 by default) serves one
self-contained HTML/JS page (no CDN, no new dependencies) and a small JSON API:

- ``GET /api/runs``: the rows of ``crashlab ls --json`` (newest first, all runs)
- ``GET /api/runs/<ref>`: one run: steps (inputs / outputs, tokens, cost, errors),
  checks, findings, the stored diagnosis (or the offline heuristic one, not saved),
  and guard interventions
- ``GET /api/diff?a=A&b=B``: the ``crashlab diff`` comparison of two runs

``export_html`` writes the same page as a static single file with the data embedded.
Run data is untrusted: the page escapes every value it renders, and embedded JSON has
``<`` escaped so it cannot close the script element.
"""

from __future__ import annotations

import json
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

from .compare import diff as diff_runs
from .diff_report import regressions
from .guard import interventions
from .models import Run, Step
from .pricing import run_cost, step_cost
from .store import RunNotFoundError, Store

__all__ = ["create_server", "export_html", "page_html", "run_detail", "run_rows"]

_LOOPBACK = {"127.0.0.1", "localhost", "::1"}
_REF = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
_DATA_TAG = '<script id="crashlab-data" type="application/json">__CRASHLAB_DATA__</script>'
_CSP = (
    "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
    "connect-src 'self'; img-src data:; base-uri 'none'; form-action 'none'"
)


def page_html(data: dict[str, Any] | None = None) -> str:
    """The viewer page. With ``data``, the JSON is embedded for a static export."""
    page = resources.files(__package__).joinpath("viewer_page.html").read_text("utf-8")
    if data is None:
        blob = "null"
    else:
        blob = json.dumps(data, ensure_ascii=False, default=str)
        # never let recorded text end the <script> element or start a comment / tag
        blob = blob.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
        blob = blob.replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
    return page.replace(_DATA_TAG, _DATA_TAG.replace("__CRASHLAB_DATA__", blob), 1)


def run_rows(store: Store) -> list[dict[str, Any]]:
    """The rows ``crashlab ls --json`` prints (all runs, newest first), without the
    duplicated full ``run_json`` blob."""
    rows = []
    for row in store.list_runs(limit=None):
        row = dict(row)
        row.pop("run_json", None)
        try:
            row["tags"] = json.loads(row.get("tags_json") or "[]")
        except (TypeError, ValueError):
            row["tags"] = []
        rows.append(row)
    return rows


def _dump(value: Any) -> Any:
    return json.loads(json.dumps(value, default=str))


def _step_tokens(step: Step) -> list[int] | None:
    a = step.attributes or {}
    i, o = a.get("gen_ai.usage.input_tokens"), a.get("gen_ai.usage.output_tokens")
    if i is None and o is None:
        return None
    return [int(i or 0), int(o or 0)]


def _step_cost(step: Step) -> float | None:
    if step.operation != "chat":
        return None
    cost = (step.attributes or {}).get("crashlab.usage.cost_usd")
    try:
        return float(cost) if cost is not None else step_cost(step)
    except Exception:  # pragma: no cover - pricing is best effort
        return None


def _step_io(step: Step) -> tuple[Any, Any]:
    """What ``crashlab show`` would call the step's input and output."""
    req, resp = step.request or {}, step.response
    if step.operation == "execute_tool":
        return req.get("args", req), (resp or {}).get("result") if resp else None
    if step.operation == "chat":
        inp: dict[str, Any] = {}
        if req.get("system"):
            inp["system"] = req["system"]
        inp["messages"] = req.get("messages", [])
        out: Any = None
        if resp:
            msgs = resp.get("messages") or []
            out = {
                "message": msgs[-1] if msgs else None,
                "tool_calls": resp.get("tool_calls") or [],
                "finish_reason": resp.get("finish_reason"),
            }
        return inp, out
    return req, resp


def _step_view(step: Step) -> dict[str, Any]:
    inp, out = _step_io(step)
    guard = [e for e in (step.attributes or {}).get("crashlab.guard") or [] if isinstance(e, dict)]
    return {
        "idx": step.idx,
        "operation": step.operation,
        "name": step.name,
        "agent": step.agent,
        "started_at": step.started_at.isoformat() if step.started_at else None,
        "duration_ms": step.duration_ms,
        "source": step.source,
        "tokens": _step_tokens(step),
        "cost_usd": _step_cost(step),
        "error": step.error.model_dump(mode="json") if step.error else None,
        "input": _dump(inp),
        "output": _dump(out),
        "guard": _dump(guard),
    }


def _diagnosis(store: Store, run: Run) -> tuple[Any, str | None]:
    if run.diagnosis is not None:
        return run.diagnosis.model_dump(mode="json"), "stored"
    try:
        from .diagnose.diagnoser import diagnose

        d = diagnose(run, heuristic=True, save=False, cache=False, store=store)
    except Exception:  # pragma: no cover - a diagnosis is optional in the viewer
        return None, None
    return (d.model_dump(mode="json"), "heuristic") if d is not None else (None, None)


def run_detail(store: Store, ref: str) -> dict[str, Any]:
    """Everything the viewer shows for one run (read-only; nothing is written)."""
    run = store.load_run(ref)
    diagnosis, source = _diagnosis(store, run)
    try:
        cost = run_cost(run)
    except Exception:  # pragma: no cover
        cost = None
    return {
        "run_id": run.run_id,
        "name": run.name,
        "entrypoint": run.entrypoint,
        "status": run.status,
        "outcome": run.outcome,
        "outcome_reason": run.outcome_reason,
        "started_at": run.started_at.isoformat() if run.started_at else None,
        "ended_at": run.ended_at.isoformat() if run.ended_at else None,
        "forked_from": run.forked_from,
        "fork_step": run.fork_step,
        "replay_of": run.replay_of,
        "patch_description": run.patch_description,
        "tags": list(run.tags),
        "input": _dump(run.input),
        "output": _dump(run.output),
        "error": run.error.model_dump(mode="json") if run.error else None,
        "usage": run.usage.model_dump(mode="json"),
        "cost_usd": cost,
        "checks": [c.model_dump(mode="json") for c in run.checks],
        "findings": [f.model_dump(mode="json") for f in run.findings],
        "diagnosis": diagnosis,
        "diagnosis_source": source,
        "guard": _dump(interventions(run)),
        "steps": [_step_view(s) for s in sorted(run.steps, key=lambda s: s.idx)],
    }


def _label(step: Step | None) -> str | None:
    return None if step is None else f"{step.operation} {step.name}"


def diff_detail(store: Store, a_ref: str, b_ref: str) -> dict[str, Any]:
    """The ``crashlab diff A B`` comparison, with a text diff per differing step."""
    a, b = store.load_run(a_ref), store.load_run(b_ref)
    d = diff_runs(a, b)
    base = d.to_dict()
    return {
        "a": {"run_id": a.run_id, "name": a.name, "outcome": a.outcome, "status": a.status},
        "b": {"run_id": b.run_id, "name": b.name, "outcome": b.outcome, "status": b.status},
        "relation": d.relation,
        "summary": d.summary(),
        "first_divergence": d.first_divergence,
        "usage": base["usage"],
        "checks": {k: v for k, v in base["checks"].items()},
        "findings": base["findings"],
        "regressions": regressions(d, a, b),
        "steps": [
            {
                "idx": s.idx,
                "status": s.status,
                "fields": list(s.fields),
                "a": _label(s.a),
                "b": _label(s.b),
                "detail": s.detail() if s.status != "same" else "",
            }
            for s in d.steps
        ],
    }


def export_html(store: Store, refs: list[str], path: str | Path) -> Path:
    """Write a static single-file report with ``refs`` (and the run list) embedded.
    Diffs between any two embedded runs are precomputed, so the file works offline."""
    runs = [store.load_run(r) for r in refs]
    details = {r.run_id: run_detail(store, r.run_id) for r in runs}
    diffs: dict[str, Any] = {}
    ids = list(details)
    for i, x in enumerate(ids):
        for y in ids[i + 1 :]:
            diffs[f"{x}/{y}"] = diff_detail(store, x, y)
    data = {
        "runs": run_rows(store),
        "details": details,
        "diffs": diffs,
        "initial": ids[0] if ids else None,
    }
    out = Path(path)
    if out.parent and not out.parent.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page_html(data), "utf-8")
    return out


class _Handler(BaseHTTPRequestHandler):
    store: Store
    allowed_hosts: set[str] | None = None  # None: any Host (non-loopback bind)
    server_version = "crashlab-view"
    sys_version = ""

    def log_message(self, fmt: str, *args: Any) -> None:  # noqa: A003
        return

    def _send(self, status: int, body: bytes, ctype: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", _CSP)
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, status: int, payload: Any) -> None:
        body = json.dumps(payload, ensure_ascii=False, default=str).encode("utf-8")
        self._send(status, body, "application/json; charset=utf-8")

    def _host_ok(self) -> bool:
        if self.allowed_hosts is None:
            return True
        host = (self.headers.get("Host") or "").strip().lower()
        if host.startswith("["):
            host = host[1:].split("]", 1)[0]
        else:
            host = host.rsplit(":", 1)[0] if ":" in host else host
        return host in self.allowed_hosts

    def do_HEAD(self) -> None:  # noqa: N802
        self.do_GET()

    def do_GET(self) -> None:  # noqa: N802
        if not self._host_ok():
            self._json(403, {"error": "unexpected Host header"})
            return
        try:
            self._route()
        except Exception as exc:  # pragma: no cover - unexpected bugs still answer JSON
            self._json(500, {"error": f"{type(exc).__name__}: {exc}"})

    def _route(self) -> None:
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        qs = parse_qs(parsed.query)
        if path in ("/", "/index.html"):
            self._send(200, page_html().encode("utf-8"), "text/html; charset=utf-8")
            return
        if path == "/api/runs":
            self._json(200, run_rows(self.store))
            return
        if path == "/api/diff":
            a = (qs.get("a") or [""])[0]
            b = (qs.get("b") or [""])[0]
            if not a or not b:
                self._json(400, {"error": "query parameters a and b (run ids) are required"})
                return
            try:
                self._json(200, diff_detail(self.store, a, b))
            except RunNotFoundError as exc:
                self._json(404, {"error": str(exc)})
            return
        if path.startswith("/api/runs/"):
            ref = path[len("/api/runs/") :]
            if not _REF.fullmatch(ref):
                self._json(404, {"error": f"no run matching {ref!r}"})
                return
            try:
                self._json(200, run_detail(self.store, ref))
            except RunNotFoundError as exc:
                self._json(404, {"error": str(exc)})
            return
        if path == "/favicon.ico":
            self._send(204, b"", "image/x-icon")
            return
        self._json(404, {"error": "not found"})


def create_server(store: Store, host: str = "127.0.0.1", port: int = 0) -> ThreadingHTTPServer:
    """A read-only HTTP server for the viewer. ``port=0`` picks a free port. When bound
    to loopback, requests whose Host header is not a loopback name are refused (DNS
    rebinding)."""

    class Handler(_Handler):
        pass

    Handler.store = store
    if host in _LOOPBACK:
        Handler.allowed_hosts = set(_LOOPBACK)
    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True
    return server
