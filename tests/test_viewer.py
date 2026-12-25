"""`crashlab view`: local viewer server, JSON endpoints, static export and escaping."""

from __future__ import annotations

import json
import re
import threading
import urllib.error
import urllib.request
from contextlib import contextmanager

from typer.testing import CliRunner

from crashlab import viewer
from crashlab.cli import app
from crashlab.models import CheckResult, Finding
from crashlab.store import Store
from tests.debug_fixtures import make_run

runner = CliRunner()
XSS = "</script><script>alert(1)</script><img src=x onerror=alert(2)>"


@contextmanager
def _server(store: Store, host: str = "127.0.0.1"):
    httpd = viewer.create_server(store, host=host, port=0)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{httpd.server_address[1]}"
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=5)


def _get(url: str, headers: dict[str, str] | None = None):
    req = urllib.request.Request(url, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, resp.headers, resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.headers, exc.read()


def _seed(store: Store):
    a = make_run(store, 1, outcome="pass")
    b = make_run(
        store,
        2,
        name=XSS,
        outcome="fail",
        user=XSS,
        findings=[Finding(kind="x", severity="error", step=0, message=XSS)],
        checks=[CheckResult(name="safe", status="fail", message=XSS)],
    )
    return a, b


def test_server_endpoints(crashlab_dir):
    store = Store()
    a, b = _seed(store)
    with _server(store) as base:
        status, headers, body = _get(base + "/")
        assert status == 200 and "text/html" in headers.get("Content-Type", "")
        assert "default-src 'none'" in headers.get("Content-Security-Policy", "")
        html = body.decode()
        assert "crashlab view" in html and "cdn" not in html.lower()
        assert "<script src" not in html and 'href="http' not in html

        status, _, body = _get(base + "/api/runs")
        rows = json.loads(body)
        assert status == 200 and isinstance(rows, list)
        assert {r["run_id"] for r in rows} == {a.run_id, b.run_id}
        assert "run_json" not in rows[0] and "flag_count" in rows[0]

        status, _, body = _get(base + "/api/runs/" + b.run_id)
        d = json.loads(body)
        assert status == 200, body
        assert d["run_id"] == b.run_id
        assert d["name"] == XSS and d["findings"][0]["message"] == XSS
        ops = [s["operation"] for s in d["steps"]]
        assert "chat" in ops and "execute_tool" in ops
        tool = next(s for s in d["steps"] if s["operation"] == "execute_tool")
        assert tool["input"] == {"order_id": "A17"} and "output" in tool
        assert d["diagnosis"] is not None and d["guard"] == []
        # read-only: the heuristic diagnosis is not saved
        assert store.load_run(b.run_id).diagnosis is None

        status, _, body = _get(base + f"/api/diff?a={a.run_id}&b={b.run_id}")
        x = json.loads(body)
        assert status == 200 and x["a"]["run_id"] == a.run_id and x["steps"]
        assert "summary" in x

        assert _get(base + "/api/diff?a=" + a.run_id)[0] == 400
        assert _get(base + "/api/runs/NOPE")[0] == 404
        assert _get(base + "/api/runs/..%2Fetc")[0] == 404
        assert _get(base + "/nope")[0] == 404
        # DNS rebinding: a foreign Host header is refused on a loopback bind
        assert _get(base + "/api/runs", {"Host": "evil.example"})[0] == 403


def test_page_escapes_in_js():
    page = viewer.page_html()
    assert "const esc = " in page
    # every innerHTML assignment is built from escaped values: no raw run field is concatenated
    for m in re.finditer(r"\$\{([^}]*)\}", page):
        raise AssertionError(f"unexpected template literal: {m.group(0)}")


def _embedded(html: str) -> dict:
    m = re.search(r'<script id="crashlab-data" type="application/json">(.*?)</script>', html, re.S)
    assert m
    return json.loads(m.group(1))


def test_export_static_report_escapes_run_content(crashlab_dir, tmp_path):
    store = Store()
    a, b = _seed(store)
    out = tmp_path / "report.html"
    res = runner.invoke(app, ["view", "--export", str(out), b.run_id, "--with", a.run_id])
    assert res.exit_code == 0, res.output
    html = out.read_text("utf-8")
    assert XSS not in html
    assert "</script><script>alert(1)" not in html
    assert html.count("<script") == 2  # data block + the viewer's own script
    data = _embedded(html)
    assert data["initial"] == b.run_id
    assert data["details"][b.run_id]["name"] == XSS
    assert f"{b.run_id}/{a.run_id}" in data["diffs"]
    assert {r["run_id"] for r in data["runs"]} == {a.run_id, b.run_id}


def test_export_defaults_to_last_and_errors(crashlab_dir, tmp_path):
    store = Store()
    _seed(store)
    out = tmp_path / "last.html"
    assert runner.invoke(app, ["view", "--export", str(out)]).exit_code == 0
    assert _embedded(out.read_text("utf-8"))["initial"] == store.resolve_run_id("last")
    assert runner.invoke(app, ["view", "--export", str(out), "NOPE"]).exit_code == 2
    assert runner.invoke(app, ["view", "--with", "last"]).exit_code == 2
    assert runner.invoke(app, ["view", "NOPE", "--no-open"]).exit_code == 2
    assert runner.invoke(app, ["view", "--port", "-1", "--no-open"]).exit_code == 2
    assert runner.invoke(app, ["view", "--help"]).exit_code == 0


def test_guard_interventions_are_listed(crashlab_dir):
    store = Store()
    run = make_run(store, 3)
    path = store.cassette_path(run.run_id)
    lines = [json.loads(x) for x in path.read_text("utf-8").splitlines() if x.strip()]
    step = next(x for x in lines if x.get("seq") == 1)
    step.setdefault("attributes", {})["crashlab.guard"] = [
        {"policy": "tool_denylist", "action": "blocked", "detail": {"tool": XSS}}
    ]
    path.write_text("".join(json.dumps(x) + "\n" for x in lines), "utf-8")
    d = viewer.run_detail(store, run.run_id)
    assert d["guard"][0]["policy"] == "tool_denylist" and d["guard"][0]["step"] == 1
    assert d["steps"][1]["guard"][0]["action"] == "blocked"
