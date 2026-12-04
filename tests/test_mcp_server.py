"""``crashlab mcp-server``: crashlab as a Model Context Protocol server (stdio, JSON-RPC)."""

from __future__ import annotations

import io
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover
    import tomli as tomllib

from crashlab import mcp_server
from crashlab.cli import app
from crashlab.mcp_server import PROTOCOL_VERSION, Server, print_config, redact, render
from crashlab.models import ErrorInfo
from crashlab.store import Store
from tests.debug_fixtures import chat, make_run, run_id, tool

runner = CliRunner()
_ANSI = re.compile(r"\x1b\[[0-9;]*m")
FAKE_KEY = "sk-proj-" + "A1b2C3d4E5f6G7h8I9j0" * 3


def _plain(text: str) -> str:
    return _ANSI.sub("", text)


def seed(store: Store) -> None:
    for n in (1, 2, 3):
        make_run(store, n)
    err = ErrorInfo(type="ToolError", message="order service returned 503", is_tool_error=True)
    rid = run_id(4)
    steps = [
        chat(rid, 0, "Refund order A17", tool_call=("get_order", {"order_id": "A17"})),
        tool(rid, 1, "get_order", {"order_id": "A17"}, error=err),
        chat(rid, 2, None, "Done, refund issued."),
    ]
    make_run(store, 4, status="error", outcome="fail", error=err, steps=steps)


class Client:
    """Drive a Server through in-memory streams, one JSON-RPC message per line."""

    def __init__(self, **kw) -> None:
        self.server = Server(Store(), **kw)
        self.n = 0

    def raw(self, *lines: str) -> list[dict]:
        out = io.StringIO()
        self.server.serve(io.StringIO("".join(line + "\n" for line in lines)), out)
        return [json.loads(x) for x in out.getvalue().splitlines()]

    def call(self, method: str, params: dict | None = None) -> dict:
        self.n += 1
        msg = {"jsonrpc": "2.0", "id": self.n, "method": method}
        if params is not None:
            msg["params"] = params
        (reply,) = self.raw(json.dumps(msg))
        assert reply["id"] == self.n
        return reply

    def tool(self, tool_name: str, **args) -> dict:
        reply = self.call("tools/call", {"name": tool_name, "arguments": args})
        return reply["result"]

    def data(self, tool_name: str, **args):
        res = self.tool(tool_name, **args)
        assert res["isError"] is False, res
        return json.loads(res["content"][0]["text"])


@pytest.fixture
def client():
    seed(Store())
    c = Client()
    c.call("initialize", {"protocolVersion": PROTOCOL_VERSION, "capabilities": {},
                          "clientInfo": {"name": "t", "version": "1"}})  # fmt: skip
    return c


# --- protocol -----------------------------------------------------------------------------


def test_initialize_negotiates_version_and_capabilities(client):
    r = client.call("initialize", {"protocolVersion": "2024-11-05"})["result"]
    assert r["protocolVersion"] == "2024-11-05"
    assert r["serverInfo"]["name"] == "crashlab"
    assert "tools" in r["capabilities"] and "resources" in r["capabilities"]
    r = client.call("initialize", {"protocolVersion": "2099-01-01"})["result"]
    assert r["protocolVersion"] == PROTOCOL_VERSION
    assert (
        client.call("initialize", {"protocolVersion": PROTOCOL_VERSION})["result"][
            "protocolVersion"
        ]
        == PROTOCOL_VERSION
    )


def test_notifications_get_no_reply_and_ping_works(client):
    out = client.raw(
        json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
        json.dumps({"jsonrpc": "2.0", "method": "notifications/whatever", "params": {"x": 1}}),
        json.dumps({"jsonrpc": "2.0", "id": 9, "method": "ping"}),
    )
    assert out == [{"jsonrpc": "2.0", "id": 9, "result": {}}]
    assert client.server.initialized


def test_json_rpc_errors(client):
    (r,) = client.raw("{not json")
    assert r["error"]["code"] == -32700 and r["id"] is None
    (r,) = client.raw(json.dumps({"id": 1, "method": "ping"}))
    assert r["error"]["code"] == -32600
    (r,) = client.raw(json.dumps({"jsonrpc": "2.0", "id": 2, "method": "nope/nothing"}))
    assert r["error"]["code"] == -32601 and r["id"] == 2
    (r,) = client.raw(json.dumps({"jsonrpc": "2.0", "id": 3, "method": "ping", "params": [1]}))
    assert r["error"]["code"] == -32602
    (r,) = client.raw(json.dumps({"jsonrpc": "2.0", "id": True, "method": "ping"}))
    assert r["error"]["code"] == -32600
    assert client.raw("", "   ") == []


def test_batches_and_string_ids(client):
    batch = [
        {"jsonrpc": "2.0", "id": "a", "method": "ping"},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": "b", "method": "tools/list"},
    ]
    (r,) = client.raw(json.dumps(batch))
    assert [x["id"] for x in r] == ["a", "b"]
    (r,) = client.raw("[]")
    assert r["error"]["code"] == -32600


def test_tools_list_is_read_only_by_default(client):
    tools = client.call("tools/list")["result"]["tools"]
    names = {t["name"] for t in tools}
    assert {"list_runs", "show_run", "get_step", "diagnose_run", "check_run", "diff_runs",
            "triage", "search_runs", "fleet_stats", "anomalies",
            "suggest_fix"} <= names  # fmt: skip
    assert not names & {"verify_patch", "replay_run"}
    for t in tools:
        assert t["inputSchema"]["type"] == "object"
        assert t["description"]
        assert t["annotations"]["readOnlyHint"] is True
    exec_client = Client(allow_exec=True)
    names = {t["name"] for t in exec_client.call("tools/list")["result"]["tools"]}
    assert {"verify_patch", "replay_run"} <= names


def test_exec_tools_refused_without_allow_exec(client):
    res = client.tool("replay_run", run="last")
    assert res["isError"] is True
    assert "--allow-exec" in res["content"][0]["text"]
    res = client.tool("verify_patch", run="last")
    assert res["isError"] is True


# --- tools --------------------------------------------------------------------------------


def test_list_runs_filters(client):
    d = client.data("list_runs")
    assert d["count"] == 4
    assert client.data("list_runs", status="error")["count"] == 1
    assert client.data("list_runs", limit=2)["count"] == 2
    assert client.data("list_runs", name="no-such-agent")["count"] == 0
    assert client.data("list_runs", since="1h")["count"] == 0  # seeded in 2026-11
    assert client.data("list_runs", since="2020-01-01")["count"] == 4
    bad = client.tool("list_runs", since="yesterday-ish")
    assert bad["isError"] is True


def test_show_run_and_get_step(client):
    d = client.data("show_run", run=run_id(4))
    assert d["status"] == "error" and d["outcome"] == "fail"
    assert d["step_count"] == 3 and len(d["steps"]) == 3
    assert d["steps"][1]["error"]["type"] == "ToolError"
    assert client.data("show_run", run="last")["run_id"] == run_id(4)
    ambiguous = client.tool("show_run", run=run_id(4)[:-1])
    assert ambiguous["isError"] is True and "ambiguous" in ambiguous["content"][0]["text"]
    assert client.data("show_run", run=run_id(4), max_steps=1)["steps_omitted"] == 2
    step = client.data("get_step", run=run_id(4), index=1)
    assert step["name"] == "get_order" and step["error"]["message"].startswith("order service")
    assert "traceback" not in step["error"]
    missing = client.tool("get_step", run=run_id(4), index=99)
    assert missing["isError"] is True
    assert client.tool("get_step", run=run_id(4))["isError"] is True
    unknown = client.tool("show_run", run="ZZZZZZZZ")
    assert unknown["isError"] is True and "no run matching" in unknown["content"][0]["text"]


def test_diagnose_check_and_suggest_fix(client):
    d = client.data("diagnose_run", run=run_id(4))
    assert d["run_id"] == run_id(4) and d["model"] == "heuristic"  # no LLM
    assert d["failure"] is True
    c = client.data("check_run", run=run_id(4))
    assert c["run_id"] == run_id(4) and isinstance(c["findings"], list)
    s = client.data("suggest_fix", run=run_id(4))
    assert s["diagnosis"]["label"] == d["label"] and s["suggestion"]
    # nothing was written: the stored run has no diagnosis, no findings
    stored = Store().load_run(run_id(4))
    assert stored.diagnosis is None


def test_diff_runs(client):
    d = client.data("diff_runs", run_a=run_id(1), run_b=run_id(4))
    assert d["a"] == run_id(1) and d["b"] == run_id(4)
    assert client.tool("diff_runs", run_a=run_id(1))["isError"] is True  # no parent
    assert client.tool("diff_runs")["isError"] is True  # run_a missing


def test_triage_search_stats_anomalies(client):
    t = client.data("triage")
    assert t["scanned"] >= 1 and t["items"]
    s = client.data("search_runs", query="Refund", limit=10)
    assert s["matches"]
    assert client.data("search_runs", errors=True)["matches"][0]["run_id"] == run_id(4)
    st = client.data("fleet_stats")
    assert st["n"] == 4
    a = client.data("anomalies", min_runs=3)
    assert "anomalies" in a
    assert client.tool("anomalies", direction="sideways")["isError"] is True
    assert client.tool("anomalies", metric=5)["isError"] is True


def test_bad_arguments(client):
    res = client.tool("list_runs", bogus=1)
    assert res["isError"] is True and "bogus" in res["content"][0]["text"]
    assert client.tool("list_runs", limit="ten")["isError"] is True
    assert client.tool("list_runs", flagged="yes")["isError"] is True
    r = client.call("tools/call", {"name": "no_such_tool", "arguments": {}})
    assert r["error"]["code"] == -32602
    r = client.call("tools/call", {"arguments": {}})
    assert r["error"]["code"] == -32602


def test_structured_content_only_for_new_protocol(client):
    res = client.tool("list_runs")
    assert res["structuredContent"]["count"] == 4
    client.call("initialize", {"protocolVersion": "2024-11-05"})
    assert "structuredContent" not in client.tool("list_runs")


def test_empty_store_does_not_crash():
    c = Client()
    assert c.data("list_runs") == {"count": 0, "runs": []}
    assert c.tool("show_run")["isError"] is True
    assert c.data("fleet_stats")["n"] == 0
    assert c.call("resources/list")["result"]["resources"] == []


# --- resources ----------------------------------------------------------------------------


def test_resources(client):
    res = client.call("resources/list")["result"]["resources"]
    assert len(res) == 4
    assert all(r["uri"].startswith("crashlab://runs/") for r in res)
    tpl = client.call("resources/templates/list")["result"]["resourceTemplates"]
    assert {t["uriTemplate"] for t in tpl} == {
        "crashlab://runs/{id}",
        "crashlab://runs/{id}/steps/{n}",
    }
    uri = f"crashlab://runs/{run_id(4)}"
    c = client.call("resources/read", {"uri": uri})["result"]["contents"][0]
    assert c["uri"] == uri and c["mimeType"] == "application/json"
    assert json.loads(c["text"])["run_id"] == run_id(4)
    c = client.call("resources/read", {"uri": uri + "/steps/1"})["result"]["contents"][0]
    assert json.loads(c["text"])["name"] == "get_order"
    for bad in (uri + "/steps/99", "crashlab://runs/NOPE", "crashlab://other/x", uri + "/x/1"):
        r = client.call("resources/read", {"uri": bad})
        assert r["error"]["code"] == -32002, bad
    assert client.call("resources/read", {})["error"]["code"] == -32602


# --- redaction and truncation -------------------------------------------------------------


def test_redact_masks_secrets_everywhere():
    data = {
        "a": [f"key is {FAKE_KEY} ok"],
        "headers": {"Authorization": "Bearer abcdef1234567890xyz"},
    }
    out = json.dumps(redact(data))
    assert FAKE_KEY not in out
    assert "REDACTED" in out


def test_server_never_returns_raw_secrets(client, monkeypatch):
    run = Store().load_run(run_id(4))
    run.steps[1] = run.steps[1].model_copy(
        update={"error": ErrorInfo(type="E", message=f"auth failed for {FAKE_KEY}")}
    )
    run.error = ErrorInfo(type="E", message=f"auth failed for {FAKE_KEY}")
    monkeypatch.setattr(client.server, "load", lambda ref: run)
    for name, args in (("show_run", {}), ("get_step", {"index": 1}), ("diagnose_run", {}),
                       ("suggest_fix", {}), ("check_run", {})):  # fmt: skip
        text = client.tool(name, **args)["content"][0]["text"]
        assert FAKE_KEY not in text, name
    r = client.call("resources/read", {"uri": f"crashlab://runs/{run_id(4)}/steps/1"})
    assert FAKE_KEY not in json.dumps(r)


def test_render_truncates_to_the_cap():
    big = {"items": [{"text": "x" * 5000, "n": i} for i in range(300)], "keep": "me"}
    text, truncated = render(big, 20_000)
    assert truncated and len(text) <= 20_000
    assert json.loads(text)["keep"] == "me"
    small, truncated = render({"a": 1}, 20_000)
    assert not truncated and json.loads(small) == {"a": 1}
    text, truncated = render(["y" * 100_000], 5_000)
    assert truncated and len(text) <= 5_000
    json.loads(text)


def test_big_tool_result_is_capped(client):
    client.server.max_bytes = 3_000
    for n in range(10, 40):
        make_run(Store(), n, user="long input " * 400)
    res = client.tool("list_runs", limit=500)
    assert len(res["content"][0]["text"]) <= 3_000
    json.loads(res["content"][0]["text"])


def test_jsonable_handles_odd_values():
    from datetime import datetime, timezone

    out = mcp_server._jsonable(
        {"t": datetime(2026, 1, 1, tzinfo=timezone.utc), "s": {1}, "b": b"xx", "f": float("nan")}
    )
    json.dumps(out)
    assert out["f"] is None


# --- config snippets and CLI --------------------------------------------------------------


def test_print_config_snippets():
    cur = json.loads(print_config("cursor"))
    assert cur["mcpServers"]["crashlab"] == {"command": "crashlab", "args": ["mcp-server"]}
    cl = json.loads(print_config("claude", store="/tmp/s", allow_exec=True))
    assert cl["mcpServers"]["crashlab"]["args"] == [
        "mcp-server",
        "--store",
        "/tmp/s",
        "--allow-exec",
    ]
    cx = tomllib.loads(print_config("codex"))
    assert cx["mcp_servers"]["crashlab"]["args"] == ["mcp-server"]
    with pytest.raises(ValueError):
        print_config("emacs")


@pytest.mark.parametrize("client_name", ["cursor", "claude", "codex"])
def test_cli_print_config(client_name):
    r = runner.invoke(app, ["mcp-server", "--print-config", client_name])
    assert r.exit_code == 0, r.output
    assert "crashlab" in r.output and "mcp-server" in r.output


def test_cli_print_config_rejects_unknown_client():
    r = runner.invoke(app, ["mcp-server", "--print-config", "vim"])
    assert r.exit_code == 2


def test_cli_help():
    r = runner.invoke(app, ["mcp-server", "--help"], env={"COLUMNS": "200", "NO_COLOR": "1"})
    text = _plain(r.output)
    assert r.exit_code == 0
    assert "Model Context Protocol" in text
    for opt in ("--store", "--allow-exec", "--print-config"):
        assert opt in text
    top = _plain(runner.invoke(app, ["--help"], env={"COLUMNS": "200"}).output)
    assert "mcp-server" in top


# --- real subprocess over stdio -----------------------------------------------------------


def _finish(proc: subprocess.Popen) -> tuple[str, str]:
    proc.stdin.close()
    out, err = proc.stdout.read(), proc.stderr.read()
    proc.wait(timeout=20)
    return out, err


def _spawn(store: Path, *extra: str) -> subprocess.Popen:
    env = dict(os.environ)
    env["CRASHLAB_DIR"] = str(store)
    env["PYTHONIOENCODING"] = "utf-8"
    src = str(Path(mcp_server.__file__).resolve().parents[1])
    env["PYTHONPATH"] = src + os.pathsep + env.get("PYTHONPATH", "")
    return subprocess.Popen(
        [sys.executable, "-m", "crashlab", "mcp-server", *extra],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        env=env,
    )


def test_subprocess_stdio_end_to_end(crashlab_dir):
    seed(Store())
    proc = _spawn(crashlab_dir)
    try:

        def rpc(msg: dict | None = None, **kw) -> dict:
            msg = msg or kw
            proc.stdin.write(json.dumps(msg) + "\n")
            proc.stdin.flush()
            line = proc.stdout.readline()
            assert line, proc.stderr.read()
            return json.loads(line)

        init = rpc(jsonrpc="2.0", id=1, method="initialize",
                   params={"protocolVersion": PROTOCOL_VERSION, "capabilities": {}})  # fmt: skip
        assert init["result"]["protocolVersion"] == PROTOCOL_VERSION
        proc.stdin.write(
            json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n"
        )
        proc.stdin.flush()
        tools = rpc(jsonrpc="2.0", id=2, method="tools/list")["result"]["tools"]
        assert "diagnose_run" in {t["name"] for t in tools}
        res = rpc(jsonrpc="2.0", id=3, method="tools/call",
                  params={"name": "list_runs", "arguments": {"status": "error"}})  # fmt: skip
        data = json.loads(res["result"]["content"][0]["text"])
        assert data["count"] == 1 and data["runs"][0]["run_id"] == run_id(4)
        res = rpc(jsonrpc="2.0", id=4, method="resources/read",
                  params={"uri": f"crashlab://runs/{run_id(4)}"})  # fmt: skip
        assert json.loads(res["result"]["contents"][0]["text"])["status"] == "error"
        assert rpc(jsonrpc="2.0", id=5, method="ping")["result"] == {}
        proc.stdin.write("garbage\n")
        proc.stdin.flush()
        assert json.loads(proc.stdout.readline())["error"]["code"] == -32700
    finally:
        out, err = _finish(proc)
    assert proc.returncode == 0
    assert out == ""  # nothing but protocol replies ever reaches stdout
    assert "ready" in err and "read-only" in err  # logs go to stderr


def test_subprocess_allow_exec_lists_exec_tools(crashlab_dir):
    proc = _spawn(crashlab_dir, "--allow-exec", "--store", str(crashlab_dir))
    try:
        proc.stdin.write(json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}) + "\n")
        proc.stdin.flush()
        names = {t["name"] for t in json.loads(proc.stdout.readline())["result"]["tools"]}
    finally:
        _finish(proc)
    assert {"verify_patch", "replay_run"} <= names


def test_does_not_import_the_mcp_package():
    code = (
        "import sys; sys.modules['mcp'] = None; "
        "import crashlab.mcp_server as m; m.Server(None); print('ok')"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    assert out.stdout.strip() == "ok", out.stderr
