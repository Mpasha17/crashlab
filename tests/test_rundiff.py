"""crashlab.diff_runs: LCS-aligned run diff and ``crashlab diff --align lcs``."""

from __future__ import annotations

import json
import re

from typer.testing import CliRunner

import crashlab
from crashlab.cli import app
from crashlab.models import ErrorInfo
from crashlab.rundiff import diff_runs, text_diff
from crashlab.store import Store
from tests.debug_fixtures import chat, make_run, tool

runner = CliRunner()
_ANSI = re.compile(r"\x1b\[[0-9;]*m")


def _plain(text: str) -> str:
    return _ANSI.sub("", text)


def _base_steps(rid: str):
    return [
        chat(rid, 0, "Refund my order A17", tool_call=("lookup", {"order": "A17"})),
        tool(rid, 1, "lookup", {"order": "A17"}, {"total": 49}),
        chat(rid, 2, None, "Refunded 49."),
    ]


def _pair(steps_a, steps_b, **kw_b):
    store = Store()
    a = make_run(store, 1, steps=steps_a("r1"))
    b = make_run(store, 2, steps=steps_b("r2"), **kw_b)
    return store.load_run(a.run_id), store.load_run(b.run_id)


def test_identical_runs():
    a, b = _pair(_base_steps, _base_steps)
    d = diff_runs(a, b)
    assert [s.kind for s in d.steps] == ["same", "same", "same"]
    assert d.identical and d.first_divergence is None
    assert d.counts == {
        "same": 3, "changed": 0, "added": 0, "removed": 0, "a_steps": 3, "b_steps": 3,
    }  # fmt: skip
    assert d.summary().startswith("all 3 aligned steps are the same")


def test_inserted_step_does_not_shift_later_steps():
    def with_extra(rid):
        return [
            chat(rid, 0, "Refund my order A17", tool_call=("lookup", {"order": "A17"})),
            tool(rid, 1, "lookup", {"order": "A17"}, {"total": 49}),
            tool(rid, 2, "audit", {"order": "A17"}, "ok"),
            chat(rid, 3, None, "Refunded 49."),
        ]

    a, b = _pair(_base_steps, with_extra)
    d = crashlab.diff_runs(a.run_id, b.run_id)  # ids work too
    assert [s.kind for s in d.steps] == ["same", "same", "added", "same"]
    fd = d.first_divergence
    assert fd is not None and fd.kind == "added" and fd.b_idx == 2 and fd.a_idx is None
    assert d.counts["added"] == 1 and d.counts["same"] == 3
    # the reverse direction reports a removed step
    rev = diff_runs(b, a)
    assert [s.kind for s in rev.steps] == ["same", "same", "removed", "same"]
    assert rev.counts["removed"] == 1


def test_changed_tool_args_and_results():
    def changed(rid):
        return [
            chat(rid, 0, "Refund my order A17", tool_call=("lookup", {"order": "A17"})),
            tool(rid, 1, "lookup", {"order": "B99"}, {"total": 10}),
            chat(rid, 2, None, "Refunded 10."),
        ]

    a, b = _pair(_base_steps, changed)
    d = diff_runs(a, b)
    t = d.steps[1]
    assert t.kind == "changed" and t.changes == ["args", "result"]
    assert "B99" in t.diffs["args"] and "A17" in t.diffs["args"]
    assert "10" in t.diffs["result"]
    out = d.steps[2]
    assert out.kind == "changed" and "output" in out.changes
    assert "-Refunded 49." in out.diffs["output"] and "+Refunded 10." in out.diffs["output"]
    fd = d.first_divergence_dict()
    assert fd is not None and fd["a_idx"] == 1 and fd["b_idx"] == 1
    assert d.summary().startswith("first divergence at A step 1 / B step 1: execute_tool lookup")


def test_tool_error_and_run_status_changes():
    def failing(rid):
        return [
            chat(rid, 0, "Refund my order A17", tool_call=("lookup", {"order": "A17"})),
            tool(
                rid,
                1,
                "lookup",
                {"order": "A17"},
                error=ErrorInfo(type="TimeoutError", message="lookup timed out"),
            ),
        ]

    a, b = _pair(
        _base_steps, failing, status="error", outcome="fail",
        error=ErrorInfo(type="TimeoutError", message="lookup timed out"),
    )  # fmt: skip
    d = diff_runs(a, b)
    assert [s.kind for s in d.steps] == ["same", "changed", "removed"]
    assert "error" in d.steps[1].changes
    rc = d.run_changes
    assert rc["status"] == ["ok", "error"] and rc["status_changed"]
    assert rc["outcome_changed"] and rc["error_changed"]
    assert not d.identical
    js = d.to_dict()
    assert js["steps"][1]["error"]["b"]["type"] == "TimeoutError"
    json.dumps(js)


def test_model_swap_is_a_changed_chat_step():
    def other_model(rid):
        steps = _base_steps(rid)
        steps[2] = chat(rid, 2, None, "Refunded 49.", model="gpt-4o")
        return steps

    a, b = _pair(_base_steps, other_model)
    d = diff_runs(a, b)
    assert d.steps[2].kind == "changed" and "model" in d.steps[2].changes


def test_text_diff_is_truncated():
    a = "\n".join(f"line {i}" for i in range(200))
    b = "\n".join(f"LINE {i}" for i in range(200))
    out = text_diff(a, b)
    assert out.endswith("... (truncated)") and len(out.splitlines()) <= 26


def test_cli_align_lcs(tmp_path):
    def with_extra(rid):
        return [
            tool(rid, 0, "audit", {}, "ok"),
            *_base_steps(rid),
        ]

    store = Store()
    a = make_run(store, 1, steps=_base_steps("r1"))
    b = make_run(store, 2, steps=with_extra("r2"))
    res = runner.invoke(app, ["diff", a.run_id, b.run_id, "--align", "lcs"])
    assert res.exit_code == 0, res.output
    out = _plain(res.output)
    assert "aligned steps" in out and "added in B" in out
    assert "first divergence at B step 0" in out

    res = runner.invoke(app, ["diff", a.run_id, b.run_id, "--align", "lcs", "--json"])
    assert res.exit_code == 0, res.output
    data = json.loads(res.stdout)
    assert data["alignment"] == "lcs" and data["counts"]["added"] == 1
    assert data["first_divergence"]["kind"] == "added"

    html = tmp_path / "d.html"
    res = runner.invoke(app, ["diff", a.run_id, b.run_id, "--align", "lcs", "--html", str(html)])
    assert res.exit_code == 0, res.output
    page = html.read_text("utf-8")
    assert "LCS aligned" in page and "added in B" in page

    bad = runner.invoke(app, ["diff", a.run_id, b.run_id, "--align", "nope"])
    assert bad.exit_code == 2

    # default stays the index alignment
    res = runner.invoke(app, ["diff", a.run_id, b.run_id, "--json"])
    assert res.exit_code == 0 and "alignment" not in json.loads(res.stdout)
