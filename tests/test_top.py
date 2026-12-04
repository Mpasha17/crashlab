"""`crashlab top` / crashlab.top: snapshot math on synthetic stores, rendering, CLI."""

from __future__ import annotations

import json
import re
from datetime import datetime, timedelta, timezone

import pytest
from rich.console import Console
from typer.testing import CliRunner

from crashlab.cli import app
from crashlab.models import ErrorInfo, Finding, Run, Usage
from crashlab.store import Store
from crashlab.top import DashboardState, parse_window, render, snapshot
from tests.debug_fixtures import run_id, tool

runner = CliRunner()
ENV = {"COLUMNS": "200", "TERM": "xterm-256color", "NO_COLOR": "1"}
_ANSI = re.compile(r"\x1b\[[0-9;]*m")
NOW = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)


def _add(store, n, name="refund-bot", *, ago_s=60.0, dur_s=2.0, status="ok", outcome="pass",
         cost=0.01, tokens=100, findings=(), running=False, steps=3, now=None):  # fmt: skip
    started = (now or NOW) - timedelta(seconds=ago_s)
    run = Run(
        run_id=run_id(n), name=name, status="running" if running else status,
        outcome="unknown" if running else outcome, started_at=started,
        ended_at=None if running else started + timedelta(seconds=dur_s),
        findings=list(findings),
        usage=Usage(steps=steps, total_tokens=tokens, cost_usd=cost),
    )  # fmt: skip
    store.begin_run(run)
    if running:
        store.add_step(tool(run.run_id, 0, "get_order", {}, {"ok": 1}, at=started))
    else:
        store.end_run(run)
    return run


@pytest.fixture
def store(crashlab_dir):
    return Store()


def test_parse_window():
    assert parse_window("90s") == 90
    assert parse_window("15m") == 900
    assert parse_window("1h") == 3600
    assert parse_window("2d") == 172800
    assert parse_window(30) == 30
    for bad in ("", "abc", "0", "-5m", "nanh"):
        with pytest.raises(ValueError):
            parse_window(bad)


def test_empty_store_snapshot(store):
    st = snapshot(store, now=NOW, with_anomalies=False)
    assert st.active == [] and st.recent == []
    assert st.totals.runs == 0 and st.totals.pass_rate is None
    assert st.totals.p50_latency_s is None
    assert "no runs in progress" in _text(render(st))


def test_snapshot_math(store):
    # 4 finished runs in the last hour: 3 ok (1s, 2s, 3s), 1 failed (10s); 1 outside window
    _add(store, 1, ago_s=600, dur_s=1, cost=0.10, tokens=100)
    _add(store, 2, ago_s=500, dur_s=2, cost=0.20, tokens=200)
    _add(store, 3, ago_s=400, dur_s=3, cost=0.30, tokens=300)
    _add(store, 4, "search-bot", ago_s=300, dur_s=10, status="error", outcome="fail", cost=0.40,
         tokens=400)  # fmt: skip
    _add(store, 5, ago_s=7200, cost=9.0)  # too old
    st = snapshot(store, window="1h", now=NOW, with_anomalies=False)
    t = st.totals
    assert (t.runs, t.finished, t.failed, t.active) == (4, 4, 1, 0)
    assert t.pass_rate == 0.75
    assert t.cost_usd == pytest.approx(1.0)
    assert t.cost_per_hour == pytest.approx(1.0)
    assert t.tokens == 1000
    assert t.runs_per_min == pytest.approx(4 / 60, abs=1e-3)
    assert t.p50_latency_s == pytest.approx(2.5)  # median of 1, 2, 3, 10
    assert t.p95_latency_s == pytest.approx(3 + 7 * 0.85)
    assert st.top_failing == [{"name": "search-bot", "failed": 1, "runs": 1, "fail_rate": 1.0}]
    assert [r.run_id for r in st.recent][0] == run_id(4)  # newest first
    assert st.recent[0].failed and st.recent[0].elapsed_s == pytest.approx(10)


def test_window_scales_rates(store):
    _add(store, 1, ago_s=60, cost=1.0)
    st = snapshot(store, window="30m", now=NOW, with_anomalies=False)
    assert st.totals.cost_per_hour == pytest.approx(2.0)
    assert st.totals.runs_per_min == pytest.approx(1 / 30, abs=1e-3)


def test_name_filter(store):
    _add(store, 1, "a")
    _add(store, 2, "b")
    st = snapshot(store, now=NOW, name="b", with_anomalies=False)
    assert [r.name for r in st.recent] == ["b"]


def test_active_runs_have_last_step_and_old_running_included(store):
    _add(store, 1, ago_s=30, running=True)
    _add(store, 2, ago_s=99999, running=True)  # outside the window but still running
    st = snapshot(store, window="1h", now=NOW, with_anomalies=False)
    assert st.totals.active == 2 and st.totals.finished == 0
    assert st.totals.pass_rate is None
    by = {r.run_id: r for r in st.active}
    assert by[run_id(1)].active and by[run_id(1)].elapsed_s == pytest.approx(30)
    assert by[run_id(1)].last_step == "#0 tool get_order"
    assert st.recent == []
    assert "get_order" in _text(render(st))


def test_failing_step_marks_last_step(store):
    run = _add(store, 1, running=True)
    store.add_step(
        tool(run.run_id, 1, "pay", {}, error=ErrorInfo(type="Boom", message="x"), at=NOW)
    )
    st = snapshot(store, now=NOW, with_anomalies=False)
    assert st.active[0].last_step == "#1 tool pay !"


def test_findings_and_guard_counts(store):
    fs = [
        Finding(kind="guard.max_steps", severity="error", message="step limit"),
        Finding(kind="step_repetition", severity="warn", message="loop"),
    ]
    _add(store, 1, findings=fs)
    _add(store, 2, findings=[Finding(kind="guard.max_cost_usd", message="too much")])
    _add(store, 3)
    st = snapshot(store, now=NOW, with_anomalies=False)
    assert st.guard_violations == 2
    assert {f["kind"] for f in st.findings} == {
        "guard.max_steps", "step_repetition", "guard.max_cost_usd"
    }  # fmt: skip
    assert st.findings[0]["run_id"] == run_id(2)  # newest run first
    assert "step_repetition" in _text(render(st))


def test_anomaly_count_is_a_number_or_none(store):
    _add(store, 1)
    st = snapshot(store, now=NOW)
    assert st.anomaly_count == 0  # far fewer than 8 runs: nothing reported
    assert snapshot(store, now=NOW, with_anomalies=False).anomaly_count is None


def test_state_is_json_serialisable(store):
    _add(store, 1)
    d = snapshot(store, now=NOW, with_anomalies=False).to_dict()
    json.dumps(d)
    assert isinstance(snapshot(store, now=NOW), DashboardState)


def _text(renderable) -> str:
    c = Console(width=160, record=True, force_terminal=False, color_system=None)
    c.print(renderable)
    return c.export_text()


def test_render_layout(store):
    _add(store, 1, "refund-bot", status="error", outcome="fail")
    _add(store, 2, "refund-bot", running=True)
    out = _text(render(snapshot(store, now=NOW, with_anomalies=False)))
    needles = (
        "crashlab top", "active runs", "recent runs", "fleet", "p95 latency",
        "top failing agents", "latest findings", "refund-bot", "FAIL", "running",
    )  # fmt: skip
    for needle in needles:
        assert needle in out


def test_render_escapes_markup(store):
    _add(store, 1, "[red]evil[/]")
    assert "[red]evil[/]" in _text(render(snapshot(store, now=NOW, with_anomalies=False)))


def test_cli_once(store):
    real = datetime.now(timezone.utc)
    _add(store, 1, ago_s=30, status="error", outcome="fail", now=real)
    _add(store, 2, ago_s=10, running=True, now=real)
    r = runner.invoke(app, ["top", "--once"], env=ENV)
    assert r.exit_code == 0, r.output
    out = _ANSI.sub("", r.output)
    assert "active runs" in out and "refund-bot" in out and "FAIL" in out


def test_cli_json(store):
    real = datetime.now(timezone.utc)
    _add(store, 1, ago_s=30, now=real)
    _add(store, 2, "other", ago_s=20, now=real)
    r = runner.invoke(app, ["top", "--json", "--name", "other"], env=ENV)
    assert r.exit_code == 0, r.output
    data = json.loads(r.output)
    assert data["totals"]["runs"] == 1 and data["recent"][0]["name"] == "other"
    assert data["name"] == "other" and data["window_s"] == 3600.0


def test_cli_json_empty_store(crashlab_dir):
    r = runner.invoke(app, ["top", "--json"], env=ENV)
    assert r.exit_code == 0
    assert json.loads(r.output)["totals"]["runs"] == 0


def test_cli_bad_options(crashlab_dir):
    assert runner.invoke(app, ["top", "--once", "--window", "soon"], env=ENV).exit_code == 2
    assert runner.invoke(app, ["top", "--once", "--refresh", "0"], env=ENV).exit_code == 2


def test_cli_live_loop_stops_on_ctrl_c(store, monkeypatch):
    _add(store, 1)
    calls = []

    def fake_sleep(_s):
        calls.append(1)
        if len(calls) >= 2:
            raise KeyboardInterrupt

    monkeypatch.setattr("crashlab.cli_top.time.sleep", fake_sleep)
    r = runner.invoke(app, ["top", "--refresh", "0.1"], env=ENV)
    assert r.exit_code == 0, r.output
    assert len(calls) == 2


def test_help_mentions_dashboard():
    r = runner.invoke(app, ["top", "--help"], env=ENV)
    assert r.exit_code == 0
    out = " ".join(_ANSI.sub("", r.output).split())
    assert "Live terminal dashboard of agent runs" in out
    assert "--once" in out and "--json" in out and "--refresh" in out
