"""Cost / latency / token anomaly detection (crashlab.anomaly / crashlab anomalies)."""

from __future__ import annotations

import json
import re
from datetime import datetime, timedelta, timezone

import pytest
from typer.testing import CliRunner

import crashlab
from crashlab import anomaly
from crashlab.alerts import AlertEvent, CallbackSink
from crashlab.anomaly import (
    Anomaly,
    alert_events,
    detect_anomalies,
    scan_anomalies,
    send_alerts,
)
from crashlab.cli import app
from crashlab.models import ErrorInfo, Run, Usage
from crashlab.store import Store
from tests.debug_fixtures import T0, chat, run_id, tool

runner = CliRunner()
_ANSI = re.compile(r"\x1b\[[0-9;]*m")
ENV = {"COLUMNS": "220", "NO_COLOR": "1"}
SYS_A = "You are a refund assistant. Never refund twice."
SYS_B = "You are a terse refund assistant.\nAnswer in one line."


def _plain(text: str) -> str:
    return _ANSI.sub("", text)


def _cli(*args: str):
    return runner.invoke(app, list(args), env=ENV)


def jit(i: int) -> float:
    """Deterministic noise in [-0.1, 0.1]."""
    return ((i * 7) % 5 - 2) / 20


_n = [0]


def add(
    store: Store, *, agent="bot", cost=0.01, latency=2.0, tokens=1000, tool_calls=1,
    model="gpt-4o-mini", system=SYS_A, status="ok", step_ms=120.0, step_tokens=None,
    tool_ms=5.0, hours_ago=None, error_steps=0,
) -> Run:  # fmt: skip
    """One stored run with exactly these run-level numbers (usage is written verbatim)."""
    _n[0] += 1
    n = _n[0]
    rid = run_id(n)
    started = (
        datetime.now(timezone.utc) - timedelta(hours=hours_ago)
        if hours_ago is not None
        else T0 + timedelta(minutes=n)
    )
    per = step_tokens if step_tokens is not None else tokens // 2
    steps = []
    idx = 0
    for _ in range(tool_calls):
        steps.append(
            chat(rid, idx, "q", tool_call=("get", {"a": 1}), model=model, duration_ms=step_ms,
                 tokens=(per, 0), at=started)
        )  # fmt: skip
        steps.append(
            tool(rid, idx + 1, "get", {"a": 1}, {"ok": 1}, duration_ms=tool_ms, at=started)
        )
        idx += 2
    steps.append(
        chat(rid, idx, "q", "done", model=model, duration_ms=step_ms, tokens=(per, 0), at=started)
    )
    steps = [
        s.model_copy(update={"request": {**s.request, "system": system}}) if s.request else s
        for s in steps
    ]
    for i in range(error_steps):
        steps[i] = steps[i].model_copy(
            update={"error": ErrorInfo(type="Boom", message="x"), "response": None}
        )
    run = Run(
        run_id=rid, name=agent, status=status, outcome="pass" if status == "ok" else "fail",
        started_at=started, ended_at=started + timedelta(seconds=latency),
        usage=Usage(
            total_tokens=tokens, cost_usd=cost, wall_time_ms=latency * 1000, steps=len(steps),
            llm_calls=tool_calls + 1, tool_calls=tool_calls,
        ),
    )  # fmt: skip
    store.begin_run(run)
    for s in steps:
        store.add_step(s)
    store.end_run(run)
    return run


def fleet(store: Store, n: int = 20, **kw) -> list[Run]:
    """``n`` healthy runs with a little noise on cost, latency and tokens."""
    out = []
    for i in range(n):
        out.append(
            add(
                store,
                cost=0.01 * (1 + jit(i)),
                latency=2.0 * (1 + jit(i + 1)),
                tokens=int(1000 * (1 + jit(i + 2))),
                **kw,
            )
        )
    return out


def only(found: list[Anomaly], metric: str, kind: str | None = None) -> list[Anomaly]:
    return [a for a in found if a.metric == metric and (kind is None or a.kind == kind)]


# --- run outliers --------------------------------------------------------------------------


def test_a_stable_fleet_has_no_anomalies():
    store = Store()
    fleet(store, 30)
    assert detect_anomalies(store) == []


def test_empty_store_is_fine():
    report = scan_anomalies(Store())
    assert report.anomalies == [] and report.runs_scanned == 0


def test_cost_spike_is_found_with_a_full_record():
    store = Store()
    fleet(store, 20)
    bad = add(store, cost=0.5)
    found = detect_anomalies(store, metric="cost", shifts=False)
    assert [a.run_id for a in found] == [bad.run_id]
    a = found[0]
    assert (a.metric, a.kind, a.severity, a.agent) == ("cost", "outlier", "high", "bot")
    assert a.value == 0.5 and a.baseline == pytest.approx(0.01, rel=0.1)
    assert a.score > 7 and a.n_baseline == 21
    assert "$0.5000" in a.explanation and "typical $0.01" in a.explanation
    assert "bot" in a.explanation and a.started_at
    d = a.to_dict()
    assert json.loads(json.dumps(d))["run_id"] == bad.run_id


@pytest.mark.parametrize("method", ["mad", "zscore", "iqr"])
def test_every_method_finds_the_spike_and_ignores_noise(method):
    store = Store()
    fleet(store, 20)
    bad = add(store, latency=40.0)
    found = detect_anomalies(store, metric="latency", method=method, shifts=False)
    assert [a.run_id for a in found] == [bad.run_id]
    assert found[0].explanation.count(method) == 1


def test_zscore_is_not_masked_by_the_outlier_itself():
    """A plain z-score over 10 points can never pass 2.85; the baseline leaves the point out."""
    store = Store()
    fleet(store, 9)
    bad = add(store, cost=0.2)
    found = detect_anomalies(store, metric="cost", method="zscore", shifts=False)
    assert [a.run_id for a in found] == [bad.run_id]


@pytest.mark.parametrize(
    "metric,kwargs,fmt",
    [
        ("latency", {"latency": 30.0}, "30.00s"),
        ("tokens", {"tokens": 90_000, "step_tokens": 400}, "90,000"),
        ("steps", {"tool_calls": 25}, "step count 51"),
        ("tool_calls", {"tool_calls": 25}, "25"),
    ],
)
def test_each_run_metric_is_detected(metric, kwargs, fmt):
    store = Store()
    fleet(store, 20)
    bad = add(store, **kwargs)
    found = only(detect_anomalies(store, metric=metric, shifts=False), metric)
    assert [a.run_id for a in found] == [bad.run_id]
    assert fmt in found[0].explanation


def test_a_constant_fleet_still_flags_a_big_change_but_not_a_small_one():
    store = Store()
    for _ in range(15):
        add(store, cost=0.01, latency=2.0, tokens=1000, tool_calls=1)  # zero spread: MAD is 0
    small = add(store, tool_calls=2)  # 3 -> 5 steps
    assert detect_anomalies(store, metric="steps", shifts=False) == []
    big = add(store, tool_calls=12)
    found = detect_anomalies(store, metric="steps", shifts=False)
    assert [a.run_id for a in found] == [big.run_id] and small.run_id not in {
        a.run_id for a in found
    }


def test_small_relative_changes_are_not_anomalies():
    store = Store()
    for _ in range(15):
        add(store, cost=0.010)
    add(store, cost=0.0105)  # +5% over a perfectly flat fleet
    assert detect_anomalies(store, metric="cost", shifts=False) == []


def test_error_rate_flags_an_errored_run_in_a_clean_fleet():
    store = Store()
    fleet(store, 20)
    bad = add(store, status="error")
    found = only(detect_anomalies(store, metric="error_rate", shifts=False), "error_rate")
    assert [a.run_id for a in found] == [bad.run_id]
    assert found[0].value == 1.0 and "100%" in found[0].explanation


def test_error_rate_counts_failing_steps_of_a_run_that_survived():
    store = Store()
    fleet(store, 20)
    bad = add(store, error_steps=2, tool_calls=2)
    found = detect_anomalies(store, metric="error_rate", shifts=False)
    assert [a.run_id for a in found] == [bad.run_id]
    assert found[0].value == pytest.approx(2 / 5)


def test_common_errors_are_not_outliers():
    store = Store()
    for i in range(20):
        add(store, status="error" if i % 3 == 0 else "ok")
    assert detect_anomalies(store, metric="error_rate", shifts=False) == []


def test_direction_low_and_both():
    store = Store()
    fleet(store, 20)
    cheap = add(store, cost=0.00002)
    assert detect_anomalies(store, metric="cost", shifts=False) == []
    low = detect_anomalies(store, metric="cost", shifts=False, direction="low")
    assert [a.run_id for a in low] == [cheap.run_id] and low[0].score < 0
    both = detect_anomalies(store, metric="cost", shifts=False, direction="both")
    assert [a.run_id for a in both] == [cheap.run_id]


def test_threshold_controls_sensitivity():
    store = Store()
    fleet(store, 20)
    add(store, latency=3.0)  # 50% over typical: a mild outlier
    loose = detect_anomalies(store, metric="latency", shifts=False, threshold=2.0)
    strict = detect_anomalies(store, metric="latency", shifts=False, threshold=50.0)
    assert len(loose) == 1 and strict == []


def test_severity_scales_with_the_score_and_min_severity_filters():
    store = Store()
    fleet(store, 20)
    mild = add(store, cost=0.017)
    huge = add(store, cost=5.0)
    found = detect_anomalies(store, metric="cost", shifts=False, threshold=3.0)
    assert found[0].run_id == huge.run_id and found[0].severity == "high"  # worst first
    assert {a.run_id for a in found} == {huge.run_id, mild.run_id}
    assert found[0].score > found[1].score
    only_high = detect_anomalies(
        store, metric="cost", shifts=False, threshold=3.0, min_severity="high"
    )
    assert huge.run_id in {a.run_id for a in only_high}
    assert detect_anomalies(store, metric="cost", shifts=False, min_severity="high")


def test_severity_bands():
    assert [anomaly._severity(s, 3.5) for s in (3.5, 5.3, 7.0, -9.0)] == [
        "low", "medium", "high", "high"
    ]  # fmt: skip


def test_default_metrics_cover_everything():
    store = Store()
    fleet(store, 20)
    add(store, cost=0.6, latency=50.0, tokens=80_000, tool_calls=20, step_tokens=500)
    found = detect_anomalies(store, shifts=False)
    assert {"cost", "latency", "tokens", "steps", "tool_calls"} <= {
        a.metric for a in found if a.kind == "outlier"
    }
    assert all(a.severity in ("low", "medium", "high") for a in found)


# --- grouping ------------------------------------------------------------------------------


def test_agents_are_judged_against_their_own_peers():
    store = Store()
    for i in range(12):
        add(store, agent="cheap", cost=0.001 * (1 + jit(i)))
        add(store, agent="pricey", cost=0.5 * (1 + jit(i)))
    assert detect_anomalies(store, metric="cost", shifts=False) == []
    bad = add(store, agent="cheap", cost=0.05)
    found = detect_anomalies(store, metric="cost", shifts=False)
    assert [a.run_id for a in found] == [bad.run_id]


def test_models_with_enough_runs_get_their_own_baseline():
    store = Store()
    for i in range(20):
        add(store, model="gpt-4o-mini", cost=0.01 * (1 + jit(i)))
    for i in range(8):
        add(store, model="gpt-4o", cost=0.2 * (1 + jit(i)))
    assert detect_anomalies(store, metric="cost", shifts=False) == []
    # grouped by agent only, the expensive model's runs look like outliers
    coarse = detect_anomalies(store, metric="cost", shifts=False, group_by=("agent",))
    assert coarse and all(a.group == "bot" for a in coarse)
    report = scan_anomalies(store, metric="cost", shifts=False)
    pid = _pid(SYS_A)
    assert report.groups == {f"bot / gpt-4o-mini / {pid}": 20, f"bot / gpt-4o / {pid}": 8}


def _pid(text: str) -> str:
    from crashlab.prompts import prompt_id

    return prompt_id(text) or ""


def test_prompt_versions_are_their_own_groups():
    store = Store()
    for i in range(10):
        add(store, system=SYS_A, cost=0.01 * (1 + jit(i)))
        add(store, system=SYS_B, cost=0.002 * (1 + jit(i)))
    assert detect_anomalies(store, metric="cost", shifts=False) == []
    report = scan_anomalies(store, metric="cost", shifts=False)
    assert len(report.groups) == 2 and all(" / " in g for g in report.groups)


def test_a_rare_model_falls_back_to_the_agent_group():
    store = Store()
    fleet(store, 20)
    odd = add(store, model="rare-model", cost=0.5)  # alone: it is compared with the agent
    report = scan_anomalies(store, metric="cost", shifts=False)
    assert [a.run_id for a in report.anomalies] == [odd.run_id]
    assert report.anomalies[0].group == "bot"


def test_small_groups_are_skipped_and_reported():
    store = Store()
    for i in range(5):
        add(store, cost=0.01 * (1 + jit(i)))
    add(store, cost=9.0)
    report = scan_anomalies(store, metric="cost")
    assert report.anomalies == [] and report.runs_scanned == 6
    assert report.skipped_groups == {"bot": 6}
    assert detect_anomalies(store, metric="cost", min_runs=5, shifts=False)


def test_name_filter_and_window():
    store = Store()
    for i in range(15):
        add(store, agent="a", cost=0.01 * (1 + jit(i)))
        add(store, agent="b", cost=0.01 * (1 + jit(i)))
    report = scan_anomalies(store, name="a")
    assert report.runs_scanned == 15
    report = scan_anomalies(store, window=9)
    assert report.runs_scanned == 18  # 9 newest per agent


def test_window_keeps_only_the_newest_runs_for_the_baseline():
    store = Store()
    for i in range(20):
        add(store, cost=5.0 * (1 + jit(i)))  # an old, expensive era
    for i in range(12):
        add(store, cost=0.01 * (1 + jit(i)))
    bad = add(store, cost=0.5)
    found = detect_anomalies(store, metric="cost", window=13, shifts=False)
    assert [a.run_id for a in found] == [bad.run_id]
    # with the whole history the median is high and the new spike is unremarkable
    assert bad.run_id not in {
        a.run_id for a in detect_anomalies(store, metric="cost", window=100, shifts=False)
    }


def test_since_limits_what_is_reported_not_the_baseline():
    store = Store()
    old_bad = add(store, cost=0.9, hours_ago=100)
    for i in range(20):
        add(store, cost=0.01 * (1 + jit(i)), hours_ago=90 - i)
    new_bad = add(store, cost=0.8, hours_ago=1)
    everything = detect_anomalies(store, metric="cost", shifts=False)
    assert {a.run_id for a in everything} == {old_bad.run_id, new_bad.run_id}
    recent = detect_anomalies(store, metric="cost", shifts=False, since="1d")
    assert [a.run_id for a in recent] == [new_bad.run_id]
    assert detect_anomalies(
        store, metric="cost", shifts=False, since=datetime.now(timezone.utc) - timedelta(hours=2)
    )


# --- change points -------------------------------------------------------------------------


def test_cost_shift_is_one_finding_not_ten_outliers():
    store = Store()
    fleet(store, 40)
    recent = [add(store, cost=0.03 * (1 + jit(i))) for i in range(10)]
    found = detect_anomalies(store, metric="cost")
    assert len(found) == 1
    a = found[0]
    assert a.kind == "shift" and a.run_id == recent[-1].run_id
    assert a.value == pytest.approx(0.03, rel=0.1) and a.baseline == pytest.approx(0.01, rel=0.1)
    assert a.n_recent == 10 and a.n_baseline == 40
    assert "last 10 runs of bot" in a.explanation and "+2" in a.explanation
    assert a.severity in ("medium", "high")


def test_shift_needs_a_real_change():
    store = Store()
    fleet(store, 40)
    for i in range(10):
        add(store, cost=0.0102 * (1 + jit(i)))  # +2%
    assert detect_anomalies(store, metric="cost") == []


def test_shifts_can_be_turned_off_and_resized():
    store = Store()
    fleet(store, 40)
    for i in range(10):
        add(store, latency=6.0 * (1 + jit(i)))
    assert only(detect_anomalies(store, metric="latency", shifts=False), "latency", "shift") == []
    wide = detect_anomalies(store, metric="latency", shift_window=5)
    assert wide and wide[0].kind == "shift" and wide[0].n_recent == 5


def test_downward_shift_only_with_direction_low_or_both():
    store = Store()
    fleet(store, 40)
    for i in range(10):
        add(store, tokens=int(300 * (1 + jit(i))))
    assert detect_anomalies(store, metric="tokens") == []
    found = detect_anomalies(store, metric="tokens", direction="low")
    assert found and found[0].kind == "shift" and found[0].value < found[0].baseline


def test_error_rate_shift():
    store = Store()
    fleet(store, 40)
    for i in range(10):
        add(store, status="error" if i % 2 else "ok")
    found = [a for a in detect_anomalies(store, metric="error_rate") if a.kind == "shift"]
    assert len(found) == 1
    a = found[0]
    assert a.baseline == 0.0 and a.value == 0.5
    assert "0/40" in a.explanation and "5/10" in a.explanation


def test_shift_is_per_agent():
    store = Store()
    for i in range(30):
        add(store, agent="a", cost=0.01 * (1 + jit(i)))
        add(store, agent="b", cost=0.01 * (1 + jit(i)))
    for i in range(8):
        add(store, agent="b", cost=0.05 * (1 + jit(i)))
    found = detect_anomalies(store, metric="cost")
    assert found and {a.agent for a in found} == {"b"}
    assert found[0].kind == "shift"


def test_shift_respects_since():
    store = Store()
    for i in range(30):
        add(store, cost=0.01 * (1 + jit(i)), hours_ago=200 - i)
    for i in range(10):
        add(store, cost=0.05 * (1 + jit(i)), hours_ago=150 - i)
    assert detect_anomalies(store, metric="cost", shift_window=10)
    assert detect_anomalies(store, metric="cost", since="1d") == []


# --- per-step outliers ---------------------------------------------------------------------


def test_uniform_step_latency_is_not_an_outlier():
    store = Store()
    fleet(store, 15, step_ms=120.0, tool_calls=2)
    assert detect_anomalies(store, metric="step_latency", shifts=False) == []


def test_step_latency_outlier_names_the_step_and_model():
    store = Store()
    for i in range(15):
        add(store, step_ms=120.0 * (1 + jit(i)), tool_calls=2)
    _n[0] += 1
    rid = run_id(_n[0])
    started = T0 + timedelta(minutes=_n[0])
    steps = [
        chat(rid, 0, "q", tool_call=("get", {}), duration_ms=120.0, at=started),
        tool(rid, 1, "get", {}, {"ok": 1}, duration_ms=5.0, at=started),
        chat(rid, 2, "q", "done", duration_ms=30_000.0, at=started),
    ]
    run = Run(run_id=rid, name="bot", status="ok", started_at=started,
              ended_at=started + timedelta(seconds=2), usage=Usage(total_tokens=1000, cost_usd=0.01,
              wall_time_ms=2000.0))  # fmt: skip
    store.begin_run(run)
    for s in steps:
        store.add_step(s)
    store.end_run(run)
    found = detect_anomalies(store, metric="step_latency", shifts=False)
    assert [(a.run_id, a.step, a.kind) for a in found] == [(rid, 2, "step_outlier")]
    a = found[0]
    assert a.value == 30.0 and a.severity == "high"
    assert "step 2" in a.explanation and "gpt-4o-mini" in a.explanation
    assert a.group == "bot / gpt-4o-mini"


def test_step_tokens_outlier_and_worst_step_per_run():
    store = Store()
    for i in range(15):
        add(store, tool_calls=2, step_tokens=int(300 * (1 + jit(i))))
    bad = add(store, tool_calls=2, step_tokens=20_000)  # all three LLM calls are huge
    found = detect_anomalies(store, metric="step_tokens", shifts=False)
    assert [a.run_id for a in found] == [bad.run_id]  # one row for the run, the worst step
    assert found[0].kind == "step_outlier" and found[0].step in (0, 2, 4)


def test_slow_tool_calls_count_as_step_latency():
    store = Store()
    for i in range(15):
        add(store, tool_ms=5.0 * (1 + jit(i)), tool_calls=1)
    bad = add(store, tool_ms=9_000.0, tool_calls=1)
    found = detect_anomalies(store, metric="step_latency", shifts=False)
    assert [(a.run_id, a.step) for a in found] == [(bad.run_id, 1)]
    assert "tool get" in found[0].explanation


# --- arguments -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs,needle",
    [
        ({"method": "nope"}, "method"),
        ({"metric": "vibes"}, "unknown metric"),
        ({"metric": ["cost", "vibes"]}, "unknown metric"),
        ({"threshold": 0}, "threshold"),
        ({"window": 1}, "window"),
        ({"min_runs": 2}, "min_runs"),
        ({"shift_window": 2}, "shift_window"),
        ({"direction": "up"}, "direction"),
        ({"min_severity": "huge"}, "severity"),
        ({"group_by": ("planet",)}, "group_by"),
        ({"group_by": ()}, "group_by"),
        ({"since": "yesterday-ish"}, "--since"),
    ],
)
def test_bad_arguments_raise_value_error(kwargs, needle):
    with pytest.raises(ValueError, match=needle):
        detect_anomalies(Store(), **kwargs)


def test_metric_accepts_a_list_and_all():
    store = Store()
    fleet(store, 20)
    add(store, cost=0.9, latency=60.0)
    found = detect_anomalies(store, metric=["cost", "latency"], shifts=False)
    assert {a.metric for a in found} == {"cost", "latency"}
    assert detect_anomalies(store, metric="all", shifts=False)


def test_public_exports():
    assert crashlab.detect_anomalies is detect_anomalies and crashlab.Anomaly is Anomaly
    assert set(anomaly.METRICS) >= {
        "cost",
        "latency",
        "tokens",
        "steps",
        "tool_calls",
        "error_rate",
    }


# --- alerts --------------------------------------------------------------------------------


def test_anomalies_become_alert_events():
    store = Store()
    fleet(store, 20)
    bad = add(store, cost=0.5)
    found = detect_anomalies(store, metric="cost", shifts=False)
    [event] = alert_events(found)
    assert isinstance(event, AlertEvent)
    assert (event.kind, event.run_id, event.agent_name) == ("anomaly", bad.run_id, "bot")
    assert event.severity == "critical" and event.cost_usd == 0.5
    assert "outlier" in event.message and "$0.5000" in event.message


def test_send_alerts_reaches_sinks_and_survives_a_broken_one():
    store = Store()
    fleet(store, 20)
    add(store, latency=45.0)
    found = detect_anomalies(store, metric="latency", shifts=False)
    got: list[AlertEvent] = []

    def boom(_event):
        raise RuntimeError("down")

    n = send_alerts(found, [CallbackSink(boom), CallbackSink(got.append)])
    assert n == 1 and len(got) == 1 and got[0].latency_ms == 45_000.0
    assert send_alerts([], [CallbackSink(got.append)]) == 0


# --- CLI -----------------------------------------------------------------------------------


def test_cli_help_is_registered_and_readable():
    out = _plain(_cli("anomalies", "--help").output)
    assert "unusually expensive, slow, large or failing runs" in " ".join(out.split())
    for flag in ("--metric", "--since", "--json", "--fail-on", "--webhook", "--method"):
        assert flag in out
    assert "anomalies" in _plain(_cli("--help").output)


def test_cli_empty_store_and_clean_fleet():
    res = _cli("anomalies")
    assert res.exit_code == 0 and "No runs" in _plain(res.output)
    fleet(Store(), 20)
    res = _cli("anomalies", "--fail-on", "low")
    assert res.exit_code == 0 and "No anomalies in 20 runs" in _plain(res.output)


def test_cli_too_few_runs_explains_itself():
    fleet(Store(), 4)
    res = _cli("anomalies")
    assert res.exit_code == 0 and "enough runs" in " ".join(_plain(res.output).split())


def test_cli_table_lists_the_anomaly():
    store = Store()
    fleet(store, 20)
    bad = add(store, cost=0.5)
    res = _cli("anomalies", "--metric", "cost", "--no-shifts")
    out = _plain(res.output)
    assert res.exit_code == 0
    assert "crashlab anomalies" in out and bad.run_id in out and "$0.5000" in out
    assert "1 anomalies: 1 high, 0 medium, 0 low, across 21 runs" in out


def test_cli_json_report():
    store = Store()
    fleet(store, 20)
    bad = add(store, cost=0.5)
    res = _cli("anomalies", "--json", "-m", "cost", "--no-shifts")
    data = json.loads(res.output)
    assert res.exit_code == 0 and data["ok"] is True and data["count"] == 1
    assert data["method"] == "mad" and data["runs_scanned"] == 21
    a = data["anomalies"][0]
    assert a["run_id"] == bad.run_id and a["metric"] == "cost" and a["severity"] == "high"
    assert {"value", "baseline", "score", "explanation", "kind"} <= set(a)


def test_cli_fail_on_threshold_of_severity():
    store = Store()
    fleet(store, 20)
    add(store, cost=0.5)
    base = ["anomalies", "-m", "cost", "--no-shifts"]
    assert _cli(*base, "--fail-on", "high").exit_code == 1
    assert _cli(*base, "--fail-on", "low").exit_code == 1
    assert _cli(*base).exit_code == 0
    data = json.loads(_cli(*base, "--fail-on", "high", "--json").output)
    assert data["ok"] is False
    # a cutoff nothing reaches passes
    assert _cli(*base, "--fail-on", "high", "--threshold", "1e9").exit_code == 0


def test_cli_options_filter_and_validate():
    store = Store()
    fleet(store, 20)
    add(store, cost=0.5, latency=60.0)
    both = json.loads(_cli("anomalies", "--json", "--no-shifts").output)
    assert {"cost", "latency"} <= {a["metric"] for a in both["anomalies"]}
    one = json.loads(_cli("anomalies", "--json", "-m", "latency", "--no-shifts").output)
    assert {a["metric"] for a in one["anomalies"]} == {"latency"}
    assert json.loads(_cli("anomalies", "--json", "--name", "ghost").output)["count"] == 0
    limited = _plain(_cli("anomalies", "-n", "1", "--no-shifts").output)
    assert "(showing 1)" in limited
    bad_args = [
        ["--metric", "vibes"],
        ["--method", "nope"],
        ["--fail-on", "huge"],
        ["--since", "someday"],
        ["--webhook-format", "xml"],
        ["--window", "1"],
    ]
    for args in bad_args:
        res = _cli("anomalies", *args)
        assert res.exit_code == 2, args
    bad = json.loads(_cli("anomalies", "--json", "--metric", "vibes").output)
    assert bad["ok"] is False and "unknown metric" in bad["error"]


def test_cli_since_and_method():
    store = Store()
    old = add(store, cost=0.9, hours_ago=100)
    for i in range(20):
        add(store, cost=0.01 * (1 + jit(i)), hours_ago=90 - i)
    data = json.loads(_cli("anomalies", "--json", "-m", "cost", "--no-shifts").output)
    assert [a["run_id"] for a in data["anomalies"]] == [old.run_id]
    data = json.loads(_cli("anomalies", "--json", "-m", "cost", "--since", "1d").output)
    assert data["count"] == 0
    data = json.loads(
        _cli("anomalies", "--json", "-m", "cost", "--no-shifts", "--method", "iqr").output
    )
    assert data["method"] == "iqr" and data["threshold"] == 1.5 and data["count"] == 1


def test_cli_webhook_gets_one_event_per_anomaly(monkeypatch):
    from crashlab import alerts

    sent: list[tuple[str, str, dict]] = []

    def emit(self, event):
        sent.append((self.url, self.format, self.payload(event)))

    monkeypatch.setattr(alerts.WebhookSink, "emit", emit)
    store = Store()
    fleet(store, 20)
    bad = add(store, cost=0.5)
    res = _cli("anomalies", "-m", "cost", "--no-shifts", "--webhook", "https://example.test/h",
               "--webhook-format", "slack")  # fmt: skip
    assert res.exit_code == 0
    [(url, fmt, payload)] = sent
    assert url == "https://example.test/h" and fmt == "slack"
    assert "[crashlab] bot:" in payload["text"] and "$0.5000" in payload["text"]
    # nothing found, nothing sent
    sent.clear()
    store2 = Store()
    assert store2.load_run(bad.run_id)
    _cli("anomalies", "-m", "cost", "--no-shifts", "--threshold", "1e9",
         "--webhook", "https://example.test/h")  # fmt: skip
    assert sent == []


def test_cli_webhook_failure_does_not_break_the_command():
    store = Store()
    fleet(store, 20)
    add(store, cost=0.5)
    res = _cli("anomalies", "-m", "cost", "--no-shifts", "--webhook", "http://127.0.0.1:9/x")
    assert res.exit_code == 0


def test_importing_anomaly_pulls_in_no_optional_sdk():
    import subprocess
    import sys

    code = (
        "import sys, crashlab.anomaly, crashlab.cli_anomaly;"
        "bad=[m for m in ('openai','anthropic','litellm','google.genai') if m in sys.modules];"
        "print(bad)"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.stdout.strip() == "[]", out.stderr
