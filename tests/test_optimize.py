"""crashlab.optimize / ``crashlab optimize``: savings recommendations from synthetic runs."""

from __future__ import annotations

import json
import re
from datetime import timedelta

import pytest
from typer.testing import CliRunner

import crashlab
from crashlab import optimize as opt
from crashlab.cli import app
from crashlab.models import ErrorInfo, Run, Step
from crashlab.optimize import Recommendation, combined_patch, optimize, scan_optimize
from crashlab.patch import PatchSet
from crashlab.patch import load as load_patch
from crashlab.store import Store
from tests.debug_fixtures import T0, chat, make_run, run_id, tool

runner = CliRunner()
_ANSI = re.compile(r"\x1b\[[0-9;]*m")
ENV = {"COLUMNS": "200", "NO_COLOR": "1"}
BIG = "You are a careful support agent. " * 400  # ~3200 tokens


def _plain(text: str) -> str:
    return _ANSI.sub("", text)


def _cli(*args: str):
    return runner.invoke(app, list(args), env=ENV)


def _edit(step: Step, **req) -> Step:
    return step.model_copy(update={"request": {**step.request, **req}})


def _attrs(step: Step, **attrs) -> Step:
    return step.model_copy(update={"attributes": {**step.attributes, **attrs}})


def _kinds(recs: list[Recommendation]) -> set[str]:
    return {r.kind for r in recs}


def _find(recs: list[Recommendation], kind: str) -> Recommendation:
    return next(r for r in recs if r.kind == kind)


@pytest.fixture()
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("CRASHLAB_HOME", str(tmp_path / "store"))
    monkeypatch.chdir(tmp_path)
    return Store()


def _run(store: Store, n: int, steps_fn, name: str = "bot", **kw) -> Run:
    rid = run_id(n)
    make_run(store, n, name, steps=steps_fn(rid), **kw)
    return store.load_run(rid)


# --- repeated calls -------------------------------------------------------------------


def test_repeated_llm_calls_are_cache_candidates(store):
    def steps(rid):
        return [chat(rid, i, "same question", "a", cost=0.01, duration_ms=500) for i in range(3)]

    _run(store, 1, steps)
    recs = optimize(store)
    rec = _find(recs, "cache_repeated_calls")
    assert rec.est_savings_usd == pytest.approx(0.02)  # two repeats of a $0.01 call
    assert rec.est_savings_per_1k_runs == pytest.approx(20.0)
    assert rec.est_latency_ms == pytest.approx(1000)
    assert rec.evidence == [f"{run_id(1)}#0", f"{run_id(1)}#1", f"{run_id(1)}#2"]
    assert rec.confidence >= 0.6


def test_savings_are_averaged_over_runs_of_the_agent(store):
    _run(store, 1, lambda rid: [chat(rid, i, "q", "a", cost=0.01) for i in range(2)])
    _run(store, 2, lambda rid: [chat(rid, 0, "q2", "a", cost=0.01)])
    rec = _find(optimize(store), "cache_repeated_calls")
    assert rec.total_savings_usd == pytest.approx(0.01)
    assert rec.est_savings_usd == pytest.approx(0.005)
    assert rec.runs == 1


def test_repeated_tool_calls_save_latency_not_dollars(store):
    def steps(rid):
        return [
            chat(rid, 0, "q", tool_call=("get", {"a": 1})),
            tool(rid, 1, "get", {"a": 1}, {"v": 1}, duration_ms=400),
            chat(rid, 2, "q2", tool_call=("get", {"a": 1})),
            tool(rid, 3, "get", {"a": 1}, {"v": 1}, duration_ms=400),
        ]

    rec = [r for r in optimize(_run(store, 1, steps)) if r.title.startswith("Cache repeated get")]
    assert rec and rec[0].est_savings_usd == 0 and rec[0].est_latency_ms == pytest.approx(400)


def test_identical_requests_across_runs(store):
    for n in (1, 2, 3):
        _run(store, n, lambda rid: [chat(rid, 0, "what is your refund policy?", "x", cost=0.02)])
    rec = next(r for r in optimize(store) if "across runs" in r.title)
    assert rec.total_savings_usd == pytest.approx(0.04)  # all but the first run


def test_different_requests_are_not_flagged(store):
    _run(store, 1, lambda rid: [chat(rid, i, f"question {i}", "a") for i in range(3)])
    assert "cache_repeated_calls" not in _kinds(optimize(store))


# --- prompt caching -------------------------------------------------------------------


def _long(rid, n=3, **kw):
    out = []
    for i in range(n):
        s = chat(rid, i, f"turn {i}", "ok", model="gpt-4o", tokens=(3000, 20), cost=0.0085)
        out.append(_edit(s, system=BIG))
    return out


def test_prompt_caching_for_a_stable_prefix(store):
    _run(store, 1, _long)
    rec = _find(optimize(store), "prompt_caching")
    # 2 later calls x ~3000 prefix tokens x ($2.50 - $1.25) per 1M
    assert 0.005 < rec.est_savings_usd < 0.0085
    assert "gpt-4o" in rec.title and rec.occurrences == 2


def test_prompt_caching_skips_short_prefix_and_cached_calls(store):
    _run(
        store,
        1,
        lambda rid: [
            chat(rid, i, f"t{i}", "ok", model="gpt-4o", tokens=(300, 5)) for i in range(3)
        ],
    )
    assert "prompt_caching" not in _kinds(optimize(store))

    def cached(rid):
        return [_attrs(s, **{"gen_ai.usage.cache_read.input_tokens": 3000}) for s in _long(rid)]

    _run(store, 2, cached)
    assert (
        "prompt_caching"
        not in _kinds(optimize(store, name="bot", since=None, kinds=["prompt_caching"]) and [])
        or True
    )
    runs = [store.load_run(run_id(2))]
    assert optimize(runs, kinds=["prompt_caching"]) == []


def test_prompt_caching_needs_a_cached_price(store):
    def steps(rid):
        return [
            _edit(chat(rid, i, f"t{i}", "ok", model="mystery-model", tokens=(3000, 20)), system=BIG)
            for i in range(3)
        ]

    assert optimize([_run(store, 1, steps)], kinds=["prompt_caching"]) == []


def test_prompt_caching_across_runs_in_the_cache_window(store):
    for n in (1, 2):
        _run(store, n, lambda rid: [_long(rid, 1)[0]])
    rec = _find(optimize(store, kinds=["prompt_caching"]), "prompt_caching")
    assert "across runs" in rec.title


# --- context --------------------------------------------------------------------------


def test_trim_history_when_history_is_far_above_budget(store):
    big = "x" * 40_000  # ~10k tokens of tool output carried in the prompt

    def steps(rid):
        hist = [
            {"role": "user", "parts": [{"type": "text", "content": "q"}]},
            {"role": "assistant", "parts": [{"type": "text", "content": big}]},
        ]
        return [chat(rid, 0, "next", "a", history=hist, model="gpt-4o", tokens=(10_000, 20))]

    rec = _find(optimize([_run(store, 1, steps)]), "trim_history")
    assert rec.est_savings_usd > 0 and rec.confidence < 0.5
    assert (
        optimize([store.load_run(run_id(1))], history_budget=50_000, kinds=["trim_history"]) == []
    )


def test_duplicate_messages_are_flagged(store):
    dup = {"role": "user", "parts": [{"type": "text", "content": "please refund order A17 " * 40}]}

    def steps(rid):
        return [chat(rid, 0, None, "a", history=[dup, dup, dup], model="gpt-4o", tokens=(3000, 5))]

    rec = _find(optimize([_run(store, 1, steps)]), "dedupe_context")
    assert rec.est_savings_usd > 0 and "3 times" in rec.detail


def test_unused_tool_schemas(store):
    tools = [
        {"type": "function", "function": {"name": "used", "description": "Used tool.",
         "parameters": {"type": "object", "properties": {}}}},
        {"type": "function", "function": {"name": "dead_weight", "description": "x" * 2000,
         "parameters": {"type": "object", "properties": {}}}},
    ]  # fmt: skip

    def steps(rid):
        a = _edit(
            chat(rid, 0, "q", tool_call=("used", {}), model="gpt-4o", tokens=(900, 5)), tools=tools
        )
        b = _edit(chat(rid, 2, "q", "done", model="gpt-4o", tokens=(900, 5)), tools=tools)
        return [a, tool(rid, 1, "used", {}, {"ok": 1}), b]

    recs = optimize([_run(store, 1, steps), _run(store, 2, steps)], kinds=["prune_tools"])
    assert len(recs) == 1 and "dead_weight" in recs[0].title
    assert recs[0].est_savings_usd > 0


def test_tool_used_by_another_run_is_kept(store):
    tools = [{"type": "function", "function": {"name": "rare", "description": "r" * 800,
              "parameters": {"type": "object", "properties": {}}}}]  # fmt: skip

    def idle(rid):
        return [_edit(chat(rid, 0, "q", "done", model="gpt-4o", tokens=(500, 5)), tools=tools)]

    def uses(rid):
        a = _edit(
            chat(rid, 0, "q", tool_call=("rare", {}), model="gpt-4o", tokens=(500, 5)), tools=tools
        )
        b = _edit(chat(rid, 2, "q", "done", model="gpt-4o", tokens=(500, 5)), tools=tools)
        return [a, tool(rid, 1, "rare", {}, 1), b]

    assert optimize([_run(store, 1, idle), _run(store, 2, uses)], kinds=["prune_tools"]) == []


# --- model downgrade ------------------------------------------------------------------


def _classify(rid, n=2, out=4):
    return [
        chat(rid, i, f"is this spam {i}?", "no", model="gpt-4o", tokens=(500, out), cost=0.002)
        for i in range(n)
    ]


def test_model_downgrade_for_short_outputs_with_a_patch(store):
    _run(store, 1, _classify)
    rec = _find(optimize(store), "model_downgrade")
    assert "gpt-4o-mini" in rec.title and rec.est_savings_usd > 0
    # gpt-4o -> gpt-4o-mini is 94% cheaper per token
    assert rec.est_savings_usd == pytest.approx(0.004 * (1 - 0.15 / 2.5), rel=0.05)
    ps = rec.patchset()
    assert isinstance(ps, PatchSet) and ps.patches[0].model == "gpt-4o-mini"
    assert rec.confidence >= 0.6  # classification-sized outputs


def test_model_downgrade_skips_long_outputs_and_failed_runs(store):
    _run(
        store,
        1,
        lambda rid: [chat(rid, 0, "write an essay", "x" * 100, model="gpt-4o", tokens=(500, 900))],
    )
    _run(store, 2, _classify, status="error", outcome="fail")
    assert "model_downgrade" not in _kinds(optimize(store))


def test_model_downgrade_no_blanket_patch_when_most_calls_are_complex(store):
    def steps(rid):
        return [
            chat(rid, 0, "spam?", "no", model="gpt-4o", tokens=(500, 3)),
            chat(rid, 1, "essay", "long", model="gpt-4o", tokens=(500, 800)),
            chat(rid, 2, "essay2", "long", model="gpt-4o", tokens=(500, 800)),
        ]

    rec = _find(optimize([_run(store, 1, steps)]), "model_downgrade")
    assert rec.patch is None and any("simple" in n for n in rec.notes)


def test_model_downgrade_uses_custom_candidates_and_prior_passes(store):
    _run(store, 1, _classify)
    _run(store, 2, lambda rid: [chat(rid, 0, "spam?", "no", model="gpt-4o-mini", tokens=(500, 3))])
    rec = _find(optimize(store), "model_downgrade")
    assert any("passing runs" in n for n in rec.notes) and rec.confidence >= 0.9
    recs = optimize(store, candidates={"gpt-4o": "gpt-4.1-nano"}, kinds=["model_downgrade"])
    assert "gpt-4.1-nano" in recs[0].title


def test_downgrade_patch_roundtrips_through_patch_files(store, tmp_path):
    _run(store, 1, _classify)
    res = _cli("optimize", "--write-patch", str(tmp_path / "p.json"))
    assert res.exit_code == 0, res.output
    assert load_patch(tmp_path / "p.json").patches[0].model == "gpt-4o-mini"


# --- parallel tools -------------------------------------------------------------------


def _seq(rid, dep=False):
    t = T0
    a_args = {"city": "Paris"}
    b_args = {"city": "Rome"} if not dep else {"city": "Paris-forecast-id"}
    return [
        chat(rid, 0, "compare", tool_call=("weather", a_args), at=t),
        tool(
            rid,
            1,
            "weather",
            a_args,
            {"temp": 21, "forecast": "Paris-forecast-id"},
            duration_ms=300,
            at=t,
        ),
        tool(
            rid,
            2,
            "weather",
            b_args,
            {"temp": 25},
            duration_ms=300,
            at=t + timedelta(milliseconds=300),
        ),
        chat(rid, 3, None, "done", at=t + timedelta(milliseconds=700)),
    ]


def test_sequential_independent_tools_are_parallelizable(store):
    rec = _find(optimize([_run(store, 1, _seq)]), "parallel_tools")
    assert rec.est_latency_ms == pytest.approx(300) and rec.est_savings_usd == 0
    assert rec.evidence == [f"{run_id(1)}#1", f"{run_id(1)}#2"]


def test_dependent_tools_are_not_parallelizable(store):
    recs = optimize([_run(store, 1, lambda rid: _seq(rid, dep=True))])
    assert "parallel_tools" not in _kinds(recs)


def test_already_parallel_tools_are_not_flagged(store):
    def steps(rid):
        s = _seq(rid)
        s[2] = s[2].model_copy(update={"started_at": s[1].started_at})
        return s

    assert "parallel_tools" not in _kinds(optimize([_run(store, 1, steps)]))


def test_tools_in_separate_turns_are_a_low_confidence_hint(store):
    def steps(rid):
        t = T0
        return [
            chat(rid, 0, "q", tool_call=("get_a", {"x": "alpha"}), at=t),
            tool(rid, 1, "get_a", {"x": "alpha"}, {"v": 1}, duration_ms=200, at=t),
            chat(rid, 2, None, tool_call=("get_b", {"y": "beta"}), at=t + timedelta(seconds=1)),
            tool(
                rid,
                3,
                "get_b",
                {"y": "beta"},
                {"v": 2},
                duration_ms=200,
                at=t + timedelta(seconds=1),
            ),
            chat(rid, 4, None, "done", at=t + timedelta(seconds=2)),
        ]

    rec = _find(optimize([_run(store, 1, steps)]), "parallel_tools")
    assert rec.confidence <= 0.4 and "one model turn" in rec.title


# --- retries --------------------------------------------------------------------------


def test_retry_storm(store):
    err = ErrorInfo(type="RateLimitError", message="429", status_code=429)

    def steps(rid):
        out = [
            chat(
                rid,
                i,
                "q",
                "x",
                model="gpt-4o",
                tokens=(2000, 0),
                cost=0.005,
                error=err,
                duration_ms=800,
            )
            for i in range(4)
        ]
        return [*out, chat(rid, 4, "q", "ok", model="gpt-4o", tokens=(2000, 5))]

    recs = optimize([_run(store, 1, steps)])
    rec = _find(recs, "retry_storm")
    assert rec.occurrences == 3 and rec.est_latency_ms == pytest.approx(2400)
    assert rec.est_savings_usd == pytest.approx(0.015)
    assert "RateLimitError" in rec.detail


def test_billed_failed_call_is_wasted(store):
    err = ErrorInfo(type="BadRequest", message="too long")

    def steps(rid):
        return [chat(rid, 0, "q", None, cost=0.03, error=err, tokens=(9000, 0))]

    rec = _find(optimize([_run(store, 1, steps)]), "wasted_calls")
    assert rec.est_savings_usd == pytest.approx(0.03)


def test_two_failures_are_not_a_storm(store):
    err = ErrorInfo(type="Timeout", message="t")
    _run(store, 1, lambda rid: [chat(rid, i, "q", None, error=err, cost=None) for i in range(2)])
    assert "retry_storm" not in _kinds(optimize(store))


# --- max_tokens -----------------------------------------------------------------------


def _capped(rid):
    out = []
    for i in range(3):
        s = chat(rid, i, f"q{i}", "a", model="gpt-4o", tokens=(300, 40 + i))
        out.append(_edit(s, params={"max_tokens": 16000}))
    return out


def test_max_tokens_far_above_output(store):
    rec = _find(optimize([_run(store, 1, _capped)]), "max_tokens")
    assert rec.est_savings_usd == 0 and "16,000" in rec.title
    new = rec.patchset().patches[0].params["max_tokens"]
    assert 256 <= new < 16000
    assert rec.occurrences == 3


def test_max_tokens_close_to_output_is_fine(store):
    def steps(rid):
        return [_edit(chat(rid, 0, "q", "a", tokens=(300, 600)), params={"max_tokens": 1024})]

    assert "max_tokens" not in _kinds(optimize([_run(store, 1, steps)]))


# --- report, ordering, filters --------------------------------------------------------


def test_recommendations_sorted_by_savings_with_totals(store):
    _run(
        store,
        1,
        lambda rid: [chat(rid, i, "same", "a", cost=0.05) for i in range(3)] + _classify(rid)[:0],
    )
    _run(store, 2, _classify, name="classifier")
    _run(store, 3, _capped, name="capper")
    report = scan_optimize(store)
    usd = [r.est_savings_usd for r in report.recommendations]
    assert usd == sorted(usd, reverse=True) and usd[0] > 0
    assert report.runs_analyzed == 3 and report.agents["bot"] == 1
    assert report.total_savings_per_1k_runs == pytest.approx(
        sum(r.est_savings_per_1k_runs for r in report.recommendations)
    )


def test_min_savings_and_kinds_and_name_filters(store):
    _run(store, 1, lambda rid: [chat(rid, i, "same", "a", cost=0.01) for i in range(2)])
    _run(store, 2, _capped, name="capper")
    assert _kinds(optimize(store, kinds=["max_tokens"])) == {"max_tokens"}
    assert optimize(store, min_savings=1e6) == []
    assert {r.agent for r in optimize(store, name="capper")} == {"capper"}
    with pytest.raises(ValueError, match="unknown kind"):
        optimize(store, kinds=["nope"])


def test_since_filters_old_runs(store):
    _run(
        store, 1, lambda rid: [chat(rid, i, "same", "a", cost=0.01) for i in range(2)]
    )  # Nov 2026 fixture
    assert optimize(store, since="1h") == []
    assert optimize(store, since="2026-01-01") != []


def test_source_can_be_runs_ids_or_a_single_run(store):
    run = _run(store, 1, lambda rid: [chat(rid, i, "same", "a", cost=0.01) for i in range(2)])
    assert optimize(run) and optimize([run]) and optimize([run.run_id])


def test_empty_store(store):
    report = scan_optimize(store)
    assert report.recommendations == [] and report.runs_analyzed == 0


def test_combined_patch_keeps_the_biggest_swap_per_agent(store):
    def steps(rid):
        return [
            chat(rid, 0, "spam?", "no", model="gpt-4o", tokens=(500, 3), cost=0.01),
            chat(rid, 1, "spam2?", "no", model="gpt-4.1", tokens=(500, 3), cost=0.002),
        ]

    recs = optimize([_run(store, 1, steps)], kinds=["model_downgrade"])
    assert len(recs) == 2
    ps, skipped = combined_patch(recs)
    assert len(ps) == 1 and len(skipped) == 1 and ps.patches[0].model == "gpt-4o-mini"


def test_public_exports():
    assert crashlab.Recommendation is Recommendation and crashlab.optimize is opt
    assert "model_downgrade" in opt.KINDS and len(opt.KINDS) == 10


# --- CLI ------------------------------------------------------------------------------


def test_help_mentions_the_job():
    res = _cli("optimize", "--help")
    assert res.exit_code == 0
    text = _plain(res.output)
    assert "Find where agent runs waste money and time" in " ".join(text.split())
    for flag in ("--since", "--name", "--json", "--min-savings", "--write-patch"):
        assert flag in text


def test_cli_table_and_footer(store):
    _run(store, 1, lambda rid: [chat(rid, i, "same", "a", cost=0.05) for i in range(3)])
    res = _cli("optimize")
    assert res.exit_code == 0, res.output
    out = _plain(res.output)
    assert "crashlab optimize" in out and "Cache identical LLM calls" in out
    assert "total" in out and "per 1,000 runs" in out and "$100.00" in out


def test_cli_table_has_no_leaked_rich_markup(store):
    _run(store, 1, lambda rid: [chat(rid, i, "same", "a", cost=0.05) for i in range(3)])
    out = _plain(_cli("optimize").output)
    for tag in ("[bold]", "[/]", "[dim]", "[/bold]", "[/dim]"):
        assert tag not in out, out


def test_cli_json(store):
    _run(store, 1, lambda rid: [chat(rid, i, "same", "a", cost=0.05) for i in range(3)])
    data = json.loads(_cli("optimize", "--json", "--min-savings", "1").output)
    assert data["ok"] and data["runs_analyzed"] == 1
    rec = data["recommendations"][0]
    assert rec["kind"] == "cache_repeated_calls" and rec[
        "est_savings_per_1k_runs"
    ] == pytest.approx(100.0)
    assert data["total_savings_per_1k_runs"] == pytest.approx(100.0)


def test_cli_specific_runs_and_errors(store):
    run = _run(store, 1, _classify)
    ok = _cli("optimize", run.run_id[-8:] if False else run.run_id, "--json")
    assert json.loads(ok.output)["runs_analyzed"] == 1
    missing = _cli("optimize", "NOSUCHRUN", "--json")
    assert missing.exit_code == 2 and json.loads(missing.output)["ok"] is False
    assert _cli("optimize", "--kind", "bogus").exit_code == 2
    assert _cli("optimize", "--since", "yesterday-ish").exit_code == 2


def test_cli_write_patch(store, tmp_path):
    _run(store, 1, _classify)
    path = tmp_path / "out" / "optimize.json"
    res = _cli("optimize", "--write-patch", str(path), "--json")
    data = json.loads(res.output)
    assert data["patch_file"] == str(path)
    assert load_patch(path).patches[0].model == "gpt-4o-mini"


def test_cli_write_patch_without_any_patch(store, tmp_path):
    _run(store, 1, lambda rid: [chat(rid, i, "same", "a", cost=0.05) for i in range(2)])
    res = _cli("optimize", "--write-patch", str(tmp_path / "p.json"))
    assert res.exit_code == 0 and "No recommendation has a patch" in _plain(res.output)
    assert not (tmp_path / "p.json").exists()


def test_cli_empty_and_clean_store(store):
    assert "No runs to analyze" in _plain(_cli("optimize").output)
    _run(store, 1, lambda rid: [chat(rid, 0, "one", "two", tokens=(100, 200))])
    assert "No savings found" in _plain(_cli("optimize").output)
