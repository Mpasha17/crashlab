# ruff: noqa: E501
"""Tool contracts (infer / check / contracts.* detectors) and crashlab.mock_tools."""

from __future__ import annotations

import asyncio
import json
import re
import time
from typing import Any

import pytest
from typer.testing import CliRunner

import crashlab
from crashlab import contracts as ct
from crashlab.checks import ChecksConfig, evaluate, resolve_config
from crashlab.checks.detectors import KINDS
from crashlab.cli import app
from crashlab.faults import FAULT_ATTR
from crashlab.mocking import MOCK_ATTR, Responses, UnmockedToolError
from crashlab.models import Run, Step
from crashlab.replay.rebuild import rebuild_exception  # noqa: F401 - used by mock from_run errors
from crashlab.store import Store

runner = CliRunner()
_ANSI = re.compile(r"\x1b\[[0-9;]*m")


def _plain(text: str) -> str:
    return _ANSI.sub("", text)


# --- tools and agents under test ----------------------------------------------------------

REAL_CALLS: list[str] = []


@crashlab.tool()
def get_order(order_id: str) -> dict:
    REAL_CALLS.append(order_id)
    return {"id": order_id, "total": 40.5, "items": [{"sku": "A", "qty": 1}], "note": None}


@crashlab.tool(side_effects=True)
def refund(order_id: str, amount: float) -> dict:
    return {"ok": True, "refund_id": f"R-{order_id}"}


@crashlab.tool()
async def aget_order(order_id: str) -> dict:
    return {"id": order_id, "total": 1}


@crashlab.agent(name="shop-bot")
def shop_agent(order_id: str = "A17") -> dict:
    order = get_order(order_id)
    return refund(order_id, order.get("total", 0.0))


@crashlab.agent(name="async-bot")
async def async_agent(order_id: str = "A17") -> dict:
    return await aget_order(order_id)


@pytest.fixture(autouse=True)
def _clean():
    REAL_CALLS.clear()
    yield
    REAL_CALLS.clear()


def _record_runs(n: int = 3) -> None:
    for i in range(n):
        shop_agent(f"A{i}")


def _tool_step(idx: int, name: str, args: dict, result: Any, *, ms: float = 5.0, error=None,
               source: str = "live", mock: bool = False) -> Step:  # fmt: skip
    attrs: dict[str, Any] = {"gen_ai.tool.name": name}
    if mock:
        attrs[MOCK_ATTR] = True
    return Step(
        run_id="R1", idx=idx, span_id=f"s{idx}", operation="execute_tool", name=name,
        attributes=attrs, request={"args": args}, response=None if error else {"result": result},
        error=error, request_hash=f"h{idx}", duration_ms=ms, source=source,
    )  # fmt: skip


def _run(*steps: Step) -> Run:
    return Run(run_id="R1", name="t", steps=list(steps))


def _book(*, results=None, ms=(10, 12, 11, 13)) -> ct.Contracts:
    runs = [
        _run(
            _tool_step(
                0,
                "get_order",
                {"order_id": f"A{i}"},
                {"id": f"A{i}", "total": 10.0 + i, "items": [{"sku": "A"}]},
                ms=m,
            )
        )
        for i, m in enumerate(ms)
    ]
    return ct.contracts_from_runs(runs)


# --- schema inference ---------------------------------------------------------------------


def test_schema_of_and_merge():
    s = ct.infer_schema([{"a": 1, "b": "x"}, {"a": 2.5, "c": None}])
    assert s["type"] == "object"
    assert s["properties"]["a"]["type"] == "number"  # 1 and 2.5
    assert s["required"] == ["a"]  # only key in every sample
    assert set(s["properties"]) == {"a", "b", "c"}
    assert ct.infer_schema([None, "x"])["type"] == ["null", "string"]
    arr = ct.infer_schema([[{"k": 1}], [{"k": 2, "z": True}]])
    assert (
        arr["items"]["required"] == ["k"] and arr["items"]["properties"]["z"]["type"] == "boolean"
    )
    assert ct.infer_schema([]) is None
    assert ct.schema_of([])["type"] == "array" and "items" not in ct.schema_of([])


def test_diff_value_reports_missing_unexpected_and_type():
    schema = ct.schema_of({"id": "a", "total": 1.5, "items": [{"sku": "A"}]})
    assert ct.diff_value({"id": "b", "total": 2.0, "items": [{"sku": "B"}]}, schema) == []
    codes = {d.code for d in ct.diff_value({"id": "b", "amount": 2, "items": [{"sku": 3}]}, schema)}
    assert codes == {"missing:$.total", "unexpected:$.amount", "type:$.items[].sku"}
    (d,) = ct.diff_value("<html>502</html>", schema)
    assert d.kind == "type" and "string" in d.detail and "object" in d.detail
    assert ct.diff_value(3, {"type": "number"}) == []  # an integer is a number
    assert ct.diff_value({"x": 1}, {}) == [] and ct.diff_value({"x": 1}, None) == []


def test_generate_from_schema_satisfies_schema_and_is_seeded():
    schema = ct.infer_schema(
        [{"id": "a", "total": 1.5, "n": 3, "ok": True, "tags": ["x"], "meta": {"k": "v"}}]
    )
    value = ct.generate_from_schema(schema, seed=1)
    assert ct.diff_value(value, schema) == []
    assert ct.generate_from_schema(schema, seed=1) == value
    assert ct.generate_from_schema(schema, seed=2) != value
    assert ct.generate_from_schema({"type": ["null", "string"]}) is not None


# --- infer_contracts ----------------------------------------------------------------------


def test_infer_contracts_writes_file_from_store():
    _record_runs(3)
    store = Store()
    book = crashlab.infer_contracts(store)
    path = store.root / "contracts.json"
    assert path.is_file()
    assert set(book.tools) == {"get_order", "refund"}
    go = book.tools["get_order"]
    assert go.calls == 3 and go.errors == 0 and go.error_rate == 0.0
    assert go.arguments["required"] == ["order_id"]
    assert go.result["properties"]["total"]["type"] == "number"
    assert go.result["properties"]["note"]["type"] == "null"
    assert set(go.latency_ms) == {"min", "p50", "p95", "max", "mean"}
    assert len(go.examples["arguments"]) == 3
    assert book.tools["refund"].side_effects is True and go.side_effects is False
    loaded = ct.Contracts.load(path)
    assert loaded.tools["get_order"].result == go.result and loaded.runs == 3


def test_infer_contracts_options(tmp_path):
    _record_runs(2)
    book = crashlab.infer_contracts(Store(), examples=False, write=False)
    assert not (Store().root / "contracts.json").exists()
    assert book.tools["get_order"].examples == {}
    out = tmp_path / "sub" / "c.json"
    crashlab.infer_contracts(Store(), path=out)
    assert out.is_file()
    # a single run / a list of runs are accepted and only written when a path is given
    run = crashlab.load("last")
    assert set(crashlab.infer_contracts(run, write=False).tools) == {"get_order", "refund"}
    assert crashlab.infer_contracts([run]).runs == 1
    assert crashlab.infer_contracts(Store(), name="nope", write=False).tools == {}


def test_infer_counts_errors_and_skips_mocked_steps():
    err = crashlab.models.ErrorInfo(type="RuntimeError", message="boom")
    runs = [
        _run(
            _tool_step(0, "t", {"q": "a"}, {"r": 1}),
            _tool_step(1, "t", {"q": "b"}, None, error=err),
        ),
        _run(
            _tool_step(0, "t", {"q": "c"}, {"zzz": 1}, mock=True)
        ),  # a mock says nothing about the real tool
    ]
    book = ct.contracts_from_runs(runs)
    t = book.tools["t"]
    assert t.calls == 2 and t.errors == 1 and t.error_rate == 0.5
    assert t.result["properties"].keys() == {"r"}  # errors and mocks do not shape the result


def test_toml_round_trip(tmp_path):
    book = _book()
    path = book.save(tmp_path / "contracts.toml")
    text = path.read_text("utf-8")
    assert '[tools."get_order"]' in text
    back = ct.Contracts.load(path)
    assert back.tools["get_order"].arguments == book.tools["get_order"].arguments
    assert back.tools["get_order"].result == book.tools["get_order"].result
    assert back.tools["get_order"].latency_ms == book.tools["get_order"].latency_ms
    assert (
        ct.check_contracts(
            _run(
                _tool_step(
                    0, "get_order", {"order_id": "z"}, {"id": "z", "total": 1.0, "items": []}
                )
            ),
            path,
        )
        == []
    )


def test_load_errors(tmp_path):
    with pytest.raises(ct.ContractError, match="cannot read"):
        ct.Contracts.load(tmp_path / "missing.json")
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    with pytest.raises(ct.ContractError, match="not valid"):
        ct.Contracts.load(bad)
    bad.write_text("[1]")
    with pytest.raises(ct.ContractError, match="not a crashlab contracts file"):
        ct.Contracts.load(bad)


# --- check_contracts ----------------------------------------------------------------------

GOOD_ARGS = {"order_id": "A9"}
GOOD_RESULT = {"id": "A9", "total": 3.0, "items": [{"sku": "B"}]}


def _kinds(findings):
    return sorted(f.kind for f in findings)


def test_clean_run_has_no_findings():
    assert (
        ct.check_contracts(_run(_tool_step(0, "get_order", GOOD_ARGS, GOOD_RESULT, ms=12)), _book())
        == []
    )


def test_argument_drift():
    book = _book()
    new_arg = ct.check_contracts(
        _run(_tool_step(0, "get_order", {"order_id": "a", "expand": True}, GOOD_RESULT)), book
    )
    (f,) = new_arg
    assert f.kind == "contracts.argument_drift" and f.severity == "warn" and f.steps == [0]
    assert "$.expand" in f.message and f.evidence[0].field == "args"
    missing = ct.check_contracts(_run(_tool_step(0, "get_order", {}, GOOD_RESULT)), book)
    assert missing[0].severity == "error" and "missing key $.order_id" in missing[0].message
    wrong = ct.check_contracts(_run(_tool_step(0, "get_order", {"order_id": 7}, GOOD_RESULT)), book)
    assert wrong[0].severity == "error" and "integer" in wrong[0].message


def test_result_shape_drift_and_repeats_merge_into_one_finding():
    book = _book()
    drift = {"id": "A9", "amount_total": 3.0, "items": []}
    findings = ct.check_contracts(
        _run(
            _tool_step(0, "get_order", GOOD_ARGS, drift),
            _tool_step(1, "get_order", GOOD_ARGS, drift),
        ),
        book,
    )
    (f,) = findings
    assert f.kind == "contracts.result_drift" and f.severity == "error" and f.steps == [0, 1]
    assert "missing key $.total" in f.message and "new key $.amount_total" in f.message
    html = ct.check_contracts(
        _run(_tool_step(0, "get_order", GOOD_ARGS, "<html>502 Bad Gateway</html>")), book
    )
    assert html[0].kind == "contracts.result_drift" and "string" in html[0].message
    err = crashlab.models.ErrorInfo(type="RuntimeError", message="boom")
    assert (
        ct.check_contracts(_run(_tool_step(0, "get_order", GOOD_ARGS, None, error=err)), book) == []
    )


def test_unknown_tool_and_ignore_tools():
    book = _book()
    run = _run(_tool_step(0, "cancel_order", {"id": 1}, {"ok": True}))
    (f,) = ct.check_contracts(run, book)
    assert f.kind == "contracts.unknown_tool" and "cancel_order" in f.message
    cfg = ChecksConfig.model_validate({"contracts": {"ignore_tools": ["cancel_order"]}}).contracts
    assert ct.check_contracts(run, book, config=cfg) == []


def test_latency_regression():
    book = _book(ms=(10, 12, 11, 13))
    slow = ct.check_contracts(
        _run(_tool_step(0, "get_order", GOOD_ARGS, GOOD_RESULT, ms=900)), book
    )
    (f,) = slow
    assert f.kind == "contracts.latency_regression" and "900" in f.message and "p95" in f.message
    # slower than 3x p95 but under the 200 ms floor: not a regression
    assert (
        ct.check_contracts(_run(_tool_step(0, "get_order", GOOD_ARGS, GOOD_RESULT, ms=60)), book)
        == []
    )
    # a replayed (cassette) step never re-measures latency
    assert (
        ct.check_contracts(
            _run(_tool_step(0, "get_order", GOOD_ARGS, GOOD_RESULT, ms=900, source="cassette")),
            book,
        )
        == []
    )
    few = _book(ms=(10, 12))  # fewer calls than min_calls: p95 is not reliable
    assert (
        ct.check_contracts(_run(_tool_step(0, "get_order", GOOD_ARGS, GOOD_RESULT, ms=900)), few)
        == []
    )


def test_individual_checks_can_be_switched_off_and_mocked_steps_are_skipped():
    book = _book()
    run = _run(_tool_step(0, "get_order", {"order_id": "a", "x": 1}, {"nope": 1}, ms=900))
    assert _kinds(ct.check_contracts(run, book)) == [
        "contracts.argument_drift",
        "contracts.latency_regression",
        "contracts.result_drift",
    ]
    cfg = ChecksConfig.model_validate(
        {"contracts": {"argument_drift": False, "result_drift": False, "latency_regression": False}}
    ).contracts
    assert ct.check_contracts(run, book, config=cfg) == []
    mocked = _run(_tool_step(0, "get_order", {"zzz": 1}, {"nope": 1}, ms=900, mock=True))
    assert ct.check_contracts(mocked, book) == []


# --- contracts.* detectors in the checks registry ------------------------------------------


def test_kinds_registered():
    for kind in ct.KINDS:
        assert kind in KINDS


def test_detectors_need_a_contracts_file_and_run_with_check(tmp_path):
    drifted = _run(_tool_step(0, "get_order", GOOD_ARGS, {"id": "A9"}, ms=5))
    cfg = resolve_config()
    assert [
        f for f in evaluate(drifted, cfg) if f.kind.startswith("contracts.")
    ] == []  # no file yet
    _book().save(Store().root / "contracts.json")
    found = [f for f in evaluate(drifted, cfg) if f.kind.startswith("contracts.")]
    assert [f.kind for f in found] == ["contracts.result_drift"]
    off = resolve_config({"contracts": False})
    assert [f for f in evaluate(drifted, off) if f.kind.startswith("contracts.")] == []
    custom = tmp_path / "elsewhere.json"
    _book().save(custom)
    (Store().root / "contracts.json").unlink()
    pointed = resolve_config({"contracts": {"path": str(custom)}})
    assert [f.kind for f in evaluate(drifted, pointed) if f.kind.startswith("contracts.")] == [
        "contracts.result_drift"
    ]


def test_live_recording_flags_schema_drift_fault():
    _record_runs(3)
    crashlab.infer_contracts(Store())
    with crashlab.faults(crashlab.faults.tool_result("get_order", mode="schema_drift")):
        shop_agent("A99")
    run = crashlab.load("last")
    kinds = {f.kind for f in run.findings}
    assert "contracts.result_drift" in kinds
    clean = crashlab.load(Store().list_runs(limit=5)[-1]["run_id"])
    assert not [f for f in clean.findings if f.kind.startswith("contracts.")]


def test_unreadable_contracts_file_is_ignored_by_detectors():
    (Store().root).mkdir(parents=True, exist_ok=True)
    (Store().root / "contracts.json").write_text("{broken")
    run = _run(_tool_step(0, "get_order", GOOD_ARGS, GOOD_RESULT))
    assert [f for f in evaluate(run, resolve_config()) if f.kind.startswith("contracts.")] == []


# --- mock_tools ---------------------------------------------------------------------------


def test_canned_callable_sequence_and_exception_mocks():
    seen: list[str] = []

    def fake(order_id: str) -> dict:
        seen.append(order_id)
        return {"id": order_id, "total": 5}

    with crashlab.mock_tools({"get_order": fake}) as m:
        assert get_order("Z1") == {"id": "Z1", "total": 5}
    assert seen == ["Z1"] and not REAL_CALLS
    assert m.calls[0].tool == "get_order" and m.calls[0].args == {"order_id": "Z1"}

    with crashlab.mock_tools({"get_order": {"id": "C", "total": 1}}) as m:
        first = get_order("a")
        first["total"] = 999  # mutating what the agent got must not change the mock
        assert get_order("b") == {"id": "C", "total": 1}
    assert len(m.calls_for("get_order")) == 2

    with crashlab.mock_tools({"get_order": Responses({"n": 1}, {"n": 2})}):
        assert [get_order("x")["n"] for _ in range(3)] == [1, 2, 2]
    assert crashlab.mock_tools.Responses is Responses

    with crashlab.mock_tools(
        {"get_order": ValueError("no such order"), "*": {"fallback": True}}
    ) as m:
        with pytest.raises(ValueError, match="no such order"):
            get_order("x")
        assert refund("x", 1.0) == {"fallback": True}
    assert isinstance(m.calls[0].error, ValueError)
    assert not REAL_CALLS


def test_unmocked_tools_run_for_real_unless_strict():
    with crashlab.mock_tools({"refund": {"ok": True}}):
        assert get_order("R1")["id"] == "R1"
    assert REAL_CALLS == ["R1"]
    with crashlab.mock_tools({"refund": {"ok": True}}, strict=True) as m:
        with pytest.raises(UnmockedToolError, match="get_order"):
            get_order("R2")
    assert REAL_CALLS == ["R1"] and isinstance(m.calls[0].error, UnmockedToolError)


def test_mock_is_a_decorator_and_nests():
    @crashlab.mock_tools({"get_order": {"id": "outer"}})
    def f() -> Any:
        with crashlab.mock_tools({"get_order": {"id": "inner"}}):
            inner = get_order("x")
        return get_order("x"), inner

    assert f() == ({"id": "outer"}, {"id": "inner"})
    assert get_order("real")["id"] == "real"  # no longer active


def test_mock_during_a_recorded_run_marks_steps_and_skips_the_real_tool():
    with crashlab.mock_tools({"get_order": {"id": "A", "total": 9.0}, "refund": {"ok": True}}):
        out = shop_agent("A1")
    assert out == {"ok": True} and not REAL_CALLS
    run = crashlab.load("last")
    tools = [s for s in run.steps if s.operation == "execute_tool"]
    assert [s.name for s in tools] == ["get_order", "refund"]
    assert all(s.attributes.get(MOCK_ATTR) for s in tools)
    assert tools[0].result == {"id": "A", "total": 9.0} and tools[0].args == {"order_id": "A1"}
    # mocks never shape a contract
    assert crashlab.infer_contracts(Store(), write=False).tools == {}


def test_strict_replay_still_serves_the_cassette_not_the_mock():
    shop_agent("A1")
    run = crashlab.load("last")
    with crashlab.mock_tools({"get_order": {"id": "MOCK"}}, strict=True) as m:
        crashlab.replay(run)
    assert m.calls == [] and not REAL_CALLS[1:]


def test_from_run_serves_recorded_results_by_arguments():
    shop_agent("A1")
    shop_agent("B2")
    shop_agent("A1")
    runs = [Store().load_run(r["run_id"]) for r in Store().list_runs(limit=3)]
    recorded = next(r for r in runs if r.steps[0].args == {"order_id": "B2"})
    REAL_CALLS.clear()
    with crashlab.mock_tools(from_run=recorded, strict=True) as m:
        got = get_order("B2")
        assert refund("B2", 40.5) == {"ok": True, "refund_id": "R-B2"}
        # arguments the run never saw fall back to the next unused recorded call, then the last
        assert get_order("other")["id"] == "B2"
        assert get_order("again")["id"] == "B2"
    assert got["id"] == "B2" and not REAL_CALLS
    assert {c.source for c in m.calls} == {"run"}
    # mocks win over a recording
    with crashlab.mock_tools({"get_order": {"id": "M"}}, from_run=recorded):
        assert get_order("B2") == {"id": "M"}


def test_from_run_replays_a_recorded_tool_error():
    @crashlab.tool()
    def flaky(x: int) -> int:
        raise KeyError("gone")

    @crashlab.agent(name="flaky-bot")
    def agent() -> str:
        try:
            flaky(1)
        except KeyError:
            return "failed"
        return "ok"

    assert agent() == "failed"
    run = crashlab.load("last")
    with crashlab.mock_tools(from_run=run):
        with pytest.raises(KeyError):
            flaky(1)


def test_contract_generated_results():
    book = _book()
    with crashlab.mock_tools(contracts=book, seed=3) as m:
        a, b = get_order("x"), get_order("x")
    assert ct.diff_value(a, book.tools["get_order"].result) == [] and a != b  # new seed per call
    assert {c.source for c in m.calls} == {"contract"} and not REAL_CALLS
    with crashlab.mock_tools(contracts=book, seed=3):
        assert get_order("x") == a  # repeatable
    with crashlab.mock_tools(contracts=book):  # tools without a contract still run
        assert refund("A", 1.0)["ok"] is True


def test_fault_options_latency_error_malformed():
    with crashlab.mock_tools({"get_order": {"id": "A", "total": 1}}, latency=0.06) as m:
        t0 = time.perf_counter()
        get_order("x")
    assert (
        time.perf_counter() - t0 >= 0.05
        and m.calls[0].delay == 0.06
        and m.calls[0].fault == "tool_delay"
    )

    with crashlab.mock_tools({"get_order": {"id": "A"}}, error=503) as m:
        with pytest.raises(Exception, match="503") as ei:
            get_order("x")
    assert getattr(ei.value, "status_code", None) == 503 and m.calls[0].fault == "tool_error"
    with crashlab.mock_tools({"get_order": {"id": "A"}}, error=TimeoutError("slow")):
        with pytest.raises(TimeoutError, match="slow"):
            get_order("x")
    with crashlab.mock_tools({"get_order": {"id": "A"}}, error="upstream down"):
        with pytest.raises(Exception, match="upstream down"):
            get_order("x")

    payload = {"id": "A", "total": 12345, "items": ["x"]}
    for mode in ("truncated", "html_502", "empty", "schema_drift"):
        with crashlab.mock_tools({"get_order": payload}, malformed=mode) as m:
            out = get_order("x")
        assert out != payload, mode
        assert m.calls[0].fault == "tool_result"
    with crashlab.mock_tools({"get_order": payload}, malformed=True):
        assert isinstance(get_order("x"), str) and get_order("x") != payload
    with crashlab.mock_tools({"get_order": payload}, malformed="html_502"):
        assert "502 Bad Gateway" in get_order("x")


def test_fault_rates_are_seeded_and_extra_rules_reuse_faults():
    def outcomes(seed: int) -> list[bool]:
        res = []
        with crashlab.mock_tools({"get_order": {"id": "A"}}, error=500, error_rate=0.5, seed=seed):
            for _ in range(20):
                try:
                    get_order("x")
                    res.append(False)
                except Exception:
                    res.append(True)
        return res

    first = outcomes(7)
    assert first == outcomes(7) and any(first) and not all(first)
    rule = crashlab.faults.tool_error("get_order", on_calls=[2], message="second call fails")
    with crashlab.mock_tools({"get_order": {"id": "A"}}, faults=[rule]):
        assert get_order("x") == {"id": "A"}
        with pytest.raises(Exception, match="second call fails"):
            get_order("x")
        assert get_order("x") == {"id": "A"}
    with pytest.raises(ValueError):
        crashlab.mock_tools({}, malformed="garbage")
    with pytest.raises(ValueError):
        crashlab.mock_tools({}, error=500, error_rate=0)
    with pytest.raises(ValueError):
        crashlab.mock_tools({}, latency=-1)
    with pytest.raises(ValueError):
        crashlab.mock_tools({"": 1})


def test_mock_faults_are_recorded_on_the_step():
    with crashlab.mock_tools(
        {"get_order": {"id": "A", "total": 1.0}, "refund": {"ok": True}}, error=500
    ):
        with pytest.raises(Exception, match="500"):
            shop_agent("A1")
    run = crashlab.load("last")
    step = next(s for s in run.steps if s.operation == "execute_tool")
    assert (
        step.error is not None
        and step.attributes[MOCK_ATTR]
        and step.attributes[FAULT_ATTR]["kind"] == "tool_error"
    )


def test_async_tools_and_decorated_async_functions():
    async def go() -> Any:
        with crashlab.mock_tools({"aget_order": {"id": "M"}}, latency=0.03):
            return await aget_order("x")

    assert asyncio.run(go()) == {"id": "M"}

    @crashlab.mock_tools({"aget_order": {"id": "D"}})
    async def decorated() -> Any:
        return await aget_order("x")

    assert asyncio.run(decorated()) == {"id": "D"}

    async def failing() -> Any:
        with crashlab.mock_tools({"aget_order": RuntimeError("down")}):
            return await async_agent("x")

    with pytest.raises(RuntimeError, match="down"):
        asyncio.run(failing())
    run = crashlab.load("last")
    assert run.steps[0].error is not None


def test_mock_inside_a_fork_serves_live_path_calls():
    shop_agent("A1")
    run = crashlab.load("last")
    patch = crashlab.patch.ToolResultPatch(
        step=0, tool="get_order", result={"id": "P", "total": 2.0}
    )
    REAL_CALLS.clear()
    with crashlab.mock_tools({"refund": {"ok": "mocked"}}):
        branch = crashlab.fork(run, at_step=0, patch=patch)
    assert branch.output == {"ok": "mocked"} and not REAL_CALLS


# --- CLI ----------------------------------------------------------------------------------


def test_cli_help_lists_the_commands():
    top = _plain(runner.invoke(app, ["--help"]).output)
    assert "contracts" in top
    out = _plain(runner.invoke(app, ["contracts", "--help"]).output)
    for cmd in ("infer", "show", "check"):
        assert cmd in out
    chk = _plain(runner.invoke(app, ["contracts", "check", "--help"]).output)
    assert "--fail-on-drift" in chk and "--json" in chk
    assert "argument drift" in chk
    assert "--json" in _plain(runner.invoke(app, ["contracts", "show", "--help"]).output)
    assert "--no-examples" in _plain(runner.invoke(app, ["contracts", "infer", "--help"]).output)


def test_cli_infer_show_check_flow():
    _record_runs(3)
    res = runner.invoke(app, ["contracts", "infer"])
    assert res.exit_code == 0, res.output
    assert "get_order" in _plain(res.output) and "2 tool(s) from 3 run(s)" in _plain(res.output)
    assert (Store().root / "contracts.json").is_file()

    res = runner.invoke(app, ["contracts", "show"])
    assert res.exit_code == 0 and "refund" in _plain(res.output)
    res = runner.invoke(app, ["contracts", "show", "get_order"])
    out = _plain(res.output)
    assert res.exit_code == 0 and "order_id: string" in out and "example 1" in out and "p95" in out
    data = json.loads(runner.invoke(app, ["contracts", "show", "get_order", "--json"]).output)
    assert data["name"] == "get_order" and data["calls"] == 3
    assert json.loads(runner.invoke(app, ["contracts", "show", "--json"]).output)[
        "tools"
    ].keys() == {"get_order", "refund"}
    bad = runner.invoke(app, ["contracts", "show", "nope"])
    assert bad.exit_code == 2 and "no contract for tool" in _plain(bad.output)

    clean = runner.invoke(app, ["contracts", "check", "last", "--fail-on-drift"])
    assert clean.exit_code == 0 and "follows its tool contracts" in _plain(clean.output)

    with crashlab.faults(crashlab.faults.tool_result("get_order", mode="schema_drift")):
        shop_agent("A77")
    drifted = runner.invoke(app, ["contracts", "check"])
    assert drifted.exit_code == 0 and "contracts.result_drift" in _plain(drifted.output)
    failing = runner.invoke(app, ["contracts", "check", "--fail-on-drift"])
    assert failing.exit_code == 1
    js = runner.invoke(app, ["contracts", "check", "last", "--json", "--fail-on-drift"])
    body = json.loads(js.output)
    assert (
        js.exit_code == 1
        and body["ok"] is False
        and body["findings"][0]["kind"] == "contracts.result_drift"
    )


def test_cli_errors_and_toml_output(tmp_path):
    res = runner.invoke(app, ["contracts", "check"])
    assert res.exit_code == 2 and "contracts infer" in _plain(res.output)
    res = runner.invoke(app, ["contracts", "infer"])  # no runs at all
    assert res.exit_code == 2
    _record_runs(2)
    out = tmp_path / "c.toml"
    res = runner.invoke(app, ["contracts", "infer", "-o", str(out), "--no-examples", "--json"])
    assert res.exit_code == 0 and json.loads(res.output)["path"] == str(out)
    assert out.is_file() and ct.Contracts.load(out).tools["get_order"].examples == {}
    res = runner.invoke(app, ["contracts", "check", "last", "-c", str(out), "--json"])
    assert res.exit_code == 0 and json.loads(res.output)["ok"] is True
    res = runner.invoke(app, ["contracts", "check", "nosuchrun", "-c", str(out), "--json"])
    assert res.exit_code == 2 and json.loads(res.output)["ok"] is False
    res = runner.invoke(app, ["contracts", "show", "-c", str(tmp_path / "none.json")])
    assert res.exit_code == 2
