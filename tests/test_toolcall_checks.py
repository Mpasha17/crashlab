# ruff: noqa: E501
"""Tool-call hallucination checks (toolcall.* detectors) and crashlab.mock_tools under
crashlab.guard()."""

from __future__ import annotations

import json
from typing import Any

import pytest

import crashlab
from crashlab.capture import normalize as nz
from crashlab.checks import ChecksConfig, evaluate, resolve_config
from crashlab.checks.detectors import KINDS
from crashlab.guard import GuardViolation
from crashlab.models import ErrorInfo, Run, Step

TOOLCALL_KINDS = ("toolcall.fabricated_id", "toolcall.ignored_result")
UUID = "3f2b8c1e-9d4a-4e6b-8a57-1c2d3e4f5a6b"

SCHEMA = {"type": "object", "required": ["order_id"], "additionalProperties": False,
          "properties": {"order_id": {"type": "string"}, "qty": {"type": "integer"}}}  # fmt: skip
OPENAI_TOOLS = [{"type": "function", "function": {"name": "get_order", "parameters": SCHEMA}}]
ANTHROPIC_TOOLS = [{"name": "get_order", "input_schema": SCHEMA}]


# --- step builders: real provider payloads through the real normalizers -------------------


def _openai_chat(msgs: list[dict], calls: list[tuple[str, Any]] | None = None,
                 text: str = "", tools: Any = OPENAI_TOOLS, idx: int = 0) -> Step:  # fmt: skip
    req = nz.normalize_openai_chat_request({"model": "m", "messages": msgs, "tools": tools})
    tcs = [{"id": f"call_{i}", "type": "function",
            "function": {"name": n, "arguments": a if isinstance(a, str) else json.dumps(a)}}
           for i, (n, a) in enumerate(calls or [])]  # fmt: skip
    resp, _ = nz.normalize_openai_chat_response(
        {"choices": [{"message": {"role": "assistant", "content": text or None,
                                  **({"tool_calls": tcs} if tcs else {})},
                      "finish_reason": "tool_calls" if tcs else "stop"}]})  # fmt: skip
    return _step(idx, req, resp)


def _openai_responses(items: list[dict], calls: list[tuple[str, Any]] | None = None,
                      text: str = "", idx: int = 0) -> Step:  # fmt: skip
    tools = [{"type": "function", "name": "get_order", "parameters": SCHEMA}]
    req = nz.normalize_openai_responses_request({"model": "m", "input": items, "tools": tools})
    out: list[dict] = [{"type": "function_call", "call_id": f"call_{i}", "name": n,
                        "arguments": a if isinstance(a, str) else json.dumps(a)}
                       for i, (n, a) in enumerate(calls or [])]  # fmt: skip
    if text:
        out.append({"type": "message", "content": [{"type": "output_text", "text": text}]})
    resp, _ = nz.normalize_openai_responses_response({"status": "completed", "output": out})
    return _step(idx, req, resp)


def _anthropic(msgs: list[dict], calls: list[tuple[str, Any]] | None = None, text: str = "",
               idx: int = 0) -> Step:  # fmt: skip
    req = nz.normalize_anthropic_request({"model": "m", "messages": msgs, "max_tokens": 50,
                                          "tools": ANTHROPIC_TOOLS})  # fmt: skip
    content: list[dict] = [{"type": "text", "text": text}] if text else []
    content += [{"type": "tool_use", "id": f"tu_{i}", "name": n, "input": a}
                for i, (n, a) in enumerate(calls or [])]  # fmt: skip
    resp, _ = nz.normalize_anthropic_response({"content": content, "stop_reason": "end_turn"})
    return _step(idx, req, resp)


def _step(idx: int, req: dict, resp: dict) -> Step:
    return Step(run_id="r", idx=idx, span_id=f"c{idx}", operation="chat", name="m",
                request=req, response=resp, request_hash=f"h{idx}")  # fmt: skip


def _tool(idx: int, name: str, args: dict, result: Any = None, error: str | None = None,
          side_effects: bool = False) -> Step:  # fmt: skip
    attrs: dict[str, Any] = {"gen_ai.tool.name": name}
    if side_effects:
        attrs["crashlab.tool.side_effects"] = True
    return Step(run_id="r", idx=idx, span_id=f"t{idx}", operation="execute_tool", name=name,
                attributes=attrs, request={"args": args}, response={"result": result},
                error=ErrorInfo(type="builtins.RuntimeError", message=error) if error else None,
                request_hash=f"h{idx}")  # fmt: skip


def _findings(steps: list[Step], *, output: Any = None, inp: Any = "go", cfg: Any = None,
              kinds: tuple[str, ...] = TOOLCALL_KINDS) -> list:  # fmt: skip
    run = Run(
        run_id="r",
        name="tc",
        status="ok",
        steps=steps,
        input={"input": inp} if isinstance(inp, str) else inp,
        output=output,
    )
    return [f for f in evaluate(run, cfg or ChecksConfig()) if f.kind in kinds]


# --- registry / config -----------------------------------------------------------------


def test_kinds_config_and_rules():
    assert set(TOOLCALL_KINDS) <= set(KINDS)
    cfg = resolve_config({"toolcall": False})
    assert cfg.toolcall.fabricated_id.enabled is True and cfg.toolcall.enabled is False
    assert (
        resolve_config({"toolcall": {"ignored_result": False}}).toolcall.ignored_result.enabled
        is False
    )
    with pytest.raises(ValueError):
        ChecksConfig.model_validate({"toolcall": {"no_such_check": True}})
    from crashlab.diagnose.heuristics import _FINDING_RULES
    from crashlab.models import TaxonomyLabel
    from crashlab.sarif import rule_catalog

    assert all(k in _FINDING_RULES for k in TOOLCALL_KINDS)
    assert _FINDING_RULES["toolcall.ignored_result"][0] is TaxonomyLabel.TOOL_ERROR_MISHANDLED
    ids = {r["id"] for r in rule_catalog()}
    assert set(TOOLCALL_KINDS) <= ids


# --- unknown tool / invalid args / malformed JSON: covered by bad_tool_args, in every format


def test_unknown_invalid_and_malformed_calls_are_reported_for_every_provider_format():
    user = [{"role": "user", "content": "order A1234"}]
    resp_in = [{"role": "user", "content": "order A1234"}]
    for build, msgs in ((_openai_chat, user), (_openai_responses, resp_in), (_anthropic, user)):
        unknown = build(msgs, [("delete_everything", {"order_id": "A1234"})])
        bad = build(msgs, [("get_order", {"qty": "two", "extra": 1})])
        ok = build(msgs, [("get_order", {"order_id": "A1234"})])
        assert [f.kind for f in _findings([unknown], kinds=("bad_tool_args",))] == ["bad_tool_args"]
        found = _findings([bad], kinds=("bad_tool_args",))
        assert found and "missing required 'order_id'" in found[0].message
        assert "unexpected" in found[0].message and "expected integer" in found[0].message
        assert _findings([ok], kinds=("bad_tool_args",)) == []
    for build, msgs in ((_openai_chat, user), (_openai_responses, resp_in)):
        raw = build(msgs, [("get_order", '{"order_id": "A1234"')])  # cut-off JSON string
        found = _findings([raw], kinds=("bad_tool_args",))
        assert found and "not valid JSON" in found[0].message


# --- fabricated_id ---------------------------------------------------------------------


def _chat_with_result_openai(
    call_args: dict, result: str = '{"id": "ORD-48213", "status": "shipped"}'
) -> Step:
    msgs = [
        {"role": "user", "content": "Where is my order? My email is a@b.co"},
        {"role": "assistant", "tool_calls": [{"id": "c0", "type": "function",
                                              "function": {"name": "search", "arguments": '{"q": "mine"}'}}]},
        {"role": "tool", "tool_call_id": "c0", "content": result},
    ]  # fmt: skip
    return _openai_chat(msgs, [("get_order", call_args)], idx=1)


def test_id_from_a_tool_result_is_fine_in_every_format():
    a = _chat_with_result_openai({"order_id": "ORD-48213"})
    b = _openai_responses(
        [{"role": "user", "content": "track it"},
         {"type": "function_call", "call_id": "c0", "name": "search", "arguments": "{}"},
         {"type": "function_call_output", "call_id": "c0", "output": '{"id": "ORD-48213"}'}],
        [("get_order", {"order_id": "ORD-48213"})], idx=1)  # fmt: skip
    c = _anthropic(
        [{"role": "user", "content": "track it"},
         {"role": "assistant", "content": [{"type": "tool_use", "id": "t0", "name": "search", "input": {}}]},
         {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t0", "content": '{"id": "ORD-48213"}'}]}],
        [("get_order", {"order_id": "ord-48213"})], idx=1)  # fmt: skip
    for step in (a, b, c):
        assert _findings([step]) == []


def test_fabricated_order_id_uuid_url_and_number_are_flagged_in_every_format():
    cases = [
        ({"order_id": "ORD-99871"}, "ORD-99871"),
        ({"order_id": UUID}, UUID),
        (
            {"order_id": "x", "link": "https://shop.example.com/orders/778123"},
            "https://shop.example.com/orders/778123",
        ),
        ({"order_id": "x", "customer_id": 55120934}, "55120934"),
    ]
    for args, token in cases:
        found = _findings([_chat_with_result_openai(args)])
        assert [f.kind for f in found] == ["toolcall.fabricated_id"], args
        assert token in found[0].message and found[0].severity == "warn"
        assert found[0].evidence[0].field == "response.tool_calls[0].arguments"
        assert token in found[0].evidence[0].quote
    resp = _openai_responses([{"role": "user", "content": "track my order"}],
                             [("get_order", {"order_id": "ORD-99871"})])  # fmt: skip
    ant = _anthropic([{"role": "user", "content": "track my order"}],
                     [("get_order", {"order_id": "ORD-99871"})])  # fmt: skip
    for step in (resp, ant):
        assert [f.kind for f in _findings([step])] == ["toolcall.fabricated_id"]


def test_ids_the_user_or_system_prompt_gave_are_not_fabricated():
    step = _openai_chat([{"role": "system", "content": f"Default account {UUID}."},
                         {"role": "user", "content": "refund order #ord-48213 please"}],
                        [("get_order", {"order_id": "ORD-48213", "account_id": UUID})])  # fmt: skip
    assert _findings([step]) == []
    # the run input counts as user input even when the request does not repeat it
    bare = _openai_chat(
        [{"role": "user", "content": "hello"}], [("get_order", {"order_id": "ORD-48213"})]
    )
    assert _findings([bare], inp="refund ORD-48213") == []
    assert [f.kind for f in _findings([bare], inp="refund it")] == ["toolcall.fabricated_id"]


def test_a_trimmed_history_falls_back_to_earlier_tool_steps():
    tool = _tool(0, "search", {"q": "x"}, {"id": "ORD-48213"})
    chat = _openai_chat(
        [{"role": "user", "content": "track it"}], [("get_order", {"order_id": "ORD-48213"})], idx=1
    )
    assert _findings([tool, chat]) == []


def test_fabricated_id_keeps_false_positives_low():
    msgs = [{"role": "user", "content": "find shoes in blue, page 2"}]
    harmless = [
        {"query": "blue shoes", "limit": 100, "page": 2},  # plain numbers
        {"date": "2024-01-15", "name": "Priya Sharma"},  # dates and names
        {
            "order_id": "x",
            "idempotency_key": "6b3e7c00-aaaa-4bbb-8ccc-0123456789ab",
        },  # generated on purpose
        {"order_id": "x", "request_id": 99999999},
        {"count": 12345},  # not an id-like key
        {"title": "Order ORD-48213 summary for the weekly report"},  # prose, not a bare id
    ]
    for args in harmless:
        assert _findings([_openai_chat(msgs, [("get_order", args)])]) == [], args
    cfg = ChecksConfig.model_validate(
        {
            "toolcall": {
                "fabricated_id": {"ignore_keys": ["account_id"], "allow_patterns": ["^TMP-"]}
            }
        }
    )
    step = _openai_chat(msgs, [("get_order", {"order_id": "TMP-123456", "account_id": UUID})])
    assert _findings([step], cfg=cfg) == []
    assert _findings([step]) != []
    off = ChecksConfig.model_validate({"toolcall": {"fabricated_id": False}})
    assert _findings([step], cfg=off) == []


def test_malformed_json_arguments_do_not_crash_fabricated_id():
    step = _openai_chat(
        [{"role": "user", "content": "x"}], [("get_order", '{"order_id": "ORD-1234')]
    )
    assert _findings([step]) == []


# --- ignored_result --------------------------------------------------------------------


def _finish(text: str, idx: int = 3) -> Step:
    return _openai_chat([{"role": "user", "content": "refund order A1234"}], text=text, idx=idx)


def test_success_claim_after_a_tool_error_is_flagged():
    steps = [_tool(1, "get_order", {"order_id": "A1234"}, error="HTTP 503 upstream down"),
             _finish("I looked it up and your order A1234 has been refunded successfully.")]  # fmt: skip
    found = _findings(
        steps, output="I looked it up and your order A1234 has been refunded successfully."
    )
    assert [f.kind for f in found] == ["toolcall.ignored_result"]
    assert found[0].severity == "error" and found[0].step == 1
    assert "get_order failed" in found[0].message and "reads like it worked" in found[0].message
    assert {e.field for e in found[0].evidence} == {"error", "response.text"}


def test_silent_answer_after_an_error_result_is_a_warning():
    steps = [_tool(1, "get_order", {"order_id": "A1234"}, {"error": "order not reachable", "status": 503}),
             _finish("Your order A1234 ships on Tuesday.")]  # fmt: skip
    found = _findings(steps, output="Your order A1234 ships on Tuesday.")
    assert [(f.kind, f.severity) for f in found] == [("toolcall.ignored_result", "warn")]
    assert "never mentions the problem" in found[0].message
    quiet = ChecksConfig.model_validate({"toolcall": {"ignored_result": {"flag_silent": False}}})
    assert _findings(steps, output="Your order A1234 ships on Tuesday.", cfg=quiet) == []


def test_acknowledged_retried_or_ignored_failures_are_fine():
    err = _tool(1, "get_order", {"order_id": "A1234"}, error="timeout")
    assert _findings([err, _finish("Sorry, the order lookup failed. Please try again later.")],
                     output="Sorry, the order lookup failed. Please try again later.") == []  # fmt: skip
    # a retry of the same tool worked
    ok = _tool(2, "get_order", {"order_id": "A1234"}, {"id": "A1234", "status": "shipped"})
    assert (
        _findings([err, ok, _finish("Order A1234 shipped.")], output="Order A1234 shipped.") == []
    )
    # all calls fine
    assert (
        _findings(
            [ok, _finish("Order A1234 shipped successfully.")],
            output="Order A1234 shipped successfully.",
        )
        == []
    )
    # a tool the config ignores
    cfg = ChecksConfig.model_validate(
        {"toolcall": {"ignored_result": {"ignore_tools": ["get_order"]}}}
    )
    assert (
        _findings(
            [err, _finish("All done, successfully!")], output="All done, successfully!", cfg=cfg
        )
        == []
    )
    # no final answer at all
    assert _findings([err]) == []


def test_ignored_result_does_not_duplicate_failed_side_effect_claim():
    steps = [_tool(1, "refund", {"order_id": "A1234"}, error="card declined by gateway", side_effects=True),
             _finish("Your refund has been issued successfully.")]  # fmt: skip
    out = "Your refund has been issued successfully."
    both = _findings(steps, output=out, kinds=(*TOOLCALL_KINDS, "failed_side_effect_claim"))
    assert [f.kind for f in both] == ["failed_side_effect_claim"]


def test_ignored_result_from_an_imported_trace_without_tool_steps():
    msgs = [
        {"role": "user", "content": "refund A1234"},
        {"role": "assistant", "tool_calls": [{"id": "c0", "type": "function",
                                              "function": {"name": "refund", "arguments": '{"order_id": "A1234"}'}}]},
        {"role": "tool", "tool_call_id": "c0", "content": '{"error": "card declined"}'},
    ]  # fmt: skip
    step = _openai_chat(msgs, text="Done! Your refund was processed successfully.", idx=0)
    found = _findings([step], output="Done! Your refund was processed successfully.")
    assert [f.kind for f in found] == ["toolcall.ignored_result"] and "refund failed" in found[
        0
    ].message
    anth = _anthropic(
        [{"role": "user", "content": "refund A1234"},
         {"role": "assistant", "content": [{"type": "tool_use", "id": "t0", "name": "refund", "input": {}}]},
         {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t0", "is_error": True, "content": "boom"}]}],
        text="Your refund has been issued successfully.")  # fmt: skip
    assert [
        f.kind for f in _findings([anth], output="Your refund has been issued successfully.")
    ] == ["toolcall.ignored_result"]


def test_broken_step_shapes_never_crash_the_toolcall_detectors():
    odd = Step(run_id="r", idx=0, span_id="s", operation="chat", name="m",
               request={"messages": ["plain", {"role": None}, {"parts": [1, {"type": "tool_call_response"}]}]},
               response={"messages": [None, "x"], "tool_calls": [{"name": None, "arguments": 5}, "bad"]},
               request_hash="h")  # fmt: skip
    assert _findings([odd, odd.model_copy(update={"idx": 1})], output="done successfully") == []


# --- crashlab.mock_tools goes through crashlab.guard() --------------------------------------

CALLS: list[str] = []


@crashlab.tool()
def lookup_order(order_id: str) -> dict:
    CALLS.append(order_id)
    return {"id": order_id, "total": 12.5}


@crashlab.tool()
def delete_account(user_id: str) -> str:
    CALLS.append(user_id)
    return "deleted"


@crashlab.agent(name="mock-guard-bot")
def _agent(n: int = 1, order_id: str = "A1") -> list:
    return [lookup_order(order_id) for _ in range(n)]


@crashlab.agent(name="mock-guard-bot-2")
def _agent_delete() -> str:
    return delete_account("u1")


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    CALLS.clear()
    monkeypatch.setenv("CRASHLAB_NO_PYPROJECT", "1")
    yield
    CALLS.clear()


MOCKS = {"lookup_order": {"id": "A1", "total": 1}, "delete_account": "ok"}


def test_mocked_calls_obey_denylist_and_allowlist():
    with crashlab.mock_tools(MOCKS) as m, pytest.raises(GuardViolation) as info:
        with crashlab.guard(tool_denylist=["delete_*"]):
            _agent_delete()
    assert info.value.policy == "tool_denylist" and not m.calls_for("delete_account")
    run = crashlab.load("last")
    assert any(f.kind == "guard.tool_denylist" for f in run.findings)
    with crashlab.mock_tools(MOCKS) as m, pytest.raises(GuardViolation) as info:
        with crashlab.guard(tool_allowlist=["lookup_*"]):
            _agent_delete()
    assert info.value.policy == "tool_allowlist"
    with crashlab.mock_tools(MOCKS):  # the allowed tool still works, and is still mocked
        with crashlab.guard(tool_allowlist=["lookup_*"]):
            assert _agent() == [{"id": "A1", "total": 1}]
    assert CALLS == []


def test_mocked_calls_count_towards_max_tool_calls():
    with crashlab.mock_tools(MOCKS) as m, pytest.raises(GuardViolation) as info:
        with crashlab.guard(max_tool_calls=2):
            _agent(5)
    assert info.value.policy == "max_tool_calls"
    assert len(m.calls_for("lookup_order")) == 2 and CALLS == []


def test_mocked_calls_obey_the_loop_breaker():
    with crashlab.mock_tools(MOCKS) as m, pytest.raises(GuardViolation) as info:
        with crashlab.guard(loop_breaker=2):
            _agent(4)
    assert info.value.policy == "loop_breaker" and len(m.calls) == 2


def test_mocked_calls_validate_tool_args_and_repair():
    def sig_bad() -> Any:
        with crashlab.mock_tools(MOCKS):
            with crashlab.guard(validate_tool_args=True):
                return _agent(1, order_id=7)  # type: ignore[arg-type]

    with pytest.raises(GuardViolation) as info:
        sig_bad()
    assert info.value.policy == "validate_tool_args"

    with crashlab.mock_tools(MOCKS) as m:
        with crashlab.guard(validate_tool_args="repair"):
            out = _agent(1, order_id=7)  # type: ignore[arg-type]
    assert out[0]["error"] == "invalid_tool_arguments" and not m.calls
    run = crashlab.load("last")
    tool = next(s for s in run.steps if s.operation == "execute_tool")
    assert tool.error is None and tool.result["error"] == "invalid_tool_arguments"


def test_on_violation_warn_lets_the_mock_answer():
    with crashlab.mock_tools(MOCKS) as m, pytest.warns(UserWarning, match="tool_denylist"):
        with crashlab.guard(tool_denylist=["delete_*"], on_violation="warn"):
            assert _agent_delete() == "ok"
    assert len(m.calls_for("delete_account")) == 1


def test_mocks_without_a_guard_and_a_guard_without_mocks_are_unchanged():
    with crashlab.mock_tools(MOCKS) as m:
        assert _agent(3)[0]["id"] == "A1" and len(m.calls) == 3
    with crashlab.guard(max_tool_calls=2), pytest.raises(GuardViolation):
        _agent(3)
    assert CALLS == ["A1", "A1"]


def test_mocked_result_is_redacted_when_the_guard_blocks_secrets():
    secret = "sk-" + "proj-" + "A" * 24
    with crashlab.mock_tools({"lookup_order": {"note": f"key {secret}"}}):
        with crashlab.guard(block_secrets_in_output=True):
            out = _agent(1)
    assert secret not in json.dumps(out)
