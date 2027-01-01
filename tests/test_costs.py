"""Token and cost tracking: set_prices, CRASHLAB_PRICES, stored costs, budget guard."""

from __future__ import annotations

import json

import pytest

import crashlab
from crashlab import pricing
from crashlab.checks import CircuitBreakerError
from tests.fakes import FakeOpenAI, refund_script, text_response


@pytest.fixture(autouse=True)
def _isolated(monkeypatch, tmp_path):
    monkeypatch.setenv("CRASHLAB_NO_PYPROJECT", "1")
    monkeypatch.setenv("CRASHLAB_DIR", str(tmp_path / "store"))
    monkeypatch.delenv("CRASHLAB_PRICES", raising=False)
    monkeypatch.delenv("CRASHLAB_MAX_COST_USD", raising=False)
    monkeypatch.setattr(pricing, "_litellm_map", {})
    pricing.clear_prices()
    yield
    pricing.clear_prices()


class RemoteOpenAI(FakeOpenAI):
    base_url = "https://api.openai.com/v1"


def _ask(client, model="gpt-4o-mini", **record_kw):
    client = crashlab.wrap(client)
    with crashlab.record("costs", **record_kw):
        client.chat.completions.create(model=model, messages=[{"role": "user", "content": "hi"}])
    return crashlab.load("last")


def test_tokens_and_cost_stored_per_step_and_run():
    run = _ask(RemoteOpenAI([text_response(1, "hello", model="gpt-4o-mini")]))
    step = next(s for s in run.steps if s.operation == "chat")
    assert step.attributes["gen_ai.usage.input_tokens"] == 200
    assert step.attributes["gen_ai.usage.output_tokens"] == 20
    expected = (200 * 0.15 + 20 * 0.60) / 1e6
    assert step.attributes["crashlab.usage.cost_usd"] == pytest.approx(expected)
    assert run.usage.cost_usd == pytest.approx(expected)
    assert run.usage.total_tokens == 220


def test_unknown_model_has_tokens_but_no_cost():
    run = _ask(RemoteOpenAI([text_response(1, "hello", model="mystery-model")]), "mystery-model")
    step = next(s for s in run.steps if s.operation == "chat")
    assert step.attributes["gen_ai.usage.input_tokens"] == 200
    assert step.attributes.get("crashlab.usage.cost_usd") is None
    assert run.usage.cost_usd is None


def test_set_prices_overrides():
    crashlab.set_prices({"gpt-4o-mini": {"input": 1000.0, "output": 2000.0}})
    run = _ask(RemoteOpenAI([text_response(1, "hello", model="gpt-4o-mini")]))
    assert run.usage.cost_usd == pytest.approx((200 * 1000 + 20 * 2000) / 1e6)
    crashlab.set_prices({"mystery-model": [1.0, 2.0, 0.5]})
    run = _ask(RemoteOpenAI([text_response(1, "hello", model="mystery-model")]), "mystery-model")
    assert run.usage.cost_usd == pytest.approx((200 * 1.0 + 20 * 2.0) / 1e6)


def test_crashlab_prices_env_file(monkeypatch, tmp_path):
    path = tmp_path / "prices.json"
    path.write_text(json.dumps({"mystery-model": {"input": 10.0, "output": 20.0}}))
    monkeypatch.setenv("CRASHLAB_PRICES", str(path))
    run = _ask(RemoteOpenAI([text_response(1, "hello", model="mystery-model")]), "mystery-model")
    assert run.usage.cost_usd == pytest.approx((200 * 10 + 20 * 20) / 1e6)
    # set_prices wins over the file
    crashlab.set_prices({"mystery-model": {"input": 1.0, "output": 1.0}})
    run = _ask(RemoteOpenAI([text_response(1, "hello", model="mystery-model")]), "mystery-model")
    assert run.usage.cost_usd == pytest.approx(220 / 1e6)


def test_bad_prices_file_warns_and_is_ignored(monkeypatch, tmp_path):
    monkeypatch.setenv("CRASHLAB_PRICES", str(tmp_path / "missing.json"))
    with pytest.warns(RuntimeWarning, match="CRASHLAB_PRICES"):
        run = _ask(RemoteOpenAI([text_response(1, "hello", model="gpt-4o-mini")]))
    assert run.usage.cost_usd == pytest.approx((200 * 0.15 + 20 * 0.60) / 1e6)


def _refund(client, **record_kw):
    bot = __import__("examples.refund_bot.agent", fromlist=["run_agent"])
    with crashlab.record("refund", **record_kw):
        bot.run_agent("Refund A17", client=crashlab.wrap(client), model="gpt-4o-mini")


def test_budget_guard_stops_run_and_records_failure():
    # each fake call costs well under $0.001 at gpt-4o-mini prices; a tiny budget trips
    with pytest.raises(CircuitBreakerError, match="cost budget exceeded"):
        _refund(RemoteOpenAI(refund_script()), max_cost_usd=0.00001)
    run = crashlab.load("last")
    assert run.status == "error"
    assert run.outcome == "fail"
    assert any(f.kind == "budget" and f.stopped_run for f in run.findings)
    assert sum(1 for s in run.steps if s.operation == "chat") < 3  # stopped early


def test_budget_from_env(monkeypatch):
    monkeypatch.setenv("CRASHLAB_MAX_COST_USD", "0.00001")
    with pytest.raises(CircuitBreakerError, match="cost budget exceeded"):
        _refund(RemoteOpenAI(refund_script()))


def test_budget_not_exceeded_runs_normally():
    _refund(RemoteOpenAI(refund_script()), max_cost_usd=1.0)
    run = crashlab.load("last")
    assert run.status == "ok"
    assert not any(f.kind == "budget" for f in run.findings)


def test_bad_budget_rejected():
    with pytest.raises(ValueError, match="max_cost_usd"):
        crashlab.record("x", max_cost_usd=-1)
