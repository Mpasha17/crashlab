"""Regression tests for the 6 dogfood bugs."""

from __future__ import annotations

import asyncio
import importlib
import json
import os
import sys
import types
from typing import Any

import pytest
from typer.testing import CliRunner

import crashlab
from crashlab.checks import ChecksConfig, evaluate
from crashlab.cli import app
from crashlab.models import Run, Step
from crashlab.replay.divergence import DivergenceError
from crashlab.replay.engine import Replayer

inst_mod = importlib.import_module("crashlab.integrations.instrument")

runner = CliRunner()


# --- Bug 1: instrument() with google.genai read-only Client.models property ------------


def _install_readonly_genai(*, with_models_submodule: bool) -> tuple[types.ModuleType, list[str]]:
    """Install a fake google.genai whose Client.models and Client.aio are read-only properties."""
    calls: list[str] = []

    class FakeResp:
        def __init__(self, text: str) -> None:
            self.text = text
            self.candidates = [{"content": {"role": "model", "parts": [{"text": text}]}}]
            self.usage_metadata = {"prompt_token_count": 5, "candidates_token_count": 3}

    class Models:
        def __init__(self) -> None:
            self._api_client = None

        def generate_content(self, *, model: str, contents: Any, **kwargs: Any) -> Any:
            calls.append(f"sync:{model}")
            return FakeResp(f"reply:{model}")

        def generate_content_stream(self, *, model: str, contents: Any, **kwargs: Any) -> Any:
            calls.append(f"stream:{model}")
            yield FakeResp("chunk1 ")
            yield FakeResp("chunk2")

    class AsyncModels:
        def __init__(self) -> None:
            self._api_client = None

        async def generate_content(self, *, model: str, contents: Any, **kwargs: Any) -> Any:
            calls.append(f"async:{model}")
            return FakeResp(f"async-reply:{model}")

    class AsyncClient:
        def __init__(self) -> None:
            self._models = AsyncModels()

        @property
        def models(self) -> AsyncModels:
            return self._models

    class Client:
        def __init__(self, api_key: str | None = None) -> None:
            self._models = Models()
            self._aio = AsyncClient()

        @property
        def models(self) -> Models:
            return self._models

        @property
        def aio(self) -> AsyncClient:
            return self._aio

    pkg = types.ModuleType("google")
    mod = types.ModuleType("google.genai")
    mod.Client = Client  # type: ignore[attr-defined]
    mod.AsyncClient = AsyncClient  # type: ignore[attr-defined]
    pkg.genai = mod  # type: ignore[attr-defined]
    sys.modules["google"] = pkg
    sys.modules["google.genai"] = mod

    if with_models_submodule:
        mmod = types.ModuleType("google.genai.models")
        mmod.Models = Models  # type: ignore[attr-defined]
        mmod.AsyncModels = AsyncModels  # type: ignore[attr-defined]
        mod.models = mmod  # type: ignore[attr-defined]
        sys.modules["google.genai.models"] = mmod
    else:
        sys.modules.pop("google.genai.models", None)

    return mod, calls


def _cleanup_fake_genai() -> None:
    inst_mod._reset()
    for name in ("google.genai.models", "google.genai", "google"):
        sys.modules.pop(name, None)


def test_bug1_instrument_genai_class_level_sync_async_and_stream(crashlab_dir):
    try:
        genai, _ = _install_readonly_genai(with_models_submodule=True)
        orig_sync = genai.models.Models.__dict__["generate_content"]
        orig_async = genai.models.AsyncModels.__dict__["generate_content"]

        # Client constructed BEFORE instrument() is also recorded via class-level patch
        pre_client = genai.Client(api_key="test")
        with crashlab.instrument(providers=["google_genai"]):
            client = genai.Client(api_key="test")
            with crashlab.record("genai-inst") as run:
                r1 = client.models.generate_content(model="gemini-2.5-flash", contents="hi")
                r2 = pre_client.models.generate_content(model="gemini-2.5-flash", contents="hi2")
                chunks = list(
                    client.models.generate_content_stream(model="gemini-2.5-flash", contents="s")
                )
                r3 = asyncio.run(
                    client.aio.models.generate_content(model="gemini-2.5-flash", contents="a")
                )
                # Explicit wrap() while instrumented must not double-record
                wrapped = crashlab.wrap(genai.Client(api_key="test"))
                r4 = wrapped.models.generate_content(model="gemini-2.5-flash", contents="w")

        assert r1.text == "reply:gemini-2.5-flash"
        assert r2.text == "reply:gemini-2.5-flash"
        assert "".join(c.text for c in chunks) == "chunk1 chunk2"
        assert r3.text == "async-reply:gemini-2.5-flash"
        assert r4.text == "reply:gemini-2.5-flash"
        loaded = crashlab.load(run.run_id)
        assert len(loaded.steps) == 5
        assert all(s.operation == "chat" for s in loaded.steps)
        assert all(s.attributes["gen_ai.provider.name"] == "google_genai" for s in loaded.steps)
        # uninstrument restores original class methods
        assert genai.models.Models.__dict__["generate_content"] is orig_sync
        assert genai.models.AsyncModels.__dict__["generate_content"] is orig_async
    finally:
        _cleanup_fake_genai()


def test_bug1_instrument_genai_readonly_property_without_models_submodule(crashlab_dir):
    try:
        genai, _ = _install_readonly_genai(with_models_submodule=False)
        with crashlab.instrument(providers=["google_genai"]):
            client = genai.Client(api_key="test")
            with crashlab.record("genai-prop") as run:
                r = client.models.generate_content(model="gemini-2.5-flash", contents="hello")
        assert r.text == "reply:gemini-2.5-flash"
        loaded = crashlab.load(run.run_id)
        assert len(loaded.steps) == 1
        assert loaded.steps[0].operation == "chat"
    finally:
        _cleanup_fake_genai()


# --- Bug 2: clearer replay divergence message for length delta & provider change -------


def test_bug2_divergence_reports_length_delta_and_provider_change():
    rec_prompt = "evidence: " + ("a" * 14000)
    rep_prompt = "evidence: " + ("a" * 14000) + ("b" * 32000)
    step = Step(
        run_id="01REC0000000000000000000000",
        idx=0,
        span_id="s0",
        operation="chat",
        name="openai/gpt-oss-20b",
        request={
            "messages": [{"role": "user", "parts": [{"type": "text", "content": rec_prompt}]}]
        },
        request_hash="hash-recorded",
        attributes={"server.address": "api.groq.com", "gen_ai.provider.name": "openai"},
    )
    src = Run(run_id=step.run_id, name="repolore-ask", status="ok", steps=[step])
    rp = Replayer(src)

    with pytest.raises(DivergenceError) as exc_info:
        rp.match(
            0,
            "chat",
            "openai/gpt-oss-20b",
            {"messages": [{"role": "user", "parts": [{"type": "text", "content": rep_prompt}]}]},
            "hash-replay",
            attributes={"server.address": "openrouter.ai", "gen_ai.provider.name": "openai"},
        )
    msg = str(exc_info.value)
    assert "14,010 chars vs replay 46,010 chars" in msg
    assert "+32,000" in msg
    assert "api.groq.com" in msg and "openrouter.ai" in msg
    assert "different provider/endpoint" in msg


# --- Bug 3: crashlab diagnose falls back to heuristic when no model or API key ---------


def _make_failed_run(crashlab_dir) -> Run:
    @crashlab.tool
    def boom(x: int) -> int:
        raise ValueError(f"bad {x}")

    with pytest.raises(ValueError), crashlab.record("diag-fallback") as run:
        boom(1)
    return run


def test_bug3_cli_diagnose_falls_back_without_model(crashlab_dir, monkeypatch):
    _make_failed_run(crashlab_dir)
    monkeypatch.delenv("CRASHLAB_DIAGNOSER_MODEL", raising=False)
    res = runner.invoke(app, ["diagnose"])
    assert res.exit_code == 0, res.output
    assert "no diagnoser model configured" in res.output
    assert "heuristic" in res.output.lower()


def test_bug3_cli_diagnose_falls_back_without_api_key(crashlab_dir, monkeypatch):
    _make_failed_run(crashlab_dir)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("CRASHLAB_DIAGNOSER_API_KEY", raising=False)
    monkeypatch.delenv("CRASHLAB_DIAGNOSER_BASE_URL", raising=False)
    res = runner.invoke(app, ["diagnose", "--model", "gpt-4o-mini"])
    assert res.exit_code == 0, res.output
    assert "no API key configured" in res.output
    assert "heuristic" in res.output.lower()


def test_bug3_cli_diagnose_json_stays_valid_on_fallback(crashlab_dir, monkeypatch):
    _make_failed_run(crashlab_dir)
    monkeypatch.delenv("CRASHLAB_DIAGNOSER_MODEL", raising=False)
    res = runner.invoke(app, ["diagnose", "--json"])
    assert res.exit_code == 0, res.output
    # Click/Typer CliRunner may mix stderr into output unless split; check JSON object parses
    text = res.output
    json_start = text.index("{")
    parsed = json.loads(text[json_start:])
    assert parsed["model"] == "heuristic"


# --- Bug 4: stale running runs marked interrupted; step counts consistent --------------


def test_bug4_stale_running_run_marked_interrupted_and_step_counts_match(crashlab_dir):
    store = crashlab.Store()
    # Pick a PID that is guaranteed not to exist
    dead_pid = 999_999_999
    run = Run(
        run_id="01STALERUN0000000000000000",
        name="timed-out-agent",
        status="running",
        env={"pid": dead_pid},
    )
    store.begin_run(run)
    for i in range(4):
        store.add_step(
            Step(
                run_id=run.run_id,
                idx=i,
                span_id=f"s{i}",
                operation="execute_tool",
                name="search",
                request={"args": {"q": f"q{i}"}},
                request_hash=f"h{i}",
                response={"result": "ok"},
            )
        )

    # list_runs reconciles stale running run -> interrupted with consistent step count
    rows = store.list_runs()
    assert len(rows) == 1
    assert rows[0]["status"] == "interrupted"
    assert rows[0]["steps"] == 4

    # load_run and run.json agree with ls
    loaded = store.load_run(run.run_id)
    assert loaded.status == "interrupted"
    assert loaded.usage.steps == 4
    assert loaded.usage.tool_calls == 4
    assert len(loaded.steps) == 4

    on_disk = json.loads((store.run_dir(run.run_id) / "run.json").read_text("utf-8"))
    assert on_disk["status"] == "interrupted"
    assert on_disk["usage"]["steps"] == 4


def test_bug4_live_running_run_stays_running_with_consistent_step_count(crashlab_dir):
    store = crashlab.Store()
    run = Run(
        run_id="01LIVERUN00000000000000000",
        name="live-agent",
        status="running",
        env={"pid": os.getpid()},
    )
    store.begin_run(run)
    store.add_step(
        Step(
            run_id=run.run_id,
            idx=0,
            span_id="s0",
            operation="execute_tool",
            name="ping",
            request={"args": {}},
            request_hash="h0",
            response={"result": "pong"},
        )
    )
    rows = store.list_runs()
    assert rows[0]["status"] == "running"
    assert rows[0]["steps"] == 1
    loaded = store.load_run(run.run_id)
    assert loaded.status == "running"
    assert loaded.usage.steps == 1


# --- Bug 5: bound method tool args drop self/cls receiver ------------------------------


def test_bug5_bound_method_tool_drops_receiver_from_args(crashlab_dir):
    class Toolbox:
        def __init__(self, secret_state: str) -> None:
            self.secret_state = secret_state

        @crashlab.tool
        def search(self, query: str) -> str:
            return f"{self.secret_state}:{query}"

        @crashlab.tool
        def custom_receiver(tb, query: str) -> str:  # noqa: N805
            return f"{tb.secret_state}:{query}"

        @crashlab.tool
        def varargs_method(*args: Any, **kwargs: Any) -> str:
            return f"{args[0].secret_state}:{args[1]}"

        @crashlab.tool
        @classmethod
        def cls_tool(cls, x: int) -> str:
            return f"{cls.__name__}:{x}"

        def plain_method(self, query: str) -> str:
            return f"{self.secret_state}:{query}"

    tb = Toolbox("huge-state")
    bound_wrapped = crashlab.tool(tb.plain_method)

    with crashlab.record("bound-tools") as run:
        assert tb.search("q1") == "huge-state:q1"
        assert tb.custom_receiver("q2") == "huge-state:q2"
        assert tb.varargs_method("q3") == "huge-state:q3"
        assert Toolbox.cls_tool(7) == "Toolbox:7"
        assert bound_wrapped("q4") == "huge-state:q4"

    loaded = crashlab.load(run.run_id)
    assert len(loaded.steps) == 5
    for step in loaded.steps:
        dumped = json.dumps(step.request)
        assert "huge-state" not in dumped, f"receiver leaked in {step.name}: {step.request}"
    assert loaded.steps[0].request["args"] == {"query": "q1"}
    assert loaded.steps[1].request["args"] == {"query": "q2"}
    assert loaded.steps[2].request["args"] == {"args": ["q3"]}
    assert loaded.steps[3].request["args"] == {"x": 7}
    assert loaded.steps[4].request["args"] == {"query": "q4"}


# --- Bug 6: no_llm_calls hint mentions instrument(httpx=True) --------------------------


def test_bug6_no_llm_calls_hint_mentions_instrument_httpx():
    run = Run(
        run_id="01NOLLM0000000000000000000",
        name="httpx-agent",
        status="ok",
        steps=[
            Step(
                run_id="01NOLLM0000000000000000000",
                idx=0,
                span_id="s0",
                operation="execute_tool",
                name="search",
                request={"args": {"q": "hi"}},
                request_hash="h0",
                response={"result": "ok"},
            )
        ],
    )
    findings = [f for f in evaluate(run, ChecksConfig()) if f.kind == "no_llm_calls"]
    assert len(findings) == 1
    assert "instrument(httpx=True)" in findings[0].message
