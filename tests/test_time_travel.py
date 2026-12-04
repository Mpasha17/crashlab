"""Time-travel debugging (crashlab.timetravel): fork at step N, edit that step (LLM
response, tool result, prompt, params), continue live or on a stand-in; what-if batches,
fork lineage and fork diffs. Fake clients only (no network, no keys)."""

from __future__ import annotations

import json
import re

import pytest
from typer.testing import CliRunner

import crashlab
from crashlab import timetravel as TT
from crashlab.cli import app
from crashlab.replay import DivergenceError, ForkError
from tests import replay_agents as ag
from tests.fakes import (
    FakeAnthropic,
    FakeOpenAI,
    a_text,
    responses_text,
    text_response,
)


@pytest.fixture(autouse=True)
def _reset():
    ag.reset()
    yield
    ag.reset()


def _record(**knobs):
    ag.KNOBS.update(knobs)
    ag.mini("t")
    src = crashlab.load("last")
    ag.reset()
    return src


def _live(*responses, **knobs):
    ag.KNOBS.update(knobs)
    ag.KNOBS["script"] = list(responses)


def _plain(text: str) -> str:
    return re.sub(r"\x1b\[[0-9;]*m", "", text)


def _cli(*args: str):
    res = CliRunner().invoke(app, list(args), env={"COLUMNS": "200", "NO_COLOR": "1"})
    res.plain = _plain(res.output)  # type: ignore[attr-defined]
    return res


# --- response edits ---------------------------------------------------------------------


def test_response_edit_at_last_llm_step_runs_offline_and_links_the_child():
    src = _record()
    child = crashlab.fork(src, at=2, edit="I could not find that.")
    assert child.output == "I could not find that."
    assert [s.source for s in child.steps] == ["cassette", "cassette", "patched"]
    assert (child.forked_from, child.fork_step) == (src.run_id, 2)
    assert child.steps[2].attributes["crashlab.fork.response_override"] == "edit"
    assert child.steps[2].response["finish_reason"] == "stop"
    assert "time-travel" in child.tags and "fork" in child.tags
    assert child.patch_description == 'response at step 2: "I could not find that."'
    assert ag.CLIENTS[-1].calls == []  # nothing reached the model
    again = crashlab.load(child.run_id)
    assert again.steps[2].response == child.steps[2].response


def test_response_edit_with_tool_calls_steers_the_agent_then_goes_live():
    src = _record()
    _live(text_response(5, "live end"), key_from_model=True)
    child = TT.fork(
        src,
        at=0,
        edit={"response": None, "tool_calls": [{"name": "lookup", "arguments": {"key": "zz"}}]},
    )
    assert child.output == "live end"
    assert [s.source for s in child.steps] == ["patched", "live", "live"]
    assert child.steps[1].args == {"key": "zz"}  # the agent followed the edited tool call
    assert ag.CALLS["lookup"] == 1  # new arguments: the tool ran live
    assert len(ag.CLIENTS[-1].calls) == 1  # only step 2 went to the (fake) model


def test_response_edit_on_a_tool_step_is_refused():
    src = _record()
    with pytest.raises(ForkError, match="needs an LLM step"):
        TT.fork(src, at=1, edit={"response": "x"})
    with pytest.raises(ForkError, match="needs a tool step"):
        TT.fork(src, at=0, edit={"tool_result": {}})
    with pytest.raises(ForkError, match="unknown edit key"):
        TT.fork(src, at=0, edit={"nope": 1})
    with pytest.raises(ForkError, match="out of range"):
        TT.fork(src, at=9, edit="x")
    with pytest.raises(ForkError, match="pass the fork step"):
        TT.fork(src, edit="x")


def test_string_edit_at_a_tool_step_is_the_tool_result():
    src = _record()
    _live(text_response(3, "after"))
    child = TT.fork(src, at=1, edit="<html>502 Bad Gateway</html>")
    assert child.steps[1].response == {"result": "<html>502 Bad Gateway</html>"}
    assert child.steps[1].source == "patched" and ag.CALLS["lookup"] == 0
    assert child.output == "after"
    assert any(f.kind == "suspicious_tool_result" for f in child.findings)


def test_prefix_divergence_still_raises():
    src = _record()
    ag.KNOBS["system"] = "changed"
    with pytest.raises(DivergenceError):
        TT.fork(src, at=2, edit="x")


# --- other edits + stand-ins --------------------------------------------------------------


def test_system_and_params_edit_with_parent_stand_in_is_fully_offline():
    src = _record()
    child = TT.fork(
        src, at=0, edit={"system_append": "Be kind.", "params": {"temperature": 0}}, live=False
    )
    assert child.output == "done"  # the parent's replies, served by the stand-in
    assert child.steps[0].request["system"] == "be brief\nBe kind."
    assert child.steps[0].request["params"]["temperature"] == 0
    assert [s.source for s in child.steps] == ["patched", "cassette", "patched"]
    assert child.steps[2].attributes["crashlab.fork.response_override"] == "stand-in"
    assert ag.CLIENTS[-1].calls == []


def test_message_edit_and_custom_responder():
    src = _record()
    seen = []

    def responder(req: TT.StandInRequest):
        seen.append((req.step, req.api, req.parent_step is not None))
        if req.step == 0:
            return {"tool_calls": [{"name": "lookup", "arguments": {"key": "abc"}}]}
        return TT.Response(text="stand-in says hi")

    child = TT.fork(src, at=0, edit={"messages": {0: "a different task"}}, responder=responder)
    assert child.steps[0].request["messages"][0]["parts"][0]["content"] == "a different task"
    assert child.output == "stand-in says hi"
    assert seen == [(0, "openai.chat.completions", True), (2, "openai.chat.completions", True)]
    assert ag.CALLS["lookup"] == 0  # identical call: served from the parent's cassette


def test_responder_none_lets_the_call_go_live():
    src = _record()
    _live(text_response(8, "from live"))
    child = TT.fork(src, at=1, edit={"tool_result": {"v": 1}}, responder=lambda req: None)
    assert child.output == "from live" and child.steps[2].source == "live"


def test_parent_stand_in_without_a_recorded_llm_step_errors():
    src = _record()
    ag.KNOBS["extra_call"] = True  # the fork makes one LLM call more than the parent did
    with pytest.raises(ForkError, match="no recorded LLM response at step 3"):
        TT.fork(src, at=2, edit="edited", live=False)


def test_unknown_stand_in_name():
    src = _record()
    with pytest.raises(ForkError, match="unknown stand-in"):
        TT.fork(src, at=0, responder="bogus")


def test_anthropic_and_responses_response_edits():
    def claude(client):
        with crashlab.record("claude") as run:
            a = client.messages.create(
                model="claude-x", max_tokens=10, messages=[{"role": "user", "content": "hi"}]
            )
            b = client.messages.create(
                model="claude-x", max_tokens=10, messages=[{"role": "user", "content": "again"}]
            )
            run.output = [a.content[-1].text, b.content[-1].text]

    claude(crashlab.wrap(FakeAnthropic([a_text(1, "one"), a_text(2, "two")])))
    src = crashlab.load("last")
    live = FakeAnthropic([a_text(3, "live two")])
    child = TT.fork(src, at=0, edit="edited one", fn=lambda: claude(crashlab.wrap(live)))
    assert child.output == ["edited one", "live two"]
    assert child.steps[0].response["finish_reason"] == "stop"
    assert len(live.calls) == 1

    def resp(client):
        with crashlab.record("resp") as run:
            r = client.responses.create(model="gpt-x", input="hi")
            run.output = r["output"][0]["content"][0]["text"]

    resp(crashlab.wrap(FakeOpenAI([responses_text(1, "a")])))
    src2 = crashlab.load("last")
    child2 = TT.fork(src2, at=0, edit="b", fn=lambda: resp(crashlab.wrap(FakeOpenAI([]))))
    assert child2.output == "b"


def test_anthropic_tool_call_edit():
    def claude(client):
        with crashlab.record("claude-tools") as run:
            a = client.messages.create(
                model="claude-x", max_tokens=10, messages=[{"role": "user", "content": "hi"}]
            )
            run.output = [b.type for b in a.content]

    claude(crashlab.wrap(FakeAnthropic([a_text(1, "plain")])))
    src = crashlab.load("last")
    child = TT.fork(
        src,
        at=0,
        edit={"tool_calls": [{"name": "get_order", "arguments": {"id": "7"}}]},
        fn=lambda: claude(crashlab.wrap(FakeAnthropic([]))),
    )
    assert child.output == ["tool_use"]
    assert child.steps[0].response["tool_calls"][0]["name"] == "get_order"


# --- what-if, lineage, diff -------------------------------------------------------------------


def test_what_if_batch_grades_every_child():
    src = _record()
    batch = TT.what_if(
        src,
        at=2,
        edits={"refuse": "no", "agree": "done", "bad": {"tool_result": 1}},
        check=lambda r: r.output == "done",
    )
    assert [r.label for r in batch.rows] == ["refuse", "agree", "bad"]
    assert [r.passed for r in batch.rows] == [False, True, False]
    assert batch.rows[2].run is None and "needs a tool step" in batch.rows[2].error
    assert batch.summary().endswith("1/3 pass (agree)")
    tag = f"what-if:{src.run_id}:2"
    assert tag in crashlab.load(batch.rows[0].run.run_id).tags
    d = batch.to_dict()
    assert d["passed"] == 1 and d["rows"][1]["output"] == "done"


def test_what_if_default_verdict_and_list_edits():
    src = _record()
    batch = crashlab.what_if(src, at=1, edits=[{"tool_result": {"v": 1}}], live=False)
    assert batch.rows[0].label == "edit-1" and batch.rows[0].passed is True
    with pytest.raises(ForkError):
        TT.what_if(src, at=1, edits=[])


def test_lineage_and_fork_diff():
    src = _record()
    a = TT.fork(src, at=2, edit="first")
    b = TT.fork(a, at=2, edit="second")
    root = TT.lineage(b)
    assert root.run_id == src.run_id
    assert [n.run_id for n in root.walk()] == [src.run_id, a.run_id, b.run_id]
    assert root.children[0].fork_step == 2
    assert root.children[0].description == 'response at step 2: "first"'
    d = TT.fork_diff(b)
    assert d.parent.run_id == a.run_id
    assert d.diff.first_divergence == 2
    out = d.to_dict()
    assert out["child"] == b.run_id and out["fork_step"] == 2
    assert "| " in d.markdown() and "<html" in d.html().lower()
    with pytest.raises(ForkError, match="not a fork"):
        TT.fork_diff(src)


def test_crashlab_fork_keeps_the_old_signature():
    src = _record()
    _live(text_response(9, "later"))
    br = crashlab.fork(src, at_step=2)
    assert br.output == "later" and br.fork_step == 2
    with pytest.raises(ForkError, match="differ"):
        crashlab.fork(src, at_step=1, at=2)


# --- CLI ---------------------------------------------------------------------------------------


def test_cli_set_response_json():
    src = _record()
    res = _cli("fork", src.run_id, "--at", "2", "--set-response", "cli says hi", "--json")
    assert res.exit_code == 0, res.output
    data = json.loads(res.output)
    assert data["output"] == "cli says hi" and data["fork_step"] == 2
    assert data["parent"] == src.run_id


def test_cli_set_tool_result_with_stand_in():
    src = _record()
    res = _cli(
        "fork", src.run_id, "--at", "1", "--set-tool-result", '{"v": 2}', "--stand-in", "parent"
    )
    assert res.exit_code == 0, res.output
    assert "tool result at step 1" in res.plain and "fork run" in res.plain


def test_cli_what_if_batch_table_and_json():
    src = _record()
    res = _cli("fork", src.run_id, "--at", "2", "--set-response", "a", "--set-response", "b")
    assert res.exit_code == 0, res.output
    assert "what-if at step 2" in res.plain and "response-2" in res.plain
    res = _cli(
        "fork", src.run_id, "--at", "2", "--set-response", "a", "--set-response", "b", "--json"
    )
    data = json.loads(res.output)
    assert data["total"] == 2 and [r["output"] for r in data["rows"]] == ["a", "b"]


def test_cli_tree_and_diff():
    src = _record()
    child = TT.fork(src, at=2, edit="tree me")
    res = _cli("fork", "tree", child.run_id)
    assert res.exit_code == 0, res.output
    assert src.run_id in res.plain and child.run_id in res.plain and "@ step 2" in res.plain
    assert "1 fork(s)" in res.plain
    tree = json.loads(_cli("fork", "tree", src.run_id, "--json").output)
    assert tree["children"][0]["run_id"] == child.run_id
    res = _cli("fork", "diff", child.run_id)
    assert res.exit_code == 0, res.output
    assert "at step 2" in res.plain and "first divergence at step 2" in res.plain
    data = json.loads(_cli("fork", "diff", child.run_id, "--json").output)
    assert data["parent"] == src.run_id
    bad = _cli("fork", "diff", src.run_id)
    assert bad.exit_code == 2 and "not a fork" in bad.plain


def test_cli_errors_and_dry_run():
    src = _record()
    assert _cli("fork", src.run_id).exit_code == 2  # --at is required
    res = _cli("fork", src.run_id, "--at", "1", "--set-response", "x")
    assert res.exit_code == 2 and "needs an LLM step" in res.plain
    res = _cli("fork", src.run_id, "--at", "2", "--set-response", "x", "--dry-run", "--json")
    assert res.exit_code == 0 and json.loads(res.output)["edits"][0]["label"] == "response-1"
    assert len(crashlab.Store().list_runs(limit=None)) == 1  # dry run: nothing forked
    res = _cli("fork", src.run_id, "--at", "2", "--live", "--stand-in", "parent")
    assert res.exit_code == 2
    assert _cli("fork", "diff", "nope-run").exit_code == 1


def test_fork_help_mentions_time_travel():
    res = _cli("fork", "--help")
    assert res.exit_code == 0
    text = res.plain
    assert "Time travel" in text and "--set-response" in text and "--set-tool-result" in text
    assert "--stand-in" in text and "--json" in text


def _delta_text(choice) -> str:
    # recorded fakes yield dicts; replay yields real SDK chunk objects when openai is installed
    if isinstance(choice, dict):
        return choice["delta"].get("content") or ""
    return choice.delta.content or ""


def test_streamed_response_edit_is_rechunked():
    from tests.fakes import chunks_for_text

    def streamed(client):
        with crashlab.record("stream") as run:
            s = client.chat.completions.create(
                model="m", stream=True, messages=[{"role": "user", "content": "u"}]
            )
            run.output = "".join(_delta_text(c.choices[0]) for c in s if c.choices)

    streamed(crashlab.wrap(FakeOpenAI([chunks_for_text("original text")])))
    src = crashlab.load("last")
    live = FakeOpenAI([])
    child = TT.fork(src, at=0, edit="new streamed!", fn=lambda: streamed(crashlab.wrap(live)))
    assert child.output == "new streamed!" and child.steps[0].source == "patched"
    assert live.calls == []
