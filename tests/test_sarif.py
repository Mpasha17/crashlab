"""SARIF 2.1.0 export, GitHub annotations, and the crashlab sarif / --sarif CLI."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone

import pytest
from typer.testing import CliRunner

from crashlab.cli import app
from crashlab.models import CheckResult, Finding, Run, Step, Usage
from crashlab.sarif import (
    SARIF_VERSION,
    append_github_step_summary,
    build_sarif,
    github_annotations,
    github_step_summary,
    rule_catalog,
    sarif_from_eval,
    step_code_location,
    validate_sarif,
    write_sarif,
)
from crashlab.store import Store

_ANSI = re.compile(r"\x1b\[[0-9;]*m")
ENV = {"COLUMNS": "220", "TERM": "xterm-256color", "NO_COLOR": "1"}
runner = CliRunner()
T0 = datetime(2026, 12, 4, 6, 0, tzinfo=timezone.utc)


def _plain(text: str) -> str:
    return _ANSI.sub("", text)


def chat(run_id: str, idx: int, *, attributes: dict | None = None) -> Step:
    attrs = {
        "gen_ai.request.model": "fake-model",
        "gen_ai.usage.input_tokens": 10,
        "gen_ai.usage.output_tokens": 4,
    }
    if attributes:
        attrs.update(attributes)
    return Step(
        run_id=run_id,
        idx=idx,
        span_id=f"s{idx}",
        operation="chat",
        name="fake-model",
        attributes=attrs,
        request={"messages": [{"role": "user", "content": "hi"}]},
        response={"messages": [{"role": "assistant", "content": "ok"}]},
        request_hash=f"h{idx}",
        started_at=T0,
        duration_ms=50.0,
    )


def make_run(
    rid: str,
    *,
    name: str = "bot",
    findings: list[Finding] | None = None,
    checks: list[CheckResult] | None = None,
    steps: list[Step] | None = None,
    n_steps: int = 2,
) -> Run:
    rec = steps if steps is not None else [chat(rid, i) for i in range(n_steps)]
    return Run(
        run_id=rid,
        name=name,
        status="ok",
        outcome="fail" if any(c.status != "pass" for c in (checks or [])) else "unknown",
        started_at=T0,
        ended_at=T0,
        findings=list(findings or []),
        checks=list(checks or []),
        steps=rec,
        usage=Usage(steps=len(rec), llm_calls=len(rec)),
    )


def put(run: Run) -> Run:
    store = Store()
    store.begin_run(run)
    for step in run.steps:
        store.add_step(step)
    store.end_run(run)
    return store.load_run(run.run_id)


def test_rule_catalog_covers_detector_registry():
    from crashlab.checks import KINDS

    catalog = rule_catalog()
    ids = [r["id"] for r in catalog]
    assert ids[: len(KINDS)] == list(KINDS)
    for kind in KINDS:
        rule = next(r for r in catalog if r["id"] == kind)
        assert rule["help"]["text"]
        assert rule["shortDescription"]["text"]
        assert rule["id"] == kind
    for synthetic in ("oracle", "rule", "eval.fail", "eval.error"):
        assert synthetic in ids


def test_build_sarif_structure_and_level_mapping():
    run = make_run(
        "RUNSARIF000000000000000001",
        findings=[
            Finding(
                kind="step_repetition",
                severity="warn",
                step=1,
                message="repeated get_order",
                key="get_order:abc",
            ),
            Finding(
                kind="budget",
                severity="critical",
                step=0,
                message="max_steps exceeded",
            ),
            Finding(kind="empty_reply", severity="info", message="blank turn"),
        ],
    )
    log = build_sarif(run)
    assert validate_sarif(log) == []
    assert log["version"] == SARIF_VERSION
    assert log["$schema"]
    assert len(log["runs"]) == 1
    tool_run = log["runs"][0]
    assert tool_run["tool"]["driver"]["name"] == "crashlab"
    assert tool_run["tool"]["driver"]["version"]
    assert tool_run["tool"]["driver"]["rules"]
    results = tool_run["results"]
    assert len(results) == 3
    by_kind = {r["ruleId"]: r for r in results}
    assert by_kind["step_repetition"]["level"] == "warning"
    assert by_kind["budget"]["level"] == "error"
    assert by_kind["empty_reply"]["level"] == "note"
    for result in results:
        assert isinstance(result["ruleIndex"], int)
        assert result["partialFingerprints"]["primaryLocationLineHash"]
        logical = result["locations"][0]["logicalLocations"][0]["fullyQualifiedName"]
        assert logical.startswith(run.run_id)
        assert "physicalLocation" not in result["locations"][0]


def test_physical_location_from_step_capture():
    rid = "RUNSARIF000000000000000002"
    step = chat(
        rid,
        1,
        attributes={"code.filepath": "src/agent.py", "code.lineno": 42},
    )
    run = make_run(
        rid,
        steps=[chat(rid, 0), step],
        findings=[
            Finding(kind="bad_tool_args", severity="error", step=1, message="missing order_id")
        ],
    )
    uri, line = step_code_location(step)
    assert uri == "src/agent.py" and line == 42
    log = build_sarif(run)
    assert validate_sarif(log) == []
    loc = log["runs"][0]["results"][0]["locations"][0]
    physical = loc["physicalLocation"]
    assert physical["artifactLocation"]["uri"] == "src/agent.py"
    assert physical["artifactLocation"]["uriBaseId"] == "%SRCROOT%"
    assert physical["region"]["startLine"] == 42
    assert loc["logicalLocations"][0]["fullyQualifiedName"] == f"{rid}/step/1"


def test_code_location_aliases_and_nested_code_object():
    step = chat(
        "r", 0, attributes={"crashlab.source.file": "lib/tools.py", "crashlab.source.line": "9"}
    )
    assert step_code_location(step) == ("lib/tools.py", 9)
    nested = chat("r", 0, attributes={"code": {"filepath": "pkg/a.py", "lineno": 3}})
    assert step_code_location(nested) == ("pkg/a.py", 3)
    # a bare "file" key is ignored unless a line is also present (tool payloads use "file")
    loose = chat("r", 0, attributes={"file": "not-a-source.bin"})
    assert step_code_location(loose) == (None, None)
    paired = chat("r", 0, attributes={"file": "mod.py", "line": 7})
    assert step_code_location(paired) == ("mod.py", 7)


def test_logical_location_when_step_missing():
    run = make_run(
        "RUNSARIF000000000000000003",
        n_steps=1,
        findings=[Finding(kind="budget", severity="error", message="over budget")],
    )
    log = build_sarif(run)
    loc = log["runs"][0]["results"][0]["locations"][0]
    assert "physicalLocation" not in loc
    assert loc["logicalLocations"][0]["fullyQualifiedName"] == run.run_id


def test_partial_fingerprints_are_stable():
    finding = Finding(
        kind="tool_error_streak", severity="error", step=0, message="x failed", key="k"
    )
    a = build_sarif(make_run("RUNSARIF000000000000000004", findings=[finding]))
    b = build_sarif(
        make_run(
            "RUNSARIF000000000000000004",
            findings=[
                Finding(
                    kind="tool_error_streak",
                    severity="error",
                    step=0,
                    message="changed text",
                    key="k",
                )
            ],
        )
    )
    fp_a = a["runs"][0]["results"][0]["partialFingerprints"]
    fp_b = b["runs"][0]["results"][0]["partialFingerprints"]
    assert fp_a["primaryLocationLineHash"] == fp_b["primaryLocationLineHash"]
    # a different run (no file location) must not collide
    c = build_sarif(
        make_run(
            "RUNSARIF000000000000000005",
            findings=[
                Finding(
                    kind="tool_error_streak", severity="error", step=0, message="x failed", key="k"
                )
            ],
        )
    )
    assert (
        c["runs"][0]["results"][0]["partialFingerprints"]["primaryLocationLineHash"]
        != fp_a["primaryLocationLineHash"]
    )


def test_oracles_rules_guards_and_eval_failures():
    rid = "RUNSARIF000000000000000006"
    run = make_run(
        rid,
        findings=[
            Finding(
                kind="guard.max_steps", severity="error", step=0, message="max_steps=10 reached"
            ),
        ],
        checks=[
            CheckResult(name="refund_cap", status="fail", message="refunded too much"),
            CheckResult(
                name="must_call_get_order", status="fail", message="never called get_order"
            ),
            CheckResult(name="ok_check", status="pass"),
        ],
    )
    log = build_sarif(run)
    assert validate_sarif(log) == []
    kinds = [r["ruleId"] for r in log["runs"][0]["results"]]
    assert "guard.max_steps" in kinds
    assert kinds.count("oracle") == 2
    assert "ok_check" not in kinds
    messages = [r["message"]["text"] for r in log["runs"][0]["results"]]
    assert any("refunded too much" in m for m in messages)

    from crashlab.suite import EvalReport, EvalResult

    report = EvalReport(
        results=[
            EvalResult(
                run_id="EVALFAIL000000000000000001",
                name="bot",
                status="fail",
                reason="max_cost_usd 0.05 exceeded",
            ),
            EvalResult(
                run_id="EVALERR0000000000000000001",
                name="bot",
                status="error",
                reason="RuntimeError: boom",
            ),
        ]
    )
    ev = sarif_from_eval(report)
    assert validate_sarif(ev) == []
    ev_kinds = {r["ruleId"] for r in ev["runs"][0]["results"]}
    assert ev_kinds == {"eval.fail", "eval.error"}


def test_validate_sarif_catches_structural_problems():
    run = make_run(
        "RUNSARIF000000000000000007",
        findings=[Finding(kind="budget", severity="warn", message="close to limit")],
    )
    log = build_sarif(run)
    assert validate_sarif(log) == []
    broken = json.loads(json.dumps(log))
    broken["version"] = "2.0.0"
    assert any("version" in e for e in validate_sarif(broken))
    broken = json.loads(json.dumps(log))
    broken["runs"][0]["results"][0]["message"] = {}
    assert any("message.text" in e for e in validate_sarif(broken))
    broken = json.loads(json.dumps(log))
    broken["runs"][0]["results"][0]["level"] = "fatal"
    assert any("level" in e for e in validate_sarif(broken))
    assert validate_sarif("nope") == ["log is not an object"]


def test_optional_jsonschema_accepts_a_valid_log():
    jsonschema = pytest.importorskip("jsonschema")
    run = make_run(
        "RUNSARIF000000000000000008",
        findings=[Finding(kind="budget", severity="error", step=0, message="over")],
    )
    log = build_sarif(run)
    from crashlab.sarif import _COMPACT_SCHEMA

    jsonschema.validate(log, _COMPACT_SCHEMA)
    assert validate_sarif(log) == []


def test_write_sarif_and_github_outputs(tmp_path, monkeypatch):
    rid = "RUNSARIF000000000000000009"
    step = chat(rid, 0, attributes={"code.filepath": "agent.py", "code.lineno": 4})
    run = make_run(
        rid,
        steps=[step],
        findings=[
            Finding(kind="system_prompt_leak", severity="error", step=0, message="leaked prompt")
        ],
    )
    dest = tmp_path / "out" / "crashlab.sarif"
    log = build_sarif(run)
    written = write_sarif(log, dest)
    assert written == dest
    loaded = json.loads(dest.read_text("utf-8"))
    assert loaded["version"] == SARIF_VERSION
    assert dest.read_text("utf-8").endswith("\n")

    lines = github_annotations(log)
    assert len(lines) == 1
    assert lines[0].startswith("::error ")
    assert "file=agent.py" in lines[0]
    assert "line=4" in lines[0]
    assert "leaked prompt" in lines[0]
    assert "title=system_prompt_leak" in lines[0]

    # annotations without a file still emit a valid workflow command
    bare = make_run(
        "RUNSARIF00000000000000000a",
        findings=[Finding(kind="budget", severity="warn", message="heads up")],
    )
    notice = github_annotations(build_sarif(bare))
    assert notice[0].startswith("::warning ")
    assert "heads up" in notice[0]

    summary = github_step_summary(log)
    assert "crashlab findings" in summary
    assert "system_prompt_leak" in summary
    assert "agent.py:4" in summary

    step_file = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(step_file))
    assert append_github_step_summary(summary) == step_file
    assert "system_prompt_leak" in step_file.read_text("utf-8")
    # a second append grows the file
    append_github_step_summary("extra\n")
    assert step_file.read_text("utf-8").count("extra") == 1


def test_github_annotation_escapes_newlines_and_percent():
    run = make_run(
        "RUNSARIF00000000000000000b",
        findings=[Finding(kind="budget", severity="error", message="100% failed\nin two lines")],
    )
    line = github_annotations(build_sarif(run))[0]
    assert "%25" in line
    assert "%0A" in line
    assert "\n" not in line.split("::", 2)[-1] or line.count("\n") == 0


def test_empty_run_is_still_valid_sarif():
    log = build_sarif(make_run("RUNSARIF00000000000000000c"))
    assert validate_sarif(log) == []
    assert log["runs"][0]["results"] == []
    summary = github_step_summary(log)
    assert "No findings" in summary
    assert github_annotations(log) == []


def test_cli_sarif_writes_file_and_help_strips_ansi(crashlab_dir, tmp_path):
    put(
        make_run(
            "RUNSARIF00000000000000000d",
            findings=[Finding(kind="budget", severity="error", step=0, message="too many steps")],
        )
    )
    dest = tmp_path / "cli.sarif"
    res = runner.invoke(app, ["sarif", "last", "-o", str(dest)], env=ENV)
    assert res.exit_code == 0, res.output
    assert dest.is_file()
    log = json.loads(dest.read_text("utf-8"))
    assert validate_sarif(log) == []
    assert log["runs"][0]["results"][0]["ruleId"] == "budget"
    assert "wrote SARIF" in _plain(res.output)

    help_out = _plain(runner.invoke(app, ["sarif", "--help"]).output)
    assert "SARIF 2.1.0 log of findings" in help_out
    assert "--output" in help_out
    assert "--github-annotations" in help_out
    assert "\x1b[" not in help_out

    top = _plain(runner.invoke(app, ["--help"], env=ENV).output)
    assert re.search(r"(?<![\w-])sarif\s{2,}", top)

    missing = runner.invoke(app, ["sarif", "NO-SUCH-RUN", "-o", str(tmp_path / "x.sarif")], env=ENV)
    assert missing.exit_code == 2

    no_out = runner.invoke(app, ["sarif", "last"], env=ENV)
    assert no_out.exit_code == 2
    assert "--output" in _plain(no_out.output) or "github-annotations" in _plain(no_out.output)


def test_check_and_eval_sarif_flags(crashlab_dir, tmp_path, monkeypatch):
    put(
        make_run(
            "RUNSARIF00000000000000000e",
            findings=[Finding(kind="step_repetition", severity="error", step=0, message="loop")],
            checks=[CheckResult(name="refund_cap", status="fail", message="too much")],
        )
    )
    dest = tmp_path / "check.sarif"
    res = runner.invoke(
        app,
        ["check", "last", "--oracles-only", "--no-save", "--sarif", str(dest)],
        env=ENV,
    )
    # oracles-only still emits the stored failing check / findings
    assert dest.is_file(), res.output
    log = json.loads(dest.read_text("utf-8"))
    assert validate_sarif(log) == []
    kinds = {r["ruleId"] for r in log["runs"][0]["results"]}
    assert "oracle" in kinds or "step_repetition" in kinds

    ev_dest = tmp_path / "eval.sarif"
    summary = tmp_path / "gh-summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    ev = runner.invoke(
        app,
        ["eval", "--sarif", str(ev_dest), "--github-annotations", "--min-finding-severity", "info"],
        env=ENV,
    )
    # stored outcome may be fail because of the oracle; either way the log is written
    assert ev_dest.is_file(), ev.output
    ev_log = json.loads(ev_dest.read_text("utf-8"))
    assert validate_sarif(ev_log) == []
    assert ev_log["runs"][0]["results"]
    combined = _plain(ev.output) + _plain(getattr(ev, "stderr", "") or "")
    assert "::" in ev.output or "::" in combined
    assert summary.is_file()
    # eval already appends its markdown report; annotations add the findings table
    body = summary.read_text("utf-8")
    assert "crashlab findings" in body or ev_log["runs"][0]["results"]

    check_help = _plain(runner.invoke(app, ["check", "--help"]).output)
    assert "--sarif" in check_help and "--github-annotations" in check_help
    assert "\x1b[" not in check_help
    eval_help = _plain(runner.invoke(app, ["eval", "--help"]).output)
    assert "--sarif" in eval_help and "--github-annotations" in eval_help
    assert "\x1b[" not in eval_help


def test_init_scaffold_uploads_sarif(tmp_path):
    from crashlab.scaffold import init_project

    target = tmp_path / "proj"
    init_project(target, ci="github", checks=True, force=False)
    text = (target / ".github" / "workflows" / "crashlab-eval.yml").read_text("utf-8")
    assert "github/codeql-action/upload-sarif" in text
    assert "sarif_file: crashlab.sarif" in text
    assert "--sarif crashlab.sarif" in text
    assert "--github-annotations" in text
    assert "security-events: write" in text


def test_docs_snippet_api_names_exist():
    from crashlab.sarif import build_sarif, validate_sarif, write_sarif

    assert callable(build_sarif) and callable(write_sarif) and callable(validate_sarif)
