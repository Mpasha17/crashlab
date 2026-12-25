"""``crashlab ci-summary`` and the scripts behind the crashlab GitHub Action."""

from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from crashlab.cli import app
from crashlab.cli_ci_summary import MARKER, parse_junit, render_markdown

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
runner = CliRunner()

JUNIT = """<?xml version="1.0" encoding="utf-8"?>
<testsuites><testsuite name="pytest" errors="0" failures="1" skipped="1" tests="3">
<testcase classname="tests.crashlab.test_a" name="test_a_reproduces" time="0.1" />
<testcase classname="tests.crashlab.test_a" name="test_a_fix_keeps_passing" time="0.1">
<failure message="AssertionError: expected pass | got fail">trace</failure></testcase>
<testcase classname="tests.crashlab.test_b" name="test_b" time="0.0">
<skipped message="no sdk" /></testcase>
</testsuite></testsuites>
"""


def test_parse_junit_counts(tmp_path: Path) -> None:
    p = tmp_path / "j.xml"
    p.write_text(JUNIT, "utf-8")
    s = parse_junit(p)
    assert s.total == 3
    assert s.count("passed") == 1
    assert s.count("failed") == 1
    assert s.count("skipped") == 1
    assert s.bad == 1


def test_render_markdown_lists_failures(tmp_path: Path) -> None:
    p = tmp_path / "j.xml"
    p.write_text(JUNIT, "utf-8")
    md = render_markdown(junit=parse_junit(p), mode="pytest", exit_code=1)
    assert md.startswith(MARKER)
    assert "crashlab: failed" in md
    assert "### Failures" in md
    assert "test_a_fix_keeps_passing" in md
    assert "expected pass \\| got fail" in md


def test_render_markdown_passed_and_eval_body() -> None:
    md = render_markdown(eval_markdown="# crashlab eval\n\n**2 passed**\n", exit_code=0)
    assert "crashlab: passed" in md
    assert "## crashlab eval" in md  # demoted one level under the action heading


def test_cli_writes_output(tmp_path: Path) -> None:
    p = tmp_path / "j.xml"
    p.write_text(JUNIT, "utf-8")
    out = tmp_path / "sub" / "summary.md"
    res = runner.invoke(
        app,
        ["ci-summary", "--junit", str(p), "--mode", "pytest", "--exit-code", "1", "-o", str(out)],
    )
    assert res.exit_code == 0, res.output
    text = out.read_text("utf-8")
    assert text.startswith(MARKER)
    assert "1 failed" in text


def test_cli_stdout_and_errors(tmp_path: Path) -> None:
    res = runner.invoke(app, ["ci-summary"])
    assert res.exit_code == 2
    bad = tmp_path / "bad.xml"
    bad.write_text("<not xml", "utf-8")
    res = runner.invoke(app, ["ci-summary", "--junit", str(bad)])
    assert res.exit_code == 2
    res = runner.invoke(app, ["ci-summary", "--exit-code", "0"])
    assert res.exit_code == 0
    assert "passed" in res.output


def test_action_yml_declares_inputs() -> None:
    yaml = pytest.importorskip("yaml")
    data = yaml.safe_load((ROOT / "action.yml").read_text("utf-8"))
    for key in ("version", "path", "mode", "command", "fail-on-regression", "sarif", "comment"):
        assert key in data["inputs"], key
    assert data["inputs"]["version"]["default"] == "latest"
    assert data["runs"]["using"] == "composite"
    for script in ("action_install.sh", "action_run.sh", "action_comment.sh"):
        assert (SCRIPTS / script).exists()


def _env(tmp_path: Path, **extra: str) -> dict[str, str]:
    env = dict(os.environ)
    for key in list(env):
        if key.startswith(("INPUT_", "GITHUB_")):
            env.pop(key)
    bindir = str(Path(sys.executable).parent)
    env["PATH"] = bindir + os.pathsep + env.get("PATH", "")
    env["PYTHONPATH"] = str(ROOT / "src")
    env["RUNNER_TEMP"] = str(tmp_path / "runner")
    env["GITHUB_OUTPUT"] = str(tmp_path / "outputs.txt")
    env.update(extra)
    return env


def _outputs(tmp_path: Path) -> dict[str, str]:
    text = (tmp_path / "outputs.txt").read_text("utf-8")
    return dict(line.split("=", 1) for line in text.splitlines() if "=" in line)


needs_bash = pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")


@needs_bash
def test_action_run_pytest_mode_on_exported_tests(tmp_path: Path) -> None:
    proc = subprocess.run(
        ["bash", str(SCRIPTS / "action_run.sh")],
        cwd=ROOT,
        env=_env(tmp_path, INPUT_MODE="auto", INPUT_PATH="examples/refund_bot/tests"),
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    out = _outputs(tmp_path)
    assert out["mode"] == "pytest"
    assert out["result"] == "passed"
    summary = Path(out["summary-file"]).read_text("utf-8")
    assert summary.startswith(MARKER)
    # without a provider SDK the plugin skips these replays instead of failing them
    assert "2 passed" in summary or "2 skipped" in summary


@needs_bash
def test_action_run_eval_failure_and_fail_on_regression(tmp_path: Path) -> None:
    base = dict(INPUT_MODE="eval", INPUT_PATH="examples/refund_bot/demo", INPUT_SARIF="true")
    proc = subprocess.run(
        ["bash", str(SCRIPTS / "action_run.sh")],
        cwd=ROOT,
        env=_env(tmp_path, **base),
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert proc.returncode == 1, proc.stdout + proc.stderr
    out = _outputs(tmp_path)
    assert out["exit-code"] == "1" and out["result"] == "failed"
    assert Path(out["sarif-file"]).exists()
    assert "crashlab: failed" in Path(out["summary-file"]).read_text("utf-8")

    (tmp_path / "outputs.txt").unlink()
    proc = subprocess.run(
        ["bash", str(SCRIPTS / "action_run.sh")],
        cwd=ROOT,
        env=_env(tmp_path, INPUT_FAIL_ON_REGRESSION="false", **base),
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert _outputs(tmp_path)["result"] == "failed"


@needs_bash
def test_action_run_rejects_unknown_mode(tmp_path: Path) -> None:
    proc = subprocess.run(
        ["bash", str(SCRIPTS / "action_run.sh")],
        cwd=ROOT,
        env=_env(tmp_path, INPUT_MODE="nope"),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 2


def _fake_gh(tmp_path: Path) -> Path:
    bindir = tmp_path / "bin"
    bindir.mkdir(exist_ok=True)
    gh = bindir / "gh"
    gh.write_text(
        "#!/usr/bin/env bash\n"
        'echo "$*" >> "$GH_CALLS"\n'
        'if [[ "$*" == *"per_page=100"* ]]; then\n'
        '  if [[ "${FAKE_FORBID:-}" == 1 ]]; then echo "HTTP 403" >&2; exit 1; fi\n'
        '  cat "$GH_COMMENTS"; exit 0\n'
        "fi\n"
        "exit 0\n",
        "utf-8",
    )
    gh.chmod(gh.stat().st_mode | stat.S_IEXEC)
    return bindir


def _comment(
    tmp_path: Path, *, event: str = "pull_request", existing: str = "", forbid: bool = False
) -> tuple[subprocess.CompletedProcess[str], str]:
    bindir = _fake_gh(tmp_path)
    summary = tmp_path / "summary.md"
    summary.write_text(MARKER + "\n## crashlab\n", "utf-8")
    event_path = tmp_path / "event.json"
    event_path.write_text(json.dumps({"pull_request": {"number": 7}}), "utf-8")
    comments = tmp_path / "comments.txt"
    comments.write_text(existing, "utf-8")
    calls = tmp_path / "calls.txt"
    calls.write_text("", "utf-8")
    env = _env(
        tmp_path,
        GITHUB_EVENT_NAME=event,
        GITHUB_EVENT_PATH=str(event_path),
        GITHUB_REPOSITORY="o/r",
        GH_TOKEN="x",
        SUMMARY_FILE=str(summary),
        GH_CALLS=str(calls),
        GH_COMMENTS=str(comments),
        FAKE_FORBID="1" if forbid else "0",
    )
    env["PATH"] = str(bindir) + os.pathsep + env["PATH"]
    proc = subprocess.run(
        ["bash", str(SCRIPTS / "action_comment.sh")],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    return proc, calls.read_text("utf-8")


@needs_bash
def test_comment_posts_new_sticky_comment(tmp_path: Path) -> None:
    proc, calls = _comment(tmp_path)
    assert proc.returncode == 0, proc.stderr
    assert "POST repos/o/r/issues/7/comments" in calls


@needs_bash
def test_comment_updates_existing_sticky_comment(tmp_path: Path) -> None:
    proc, calls = _comment(tmp_path, existing="555\n")
    assert proc.returncode == 0, proc.stderr
    assert "PATCH repos/o/r/issues/comments/555" in calls
    assert "POST" not in calls


@needs_bash
def test_comment_skips_without_permission_and_off_pull_requests(tmp_path: Path) -> None:
    proc, calls = _comment(tmp_path, forbid=True)
    assert proc.returncode == 0
    assert "skipped" in proc.stdout
    assert "POST" not in calls and "PATCH" not in calls
    proc, calls = _comment(tmp_path, event="push")
    assert proc.returncode == 0
    assert calls.strip() == ""
