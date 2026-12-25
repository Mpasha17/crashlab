"""`crashlab ci-summary`: one Markdown summary of a CI run, for the job summary and PR comments.

Reads the JUnit XML written by `pytest --junitxml` (exported crashlab regression tests)
and / or the Markdown written by `crashlab eval --markdown`, and writes a short report.
Offline; reads only the files you pass.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import typer

from .cli import _console, _e, app

MARKER = "<!-- crashlab-action -->"
_MAX_FAILURES = 20
_MAX_MESSAGE = 300


@dataclass
class JUnitCase:
    name: str
    status: str  # passed | failed | error | skipped
    message: str = ""


@dataclass
class JUnitSummary:
    cases: list[JUnitCase] = field(default_factory=list)

    def count(self, status: str) -> int:
        return sum(1 for c in self.cases if c.status == status)

    @property
    def total(self) -> int:
        return len(self.cases)

    @property
    def bad(self) -> int:
        return self.count("failed") + self.count("error")


def _text(value: str | None) -> str:
    return " ".join((value or "").split())


def _cell(value: str) -> str:
    return value.replace("|", "\\|").replace("`", "'")


def parse_junit(path: Path) -> JUnitSummary:
    """Read a JUnit XML file (pytest or `crashlab eval --junit`)."""
    root = ET.parse(path).getroot()
    summary = JUnitSummary()
    for case in root.iter("testcase"):
        classname = case.get("classname") or ""
        name = case.get("name") or ""
        full = f"{classname}::{name}" if classname else name
        status, message = "passed", ""
        for child in case:
            tag = child.tag.rsplit("}", 1)[-1]
            if tag in ("failure", "error"):
                status = "failed" if tag == "failure" else "error"
                message = _text(child.get("message")) or _text(child.text).split(" E ")[0]
                break
            if tag == "skipped":
                status = "skipped"
                message = _text(child.get("message"))
        summary.cases.append(JUnitCase(full, status, message[:_MAX_MESSAGE]))
    return summary


def render_markdown(
    *,
    junit: JUnitSummary | None = None,
    eval_markdown: str | None = None,
    mode: str = "",
    exit_code: int | None = None,
    log_tail: str | None = None,
    title: str = "crashlab",
) -> str:
    """Build the Markdown report. Always starts with :data:`MARKER` (sticky comments)."""
    failed = False
    if exit_code is not None:
        failed = exit_code != 0
    elif junit is not None:
        failed = junit.bad > 0
    icon = "❌" if failed else "✅"
    verdict = "failed" if failed else "passed"
    lines = [MARKER, f"## {icon} {title}: {verdict}", ""]
    bits = []
    if mode:
        bits.append(f"mode `{mode}`")
    if exit_code is not None:
        bits.append(f"exit code `{exit_code}`")
    bits.append("offline replay, no API keys")
    lines += [" · ".join(bits), ""]

    if junit is not None:
        lines += [
            f"**{junit.count('passed')} passed**, {junit.count('failed')} failed, "
            f"{junit.count('error')} errored, {junit.count('skipped')} skipped "
            f"of {junit.total} tests.",
            "",
        ]
        if junit.cases:
            lines += ["| test | result |", "| --- | --- |"]
            for c in junit.cases[:200]:
                mark = {"passed": "pass", "failed": "fail"}.get(c.status, c.status)
                lines.append(f"| `{_cell(c.name)}` | {mark} |")
            if junit.total > 200:
                lines.append(f"| … {junit.total - 200} more | |")
            lines.append("")
        bad = [c for c in junit.cases if c.status in ("failed", "error")]
        if bad:
            lines += ["### Failures", ""]
            for c in bad[:_MAX_FAILURES]:
                msg = f": {_cell(c.message)}" if c.message else ""
                lines.append(f"- `{_cell(c.name)}`{msg}")
            if len(bad) > _MAX_FAILURES:
                lines.append(f"- … {len(bad) - _MAX_FAILURES} more")
            lines.append("")

    if eval_markdown:
        body = eval_markdown.strip()
        # the eval report has its own "# crashlab eval" heading; demote it under ours
        body = "\n".join(("#" + ln if ln.startswith("#") else ln) for ln in body.splitlines())
        lines += [body, ""]

    if log_tail and (failed or (junit is None and not eval_markdown)):
        lines += [
            "<details><summary>Log (tail)</summary>",
            "",
            "```",
            log_tail.rstrip(),
            "```",
            "",
            "</details>",
            "",
        ]

    return "\n".join(lines).rstrip() + "\n"


@app.command("ci-summary", rich_help_panel="Share and benchmark")
def ci_summary_cmd(
    junit: Path | None = typer.Option(  # noqa: B008
        None, "--junit", help="JUnit XML from pytest --junitxml or crashlab eval --junit."
    ),
    eval_markdown: Path | None = typer.Option(  # noqa: B008
        None, "--eval-markdown", help="Markdown written by crashlab eval --markdown."
    ),
    log: Path | None = typer.Option(  # noqa: B008
        None, "--log", help="Command log; its tail is included when the run failed."
    ),
    mode: str = typer.Option("", "--mode", help="Label for the report, e.g. pytest or eval."),
    exit_code: int | None = typer.Option(
        None, "--exit-code", help="Exit code of the check; non-zero marks the report failed."
    ),
    output: Path | None = typer.Option(  # noqa: B008
        None, "--output", "-o", help="Write Markdown here (default: stdout)."
    ),
    title: str = typer.Option("crashlab", "--title", help="Heading text."),
) -> None:
    """Summarise a CI run as Markdown (used by the crashlab GitHub Action).

    Combines a JUnit XML report and / or a `crashlab eval --markdown` report into one
    Markdown file for the job summary or a pull-request comment. Offline.
    """
    console = _console()
    if junit is None and eval_markdown is None and log is None and exit_code is None:
        console.print("[red]pass --junit, --eval-markdown, --log or --exit-code[/]")
        raise typer.Exit(code=2)
    summary = None
    if junit is not None:
        try:
            summary = parse_junit(junit)
        except (OSError, ET.ParseError) as exc:
            console.print(f"[red]cannot read JUnit XML {_e(junit)}: {_e(exc)}[/]")
            raise typer.Exit(code=2) from None
    md_text = None
    if eval_markdown is not None:
        try:
            md_text = eval_markdown.read_text("utf-8")
        except OSError as exc:
            console.print(f"[red]cannot read {_e(eval_markdown)}: {_e(exc)}[/]")
            raise typer.Exit(code=2) from None
    tail = None
    if log is not None and log.exists():
        tail = "\n".join(log.read_text("utf-8", errors="replace").splitlines()[-40:])
        tail = tail.replace("```", "'''")
    text = render_markdown(
        junit=summary,
        eval_markdown=md_text,
        mode=mode,
        exit_code=exit_code,
        log_tail=tail,
        title=title,
    )
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text, "utf-8")
    else:
        print(text, end="")
