"""SARIF 2.1.0 and GitHub Actions annotation export for crashlab findings.

Converts runtime-check findings, failed ``@crashlab.check`` oracles, declarative
rule violations, guard interventions and eval failures into a SARIF 2.1.0 log
that GitHub code scanning, the VS Code SARIF viewer and similar tools can open.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, TextIO

from ._version import __version__
from .models import CheckResult, Finding, Run, Step

__all__ = [
    "SARIF_SCHEMA",
    "SARIF_VERSION",
    "append_github_step_summary",
    "apply_cli_outputs",
    "build_sarif",
    "emit_github_annotations",
    "github_annotations",
    "github_step_summary",
    "rule_catalog",
    "sarif_from_eval",
    "validate_sarif",
    "write_sarif",
]

SARIF_VERSION = "2.1.0"
SARIF_SCHEMA = "https://json.schemastore.org/sarif-2.1.0.json"
TOOL_URI = "https://github.com/Mpasha17/crashlab"

# SARIF result.level: none | note | warning | error
_SARIF_LEVEL: dict[str, str] = {
    "info": "note",
    "warn": "warning",
    "error": "error",
    "critical": "error",
}
# GitHub workflow command types
_ANNOTATION_LEVEL: dict[str, str] = {
    "info": "notice",
    "warn": "warning",
    "error": "error",
    "critical": "error",
}
_FILE_KEYS = (
    "code.filepath",
    "code.file.path",
    "code.path",
    "crashlab.source.file",
    "crashlab.code.filepath",
    "source.file",
    "source.filepath",
    "filepath",
    "filename",
)
_LINE_KEYS = (
    "code.lineno",
    "code.line.number",
    "code.line",
    "crashlab.source.line",
    "crashlab.code.lineno",
    "source.line",
    "source.lineno",
    "lineno",
    "line_number",
    "lineNumber",
)
# static help used when a detector class has no docstring
_KIND_HELP: dict[str, str] = {
    "step_repetition": ("The agent repeated the same LLM call or tool call in a tight loop."),
    "tool_error_streak": "The same tool failed several times in a row.",
    "bad_tool_args": "A tool was called with arguments that do not match its schema.",
    "suspicious_tool_result": (
        "A tool result looks like an error page, an empty body, or a truncated payload."
    ),
    "budget": "The run exceeded a configured step, token, cost or wall-time budget.",
    "length_cutoff": "A model reply was cut off because it hit a max-token or length limit.",
    "no_llm_calls": (
        "Tools ran but no LLM call was recorded: the framework talks to the model "
        "through a client crashlab does not see."
    ),
    "failed_side_effect_claim": (
        "Every call of a side-effecting tool failed, but the final answer reads as if it worked."
    ),
    "tool_result_instructions": (
        "A tool result contains text addressed to the model (likely prompt injection through data)."
    ),
    "unhandled_tool_error": (
        "A tool raised and the exception ended the run: the framework never handed "
        "the error to the model."
    ),
    "empty_reply": (
        "The model ended its turn with no text and no tool call (often reasoning only)."
    ),
    "context_bloat": (
        "Input tokens are close to a known context window, or the prompt jumped in size."
    ),
    "tool_fanout": (
        "One model turn issued a large parallel batch, or repeated the same tool and arguments."
    ),
    "system_prompt_leak": (
        "A long verbatim slice of the system prompt appears in the final assistant reply."
    ),
    "memory.context_truncation": (
        "A later turn dropped earlier conversation context (the prompt no longer overlaps)."
    ),
    "memory.forgotten_fact": "The agent was told a fact and later contradicted or forgot it.",
    "memory.self_contradiction": "The agent asserted conflicting facts in the same run.",
    "memory.stale_tool_result": (
        "The agent reused an older tool result after a later call returned a different value."
    ),
    "memory.unbounded_growth": "Per-turn prompt size is growing faster than linearly.",
    "toolcall.fabricated_id": (
        "A tool call used an id, URL or reference that appears nowhere in the conversation."
    ),
    "toolcall.ignored_result": (
        "The final answer ignored a tool failure or claimed success after one."
    ),
    "oracle": "A @crashlab.check outcome oracle failed or errored on the run.",
    "rule": "A declarative crashlab rule (crashlab.assertions) was violated.",
    "eval.fail": "crashlab eval failed the run (budget gate, stored outcome, or failing checks).",
    "eval.error": "crashlab eval could not grade the run (an oracle or replay raised).",
}

# Synthetic rules that are not in the detector registry
_SYNTHETIC_RULES = ("oracle", "rule", "eval.fail", "eval.error")


# --- rule catalog --------------------------------------------------------------------


def _first_paragraph(text: str | None) -> str:
    if not text:
        return ""
    return " ".join(text.strip().split("\n\n", 1)[0].split())


def _detector_docstrings() -> dict[str, str]:
    """kind -> first paragraph of the detector class docstring, when present."""
    out: dict[str, str] = {}
    from .checks import detectors as det_mod
    from .checks.detectors import Detector

    modules: list[Any] = [det_mod]
    try:
        from . import memory as memory_mod

        modules.append(memory_mod)
    except Exception:  # pragma: no cover - memory is a first-party module
        pass
    for mod in modules:
        for name in dir(mod):
            obj = getattr(mod, name)
            if not isinstance(obj, type) or not issubclass(obj, Detector) or obj is Detector:
                continue
            kind = getattr(obj, "kind", "")
            doc = _first_paragraph(obj.__doc__)
            if kind and doc:
                out[str(kind)] = doc
    return out


def _guard_help() -> dict[str, str]:
    try:
        from .guard import POLICIES
    except Exception:  # pragma: no cover
        return {}
    out: dict[str, str] = {}
    for policy in POLICIES:
        out[f"guard.{policy}"] = f"A crashlab.guard policy ({policy}) intervened in the run."
    return out


def rule_catalog() -> list[dict[str, Any]]:
    """Reporting descriptors for built-in detectors, guard policies and eval/oracle rules.

    Ids and help text come from the detector registry (:data:`crashlab.checks.KINDS`)
    plus synthetic rules for oracles, declarative assertions and eval failures.
    """
    from .checks import KINDS

    docs = _detector_docstrings()
    help_by_kind = {**_KIND_HELP, **_guard_help(), **docs}
    seen: set[str] = set()
    rules: list[dict[str, Any]] = []
    for kind in (*KINDS, *_SYNTHETIC_RULES, *sorted(_guard_help())):
        if kind in seen:
            continue
        seen.add(kind)
        rules.append(_rule_descriptor(kind, help_by_kind.get(kind, kind)))
    return rules


def _rule_descriptor(rule_id: str, help_text: str) -> dict[str, Any]:
    text = help_text or rule_id
    return {
        "id": rule_id,
        "name": _rule_name(rule_id),
        "shortDescription": {"text": text[:120]},
        "fullDescription": {"text": text},
        "help": {"text": text},
        "defaultConfiguration": {"level": "warning"},
        "helpUri": TOOL_URI,
        "properties": {"tags": _rule_tags(rule_id)},
    }


def _rule_name(rule_id: str) -> str:
    parts = rule_id.replace("-", "_").split(".")
    return "".join(p[:1].upper() + p[1:] for p in parts if p)


def _rule_tags(rule_id: str) -> list[str]:
    if rule_id.startswith("memory."):
        return ["memory", "detector"]
    if rule_id.startswith("guard."):
        return ["guard"]
    if rule_id.startswith("eval."):
        return ["eval"]
    if rule_id in {"oracle", "rule"}:
        return [rule_id]
    return ["detector"]


def _sarif_level(severity: str | None) -> str:
    return _SARIF_LEVEL.get(severity or "warn", "warning")


def _annotation_level(severity: str | None) -> str:
    return _ANNOTATION_LEVEL.get(severity or "warn", "warning")


# --- locations -----------------------------------------------------------------------


def _attr_get(attributes: Mapping[str, Any], keys: Sequence[str]) -> Any:
    for key in keys:
        if key in attributes and attributes[key] not in (None, ""):
            return attributes[key]
    code = attributes.get("code")
    if not isinstance(code, Mapping):
        return None
    looking_for_file = any(k in keys for k in _FILE_KEYS)
    if looking_for_file:
        for key in ("filepath", "file", "path"):
            if code.get(key) not in (None, ""):
                return code[key]
        return None
    for key in ("lineno", "line", "lineNumber"):
        if code.get(key) not in (None, ""):
            return code[key]
    return None


def step_code_location(step: Step | None) -> tuple[str | None, int | None]:
    """``(uri, start_line)`` from a step's capture attributes, or ``(None, None)``."""
    if step is None:
        return None, None
    attrs = step.attributes or {}
    raw_file = _attr_get(attrs, _FILE_KEYS)
    raw_line = _attr_get(attrs, _LINE_KEYS)
    # a bare "file" / "line" key is easy to collide with tool payloads; only accept
    # it when the paired key is also present or the key is a well-known code.* name
    if raw_file is None and "file" in attrs and (_has_line(attrs) or "code" in attrs):
        raw_file = attrs.get("file")
    if raw_line is None and "line" in attrs and (_has_file(attrs) or "code" in attrs):
        raw_line = attrs.get("line")
    uri = _normalize_uri(raw_file)
    line = _normalize_line(raw_line)
    return uri, line


def _has_file(attrs: Mapping[str, Any]) -> bool:
    return _attr_get(attrs, _FILE_KEYS) is not None or attrs.get("file") not in (None, "")


def _has_line(attrs: Mapping[str, Any]) -> bool:
    return _attr_get(attrs, _LINE_KEYS) is not None or attrs.get("line") not in (None, "")


def _normalize_uri(value: Any) -> str | None:
    if value is None or isinstance(value, bool):
        return None
    text = str(value).strip()
    if not text or text.startswith("file:"):
        # file:// URIs are rejected by GitHub code scanning; strip the scheme if present
        if text.startswith("file://"):
            text = text[7:]
            if text.startswith("localhost"):
                text = text[len("localhost") :]
        else:
            return None if not text or text.startswith("file:") else text
    if not text:
        return None
    path = Path(text)
    try:
        if path.is_absolute():
            try:
                text = path.resolve().relative_to(Path.cwd().resolve()).as_posix()
            except ValueError:
                text = path.as_posix()
        else:
            text = path.as_posix()
    except (OSError, ValueError):
        text = str(value).replace("\\", "/")
    return text or None


def _normalize_line(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        line = int(value)
    except (TypeError, ValueError):
        return None
    return line if line >= 1 else None


def _logical_name(run_id: str, step: int | None) -> str:
    if step is None:
        return run_id
    return f"{run_id}/step/{step}"


def _location(run_id: str, step_idx: int | None, step: Step | None) -> dict[str, Any]:
    uri, line = step_code_location(step)
    loc: dict[str, Any] = {
        "logicalLocations": [
            {
                "name": f"step {step_idx}" if step_idx is not None else run_id,
                "fullyQualifiedName": _logical_name(run_id, step_idx),
                "kind": "member" if step_idx is not None else "module",
            }
        ]
    }
    if uri:
        physical: dict[str, Any] = {"artifactLocation": {"uri": uri, "uriBaseId": "%SRCROOT%"}}
        if line is not None:
            physical["region"] = {"startLine": line}
        loc["physicalLocation"] = physical
    return loc


def _partial_fingerprints(
    *,
    rule_id: str,
    key: str | None,
    uri: str | None,
    line: int | None,
    run_id: str,
    step: int | None,
) -> dict[str, str]:
    if uri:
        basis = f"{rule_id}|{key or ''}|{uri}|{line or ''}"
    else:
        basis = f"{rule_id}|{key or ''}|{run_id}|{'' if step is None else step}"
    digest = hashlib.sha256(basis.encode("utf-8")).hexdigest()[:16]
    return {
        "primaryLocationLineHash": digest,
        "crashlab/kind": rule_id,
        "crashlab/key": key or "",
    }


# --- results -------------------------------------------------------------------------


def _step_for(run: Run | None, step_idx: int | None) -> Step | None:
    if run is None or step_idx is None:
        return None
    for s in run.steps:
        if s.idx == step_idx:
            return s
    return None


def _result(
    *,
    rule_id: str,
    message: str,
    severity: str,
    run_id: str,
    step: int | None = None,
    recorded: Run | None = None,
    key: str | None = None,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    loc_step = _step_for(recorded, step)
    uri, line = step_code_location(loc_step)
    properties: dict[str, Any] = {
        "crashlab/runId": run_id,
        "crashlab/severity": severity,
    }
    if step is not None:
        properties["crashlab/step"] = step
    if recorded is not None:
        properties["crashlab/agent"] = recorded.name
    if extra:
        properties.update(extra)
    return {
        "ruleId": rule_id,
        "level": _sarif_level(severity),
        "message": {"text": message},
        "locations": [_location(run_id, step, loc_step)],
        "partialFingerprints": _partial_fingerprints(
            rule_id=rule_id, key=key, uri=uri, line=line, run_id=run_id, step=step
        ),
        "properties": properties,
    }


def _findings_to_results(run: Run, findings: Sequence[Finding]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for finding in findings:
        rule_id = finding.kind
        # oracles / rules never land in findings; guard policies do
        if rule_id.startswith("guard.") or rule_id in _KIND_HELP or rule_id:
            pass
        out.append(
            _result(
                rule_id=rule_id,
                message=finding.message,
                severity=finding.severity,
                run_id=run.run_id,
                step=finding.step,
                recorded=run,
                key=finding.key,
                extra={"crashlab/stoppedRun": finding.stopped_run} if finding.stopped_run else None,
            )
        )
    return out


def _checks_to_results(run: Run, checks: Sequence[CheckResult]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for check in checks:
        if check.status == "pass":
            continue
        # Rule ids from crashlab.assertions are usually dotted or contain a type;
        # treat names that look like user oracles as `oracle`, else `rule` when
        # the check was produced by evaluate_rules (name == rule.id). Both share
        # the same CheckResult shape, so we use `oracle` for failing oracles and
        # `rule` only when the caller tagged it. Default: oracle.
        rule_id = "oracle"
        message = check.message or f"{check.name} {check.status}"
        if not message.startswith(check.name):
            message = f"{check.name}: {message}"
        severity = "error" if check.status == "fail" else "error"
        out.append(
            _result(
                rule_id=rule_id,
                message=message,
                severity=severity,
                run_id=run.run_id,
                recorded=run,
                key=check.name,
                extra={"crashlab/check": check.name, "crashlab/checkStatus": check.status},
            )
        )
    return out


def _finding_dict_to_result(
    run_id: str, payload: Mapping[str, Any], recorded: Run | None
) -> dict[str, Any]:
    kind = str(payload.get("kind") or payload.get("detector") or "finding")
    severity = str(payload.get("severity") or "warn")
    message = str(payload.get("message") or kind)
    step = payload.get("step", payload.get("step_idx"))
    step_idx = (
        int(step) if isinstance(step, int) or (isinstance(step, str) and step.isdigit()) else step
    )
    if not isinstance(step_idx, int):
        step_idx = None
    key = payload.get("key")
    return _result(
        rule_id=kind,
        message=message,
        severity=severity,
        run_id=run_id,
        step=step_idx,
        recorded=recorded,
        key=str(key) if key is not None else None,
    )


def results_from_run(run: Run) -> list[dict[str, Any]]:
    """Findings, failed oracles/rules and guard findings on a stored run."""
    return _findings_to_results(run, run.findings) + _checks_to_results(run, run.checks)


def results_from_eval(report: Any, *, runs: Sequence[Run] | None = None) -> list[dict[str, Any]]:
    """Eval failures, findings and failing checks from an :class:`~crashlab.suite.EvalReport`."""
    by_id = {r.run_id: r for r in (runs or [])}
    out: list[dict[str, Any]] = []
    for row in getattr(report, "results", []):
        recorded = by_id.get(row.run_id)
        before = len(out)
        if recorded is not None:
            # prefer the stored run (full findings + locations); still add eval-only
            # failures that are not already represented
            out.extend(results_from_run(recorded))
            represented_checks = {c.name for c in recorded.checks if c.status != "pass"}
        else:
            represented_checks = set()
            for payload in row.findings or []:
                if isinstance(payload, Mapping):
                    out.append(_finding_dict_to_result(row.run_id, payload, None))
        for name in row.failing_checks or []:
            if name in represented_checks:
                continue
            out.append(
                _result(
                    rule_id="oracle",
                    message=f"{name}: {row.reason or 'failed'}",
                    severity="error",
                    run_id=row.run_id,
                    recorded=recorded,
                    key=name,
                    extra={"crashlab/check": name},
                )
            )
        if row.status in {"fail", "error"} and len(out) == before:
            rule_id = "eval.error" if row.status == "error" else "eval.fail"
            out.append(
                _result(
                    rule_id=rule_id,
                    message=row.reason or f"eval {row.status}",
                    severity="error",
                    run_id=row.run_id,
                    recorded=recorded,
                    key=row.status,
                )
            )
    return out


def _index_rules(results: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    catalog = rule_catalog()
    by_id = {r["id"]: r for r in catalog}
    for result in results:
        rid = str(result.get("ruleId") or "")
        if rid and rid not in by_id:
            help_text = _KIND_HELP.get(rid, rid)
            if rid.startswith("guard."):
                help_text = _guard_help().get(rid, help_text)
            by_id[rid] = _rule_descriptor(rid, help_text)
    # stable order: catalog first, then any extras alphabetically
    extras = [rid for rid in sorted(by_id) if rid not in {r["id"] for r in catalog}]
    ordered = list(catalog)
    ordered.extend(by_id[rid] for rid in extras)
    index = {r["id"]: i for i, r in enumerate(ordered)}
    for result in results:
        rid = result.get("ruleId")
        if isinstance(result, dict) and rid in index:
            result["ruleIndex"] = index[rid]
    return ordered


def build_sarif(
    runs: Run | Sequence[Run] | None = None,
    *,
    report: Any | None = None,
    automation_id: str = "crashlab",
) -> dict[str, Any]:
    """Build a SARIF 2.1.0 log from stored runs and/or an eval report."""
    if runs is None:
        recorded: list[Run] = []
    elif isinstance(runs, Run):
        recorded = [runs]
    else:
        recorded = list(runs)
    results: list[dict[str, Any]] = []
    if report is not None:
        results.extend(results_from_eval(report, runs=recorded))
    else:
        for run in recorded:
            results.extend(results_from_run(run))
    rules = _index_rules(results)
    run_obj: dict[str, Any] = {
        "tool": {
            "driver": {
                "name": "crashlab",
                "version": __version__,
                "semanticVersion": __version__,
                "informationUri": TOOL_URI,
                "rules": rules,
            }
        },
        "results": results,
        "automationDetails": {
            "id": automation_id if automation_id.endswith("/") else f"{automation_id}/"
        },
        "columnKind": "utf16",
    }
    if any(
        (loc.get("physicalLocation") or {}).get("artifactLocation", {}).get("uriBaseId")
        == "%SRCROOT%"
        for result in results
        for loc in result.get("locations") or []
    ):
        run_obj["originalUriBaseIds"] = {
            "%SRCROOT%": {
                "uri": Path.cwd().as_uri().rstrip("/") + "/",
                "description": {"text": "Working tree root when the log was written."},
            }
        }
    return {
        "$schema": SARIF_SCHEMA,
        "version": SARIF_VERSION,
        "runs": [run_obj],
    }


def sarif_from_eval(
    report: Any,
    *,
    store: Any | None = None,
    runs: Sequence[Run] | None = None,
    automation_id: str = "crashlab/eval",
) -> dict[str, Any]:
    """Build a SARIF log from an eval report, loading runs from ``store`` when given."""
    recorded: list[Run] = list(runs or [])
    known = {r.run_id for r in recorded}
    if store is not None:
        for row in getattr(report, "results", []):
            if row.run_id in known:
                continue
            try:
                recorded.append(store.load_run(row.run_id))
            except Exception:
                continue
    return build_sarif(recorded, report=report, automation_id=automation_id)


def write_sarif(log: Mapping[str, Any], path: str | os.PathLike[str]) -> Path:
    """Write ``log`` as indented JSON (trailing newline) and return the path."""
    dest = Path(path).expanduser()
    dest.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(log, indent=2, ensure_ascii=False)
    if not text.endswith("\n"):
        text += "\n"
    dest.write_text(text, "utf-8")
    return dest


# --- GitHub Actions ------------------------------------------------------------------


def _esc_data(value: str) -> str:
    return value.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")


def _esc_prop(value: str) -> str:
    return _esc_data(value).replace(":", "%3A").replace(",", "%2C")


def _result_location(result: Mapping[str, Any]) -> tuple[str | None, int | None, str]:
    run_id = ""
    props = result.get("properties") or {}
    if isinstance(props, Mapping):
        run_id = str(props.get("crashlab/runId") or "")
    for loc in result.get("locations") or []:
        if not isinstance(loc, Mapping):
            continue
        physical = loc.get("physicalLocation") or {}
        artifact = (physical.get("artifactLocation") or {}) if isinstance(physical, Mapping) else {}
        uri = artifact.get("uri") if isinstance(artifact, Mapping) else None
        region = physical.get("region") if isinstance(physical, Mapping) else None
        line = region.get("startLine") if isinstance(region, Mapping) else None
        logical = ""
        for item in loc.get("logicalLocations") or []:
            if isinstance(item, Mapping) and item.get("fullyQualifiedName"):
                logical = str(item["fullyQualifiedName"])
                break
        if uri:
            return str(uri), int(line) if isinstance(line, int) else None, logical or run_id
        if logical:
            return None, None, logical
    return None, None, run_id


def github_annotations(log: Mapping[str, Any]) -> list[str]:
    """``::error file=…,line=…::msg`` (and warning/notice) lines for a SARIF log."""
    lines: list[str] = []
    for tool_run in log.get("runs") or []:
        if not isinstance(tool_run, Mapping):
            continue
        for result in tool_run.get("results") or []:
            if not isinstance(result, Mapping):
                continue
            severity = "warn"
            props = result.get("properties") or {}
            if isinstance(props, Mapping) and props.get("crashlab/severity"):
                severity = str(props["crashlab/severity"])
            else:
                # invert SARIF level when the original severity was not stored
                level = str(result.get("level") or "warning")
                severity = {"note": "info", "warning": "warn", "error": "error"}.get(level, "warn")
            kind = _annotation_level(severity)
            message = ""
            msg = result.get("message") or {}
            if isinstance(msg, Mapping):
                message = str(msg.get("text") or "")
            elif isinstance(msg, str):
                message = msg
            rule_id = str(result.get("ruleId") or "crashlab")
            uri, line, logical = _result_location(result)
            props_parts = [f"title={_esc_prop(rule_id)}"]
            if uri:
                props_parts.insert(0, f"file={_esc_prop(uri)}")
                if line is not None:
                    props_parts.insert(1, f"line={line}")
            elif logical:
                # GitHub still renders the message; file is omitted
                props_parts.append(f"title={_esc_prop(f'{rule_id} ({logical})')}")
                # the first title= is overwritten-ish: keep one title with location
                props_parts = [p for p in props_parts if not p.startswith("title=")]
                props_parts.append(f"title={_esc_prop(f'{rule_id} ({logical})')}")
            header = ",".join(props_parts)
            lines.append(f"::{kind} {header}::{_esc_data(message)}")
    return lines


def emit_github_annotations(log: Mapping[str, Any], *, stream: TextIO | None = None) -> list[str]:
    """Write :func:`github_annotations` to ``stream`` (default stdout) and return them."""
    lines = github_annotations(log)
    out = stream if stream is not None else sys.stdout
    for line in lines:
        out.write(line + "\n")
    return lines


def github_step_summary(log: Mapping[str, Any], *, title: str = "crashlab findings") -> str:
    """Markdown table of SARIF results, for ``$GITHUB_STEP_SUMMARY``."""
    rows: list[dict[str, str]] = []
    for tool_run in log.get("runs") or []:
        if not isinstance(tool_run, Mapping):
            continue
        for result in tool_run.get("results") or []:
            if not isinstance(result, Mapping):
                continue
            props = result.get("properties") or {}
            severity = ""
            run_id = ""
            if isinstance(props, Mapping):
                severity = str(props.get("crashlab/severity") or "")
                run_id = str(props.get("crashlab/runId") or "")
            if not severity:
                severity = str(result.get("level") or "")
            message = ""
            msg = result.get("message") or {}
            if isinstance(msg, Mapping):
                message = str(msg.get("text") or "")
            uri, line, logical = _result_location(result)
            if uri and line is not None:
                where = f"{uri}:{line}"
            elif uri:
                where = uri
            else:
                where = logical or "—"
            rows.append(
                {
                    "severity": severity or "—",
                    "rule": str(result.get("ruleId") or "—"),
                    "run": run_id or "—",
                    "location": where,
                    "message": message.replace("\n", " ").replace("|", "\\|"),
                }
            )
    lines = [f"## {title}", ""]
    if not rows:
        lines.append("No findings, failed checks, or eval failures.")
        lines.append("")
        return "\n".join(lines)
    lines.append(f"{len(rows)} result(s).")
    lines.append("")
    lines.append("| Severity | Rule | Run | Location | Message |")
    lines.append("| --- | --- | --- | --- | --- |")
    for row in rows:
        lines.append("| {severity} | `{rule}` | `{run}` | `{location}` | {message} |".format(**row))
    lines.append("")
    return "\n".join(lines)


def append_github_step_summary(
    markdown: str, path: str | os.PathLike[str] | None = None
) -> Path | None:
    """Append Markdown to ``path`` or ``$GITHUB_STEP_SUMMARY``. No-op if neither is set."""
    target = path if path is not None else os.environ.get("GITHUB_STEP_SUMMARY")
    if not target:
        return None
    dest = Path(target)
    dest.parent.mkdir(parents=True, exist_ok=True)
    text = markdown if markdown.endswith("\n") else markdown + "\n"
    with dest.open("a", encoding="utf-8") as fh:
        fh.write(text)
    return dest


def apply_cli_outputs(
    log: Mapping[str, Any],
    *,
    sarif_path: str | os.PathLike[str] | None = None,
    github_annotations: bool = False,
    as_json: bool = False,
    echo: Any | None = None,
) -> Path | None:
    """Write ``--sarif`` / ``--github-annotations`` outputs used by the CLI commands.

    Annotations go to stdout, or to stderr when ``as_json`` is true so they never
    mix with a JSON payload. A findings table is appended to ``$GITHUB_STEP_SUMMARY``
    when that variable is set and annotations are requested.
    """
    written: Path | None = None
    if sarif_path is not None:
        written = write_sarif(log, sarif_path)
        if echo is not None and not as_json:
            echo(f"wrote SARIF {written}")
    if github_annotations:
        stream = sys.stderr if as_json else sys.stdout
        emit_github_annotations(log, stream=stream)
        append_github_step_summary(github_step_summary(log))
    return written


# --- validation ----------------------------------------------------------------------


_VALID_LEVELS = {"none", "note", "warning", "error"}


def validate_sarif(log: Any) -> list[str]:
    """Hand-written structural check of a SARIF 2.1.0 log.

    Returns human-readable problems (empty list: valid). If the optional
    ``jsonschema`` package is installed, it is also run against a compact
    schema of the properties crashlab emits; a missing package is not an error.
    """
    errors = _structural_check(log)
    if errors:
        return errors
    errors.extend(_optional_jsonschema(log))
    return errors


def _structural_check(log: Any) -> list[str]:
    errors: list[str] = []
    if not isinstance(log, dict):
        return ["log is not an object"]
    if log.get("version") != SARIF_VERSION:
        errors.append(f"version must be {SARIF_VERSION!r}, got {log.get('version')!r}")
    schema = log.get("$schema")
    if schema is not None and not isinstance(schema, str):
        errors.append("$schema must be a string")
    runs = log.get("runs")
    if not isinstance(runs, list) or not runs:
        errors.append("runs must be a non-empty array")
        return errors
    for i, tool_run in enumerate(runs):
        prefix = f"runs[{i}]"
        if not isinstance(tool_run, dict):
            errors.append(f"{prefix} is not an object")
            continue
        tool = tool_run.get("tool")
        if not isinstance(tool, dict):
            errors.append(f"{prefix}.tool is required")
            continue
        driver = tool.get("driver")
        if (
            not isinstance(driver, dict)
            or not isinstance(driver.get("name"), str)
            or not driver["name"]
        ):
            errors.append(f"{prefix}.tool.driver.name is required")
            continue
        rules = driver.get("rules")
        if rules is not None:
            if not isinstance(rules, list):
                errors.append(f"{prefix}.tool.driver.rules must be an array")
            else:
                ids: set[str] = set()
                for j, rule in enumerate(rules):
                    where = f"{prefix}.tool.driver.rules[{j}]"
                    if (
                        not isinstance(rule, dict)
                        or not isinstance(rule.get("id"), str)
                        or not rule["id"]
                    ):
                        errors.append(f"{where}.id is required")
                        continue
                    if rule["id"] in ids:
                        errors.append(f"{where}.id {rule['id']!r} is duplicated")
                    ids.add(rule["id"])
                    for field in ("shortDescription", "fullDescription", "help"):
                        block = rule.get(field)
                        if block is not None and not (
                            isinstance(block, dict) and isinstance(block.get("text"), str)
                        ):
                            errors.append(f"{where}.{field}.text must be a string")
        results = tool_run.get("results")
        if results is None:
            continue
        if not isinstance(results, list):
            errors.append(f"{prefix}.results must be an array")
            continue
        rule_ids = {
            r["id"] for r in (rules or []) if isinstance(r, dict) and isinstance(r.get("id"), str)
        }
        for j, result in enumerate(results):
            where = f"{prefix}.results[{j}]"
            if not isinstance(result, dict):
                errors.append(f"{where} is not an object")
                continue
            message = result.get("message")
            if not (
                isinstance(message, dict)
                and isinstance(message.get("text"), str)
                and message["text"]
            ):
                errors.append(f"{where}.message.text is required")
            level = result.get("level")
            if level is not None and level not in _VALID_LEVELS:
                errors.append(
                    f"{where}.level must be one of {sorted(_VALID_LEVELS)}, got {level!r}"
                )
            rule_id = result.get("ruleId")
            if rule_id is not None and not isinstance(rule_id, str):
                errors.append(f"{where}.ruleId must be a string")
            elif isinstance(rule_id, str) and rule_ids and rule_id not in rule_ids:
                errors.append(f"{where}.ruleId {rule_id!r} is not in the rules array")
            index = result.get("ruleIndex")
            if index is not None and not (isinstance(index, int) and index >= 0):
                errors.append(f"{where}.ruleIndex must be a non-negative integer")
            prints = result.get("partialFingerprints")
            if prints is not None:
                if not isinstance(prints, dict) or not prints:
                    errors.append(f"{where}.partialFingerprints must be a non-empty object")
                elif any(
                    not isinstance(k, str) or not isinstance(v, str) for k, v in prints.items()
                ):
                    errors.append(f"{where}.partialFingerprints values must be strings")
            for k, loc in enumerate(result.get("locations") or []):
                loc_where = f"{where}.locations[{k}]"
                if not isinstance(loc, dict):
                    errors.append(f"{loc_where} is not an object")
                    continue
                physical = loc.get("physicalLocation")
                if physical is not None:
                    if not isinstance(physical, dict):
                        errors.append(f"{loc_where}.physicalLocation is not an object")
                    else:
                        art = physical.get("artifactLocation") or {}
                        uri = art.get("uri") if isinstance(art, dict) else None
                        if not isinstance(uri, str) or not uri:
                            errors.append(
                                f"{loc_where}.physicalLocation.artifactLocation.uri is required"
                            )
                        elif uri.startswith("file:"):
                            errors.append(
                                f"{loc_where}.physicalLocation.artifactLocation.uri"
                                " must not use a file: scheme"
                            )
                        region = physical.get("region")
                        if region is not None:
                            line = region.get("startLine") if isinstance(region, dict) else None
                            if not isinstance(line, int) or line < 1:
                                errors.append(
                                    f"{loc_where}.physicalLocation.region.startLine must be >= 1"
                                )
                logical = loc.get("logicalLocations")
                if logical is not None:
                    if not isinstance(logical, list):
                        errors.append(f"{loc_where}.logicalLocations must be an array")
                    else:
                        for n, item in enumerate(logical):
                            if not isinstance(item, dict) or not isinstance(
                                item.get("fullyQualifiedName") or item.get("name"), str
                            ):
                                errors.append(
                                    f"{loc_where}.logicalLocations[{n}]"
                                    " needs name or fullyQualifiedName"
                                )
                if physical is None and not logical:
                    errors.append(f"{loc_where} needs a physicalLocation or logicalLocations")
    return errors


def _optional_jsonschema(log: Mapping[str, Any]) -> list[str]:
    try:
        import jsonschema
    except ImportError:
        return []
    try:
        jsonschema.validate(log, _COMPACT_SCHEMA)
    except Exception as exc:  # jsonschema.ValidationError, SchemaError
        return [f"jsonschema: {exc}"]
    return []


# A compact schema of the subset crashlab writes; not the full OASIS document.
_COMPACT_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/07/schema#",
    "type": "object",
    "required": ["version", "runs"],
    "properties": {
        "$schema": {"type": "string"},
        "version": {"const": "2.1.0"},
        "runs": {
            "type": "array",
            "minItems": 1,
            "items": {
                "type": "object",
                "required": ["tool"],
                "properties": {
                    "tool": {
                        "type": "object",
                        "required": ["driver"],
                        "properties": {
                            "driver": {
                                "type": "object",
                                "required": ["name"],
                                "properties": {
                                    "name": {"type": "string", "minLength": 1},
                                    "version": {"type": "string"},
                                    "informationUri": {"type": "string"},
                                    "rules": {
                                        "type": "array",
                                        "items": {
                                            "type": "object",
                                            "required": ["id"],
                                            "properties": {
                                                "id": {"type": "string", "minLength": 1}
                                            },
                                        },
                                    },
                                },
                            }
                        },
                    },
                    "results": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "required": ["message"],
                            "properties": {
                                "ruleId": {"type": "string"},
                                "ruleIndex": {"type": "integer", "minimum": 0},
                                "level": {"enum": ["none", "note", "warning", "error"]},
                                "message": {
                                    "type": "object",
                                    "required": ["text"],
                                    "properties": {"text": {"type": "string", "minLength": 1}},
                                },
                                "partialFingerprints": {
                                    "type": "object",
                                    "additionalProperties": {"type": "string"},
                                },
                            },
                        },
                    },
                },
            },
        },
    },
}
