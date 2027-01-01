"""``DivergenceError``: a replayed run stopped matching its recording, with a readable diff."""

from __future__ import annotations

import difflib
import json
import re
from typing import Any, Literal

DivergenceKind = Literal[
    "request",  # same step, different request (hash mismatch)
    "step",  # a different operation / name than recorded at this index
    "extra_step",  # replay made more steps than were recorded
    "missing_steps",  # replay finished before using every recorded step
    "output",  # same steps, different final output
    "exception",  # replay raised where the recording did not (or vice versa)
    "network",  # replay tried to open a network connection
]

MAX_DIFF_LINES = 80


def _scalar(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=str)


def _render(value: Any, indent: int = 0) -> list[str]:
    """YAML-like lines: multi-line strings (prompts, tool output) diff line by line."""
    pad = "  " * indent
    if isinstance(value, str) and "\n" in value:
        return [pad + line for line in value.split("\n")]
    if isinstance(value, dict) and value:
        out: list[str] = []
        for key, val in value.items():
            if isinstance(val, str) and "\n" in val:
                out.append(f"{pad}{key}: |")
                out.extend(_render(val, indent + 1))
            elif isinstance(val, (dict, list)) and val:
                out.append(f"{pad}{key}:")
                out.extend(_render(val, indent + 1))
            else:
                out.append(f"{pad}{key}: {_scalar(val)}")
        return out
    if isinstance(value, list) and value:
        out = []
        for item in value:
            if isinstance(item, (dict, list)) and item or isinstance(item, str) and "\n" in item:
                out.append(f"{pad}-")
                out.extend(_render(item, indent + 1))
            else:
                out.append(f"{pad}- {_scalar(item)}")
        return out
    return [pad + _scalar(value)]


def _dump(value: Any) -> list[str]:
    return _render(value)


def _dump_pair(a: Any, b: Any) -> tuple[list[str], list[str]]:
    """Render two values for a line diff; two strings are compared raw, line by line (a
    one-line and a multi-line prompt must not differ just by quoting)."""
    if isinstance(a, str) and isinstance(b, str):
        return a.split("\n"), b.split("\n")
    return _dump(a), _dump(b)


def _differing_paths(expected: Any, actual: Any, prefix: str, out: list[str], limit: int = 12):
    """Collect dotted paths where two JSON-like values differ (first ``limit`` only)."""
    if len(out) >= limit or expected == actual:
        return
    if isinstance(expected, dict) and isinstance(actual, dict):
        for key in sorted(set(expected) | set(actual), key=str):
            if expected.get(key) != actual.get(key):
                path = f"{prefix}.{key}" if prefix else str(key)
                if key not in expected or key not in actual:
                    out.append(path + (" (added)" if key not in expected else " (removed)"))
                else:
                    _differing_paths(expected[key], actual[key], path, out, limit)
        return
    if isinstance(expected, list) and isinstance(actual, list):
        for i in range(max(len(expected), len(actual))):
            if i >= len(expected):
                out.append(f"{prefix}[{i}] (added)")
            elif i >= len(actual):
                out.append(f"{prefix}[{i}] (removed)")
            else:
                _differing_paths(expected[i], actual[i], f"{prefix}[{i}]", out, limit)
            if len(out) >= limit:
                return
        return
    out.append(prefix or "(value)")


def diff_values(
    expected: Any, actual: Any, *, fromfile: str = "recorded", tofile: str = "replay"
) -> tuple[list[str], str]:
    """Return ``(differing field paths, unified diff text)`` for two JSON-like values.

    For dicts (normalized requests) the diff is shown per differing top-level field, so a
    changed system prompt is not buried under an unchanged message list.
    """
    paths: list[str] = []
    _differing_paths(expected, actual, "", paths)
    chunks: list[str] = []
    if isinstance(expected, dict) and isinstance(actual, dict):
        keys = [k for k in sorted(set(expected) | set(actual)) if expected.get(k) != actual.get(k)]
        for key in keys:
            left, right = _dump_pair(expected.get(key), actual.get(key))
            chunks.extend(
                difflib.unified_diff(
                    left,
                    right,
                    fromfile=f"{fromfile} {key}",
                    tofile=f"{tofile} {key}",
                    lineterm="",
                    n=2,
                )
            )
    else:
        left, right = _dump_pair(expected, actual)
        chunks.extend(
            difflib.unified_diff(left, right, fromfile=fromfile, tofile=tofile, lineterm="", n=2)
        )
    if len(chunks) > MAX_DIFF_LINES:
        hidden = len(chunks) - MAX_DIFF_LINES
        chunks = chunks[:MAX_DIFF_LINES] + [f"... ({hidden} more diff lines)"]
    return paths, "\n".join(chunks)


_VOLATILE = re.compile(
    r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"  # uuid
    r"|\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?"  # iso
    r"|\b1[6-9]\d{8}(?:\.\d+|\d{3})?\b"  # unix seconds / millis (2020s)
)
NONDETERMINISM_HINT = (
    "hint: the only differences look like UUIDs / timestamps made while the agent runs. "
    "Strict replay needs the same requests: create them in a @crashlab.tool (its result "
    "is served from the cassette on replay) or pass them in as agent input."
)


def nondeterminism_hint(diff: str) -> str | None:
    """The hint above when every changed diff line differs only by uuid/time values."""
    lines = diff.split("\n")
    removed = [x[1:] for x in lines if x.startswith("-") and not x.startswith("---")]
    added = [x[1:] for x in lines if x.startswith("+") and not x.startswith("+++")]
    if not removed or len(removed) != len(added):
        return None
    if not any(_VOLATILE.search(x) for x in removed):
        return None
    norm = [_VOLATILE.sub("<v>", x) for x in removed]
    return NONDETERMINISM_HINT if norm == [_VOLATILE.sub("<v>", x) for x in added] else None


MODEL_HINT = (
    "hint: the agent called a different model than when recorded. If the model (or "
    'provider) comes from an env var, list it in @crashlab.agent(env=["MY_MODEL_VAR"]) '
    "and record again: replays then set it as recorded. From a config file: set it the "
    "same way when replaying, or make it an argument of the @crashlab.agent function."
)


def stale_state_hint(src: Any) -> str:
    """Why a strict replay whose every step matched can still end with another output:
    the agent code computed it from state outside any recorded step."""
    tools = [s for s in src.steps if s.operation == "execute_tool"]
    if not tools:
        return (
            "hint: the recording has no tool steps, so any tool your agent calls runs again "
            "on replay, against whatever state (database, files, APIs) it finds now. Wrap "
            "tools in @crashlab.tool (side_effect=True for ones that change state): their "
            "recorded results are then served and they never re-run."
        )
    last = tools[-1]
    names = ", ".join(sorted({s.name for s in tools})[:6])
    return (
        f"hint: strict replay serves recorded results for the {len(tools)} @crashlab.tool "
        f"step(s) ({names}; last: step {last.idx} {last.name}), so tools do not re-run. The "
        "output differs because code outside any recorded step produced it, most likely by "
        "reading state a tool changed (a database row, a file, an API) after the run. Read "
        "that state inside a @crashlab.tool (use side_effect=True if it changes state), pin "
        "it with crashlab.snapshot('name', value), or mock tools with crashlab.mock_tools()."
    )


def _lookup_path(obj: Any, path: str) -> tuple[bool, Any]:
    """Follow a dotted/indexed path like ``messages[0].parts[0].content``."""
    cur = obj
    if not path or path == "(value)":
        return True, cur
    for part in re.findall(r"[^.\[\]]+|\[\d+\]", path):
        if part.startswith("[") and part.endswith("]"):
            if not isinstance(cur, list):
                return False, None
            idx = int(part[1:-1])
            if idx < 0 or idx >= len(cur):
                return False, None
            cur = cur[idx]
        else:
            if not isinstance(cur, dict) or part not in cur:
                return False, None
            cur = cur[part]
    return True, cur


def request_size_summary(expected: Any, actual: Any, fields: list[str]) -> list[str]:
    """Concise char-length delta lines for differing string fields (e.g. prompt growth)."""
    lines: list[str] = []
    for raw_field in fields[:6]:
        if raw_field.endswith((" (added)", " (removed)")):
            continue
        ok_e, val_e = _lookup_path(expected, raw_field)
        ok_a, val_a = _lookup_path(actual, raw_field)
        if ok_e and ok_a and isinstance(val_e, str) and isinstance(val_a, str):
            le, la = len(val_e), len(val_a)
            if le != la and max(le, la) >= 200:
                delta = la - le
                sign = "+" if delta > 0 else ""
                lines.append(
                    f"length changed: {raw_field} "
                    f"(recorded {le:,} chars vs replay {la:,} chars, {sign}{delta:,})"
                )
    return lines


def _both_chat(err: Any) -> bool:
    ops = [getattr(err, x, None) or {} for x in ("expected", "actual")]
    return all(isinstance(o, dict) and o.get("operation") == "chat" for o in ops)


class DivergenceError(Exception):
    """A strict replay did not match its recording.

    Attributes: ``kind`` (see :data:`DivergenceKind`), ``step_idx``, ``fields`` (dotted
    paths that differ), ``diff`` (unified diff, recorded vs replay), ``expected`` /
    ``actual`` (the compared values), ``source_run_id`` and ``replay_run_id``.
    """

    def __init__(
        self,
        kind: DivergenceKind,
        summary: str,
        *,
        step_idx: int | None = None,
        expected: Any = None,
        actual: Any = None,
        fields: list[str] | None = None,
        diff: str = "",
        hint: str = "",
        source_run_id: str | None = None,
        replay_run_id: str | None = None,
    ) -> None:
        self.kind = kind
        self.summary = summary
        self.step_idx = step_idx
        self.expected = expected
        self.actual = actual
        self.fields = list(fields or [])
        self.diff = diff
        self.hint = hint
        self.source_run_id = source_run_id
        self.replay_run_id = replay_run_id
        super().__init__(self._render())

    def _render(self) -> str:
        lines = [f"replay diverged from run {self.source_run_id or '?'}: {self.summary}"]
        if self.fields:
            lines.append("differing fields: " + ", ".join(self.fields))
        if self.kind == "request" and self.fields:
            lines.extend(request_size_summary(self.expected, self.actual, self.fields))
        if self.diff:
            lines.append(self.diff)
            hint = nondeterminism_hint(self.diff) if self.kind == "request" else None
            if hint:
                lines.append(hint)
        if self.kind == "step" and self.fields == ["name"] and _both_chat(self):
            lines.append(MODEL_HINT)
        if self.hint:
            lines.append(self.hint)
        return "\n".join(lines)

    def __str__(self) -> str:
        return self._render()


class SideEffectBlockedError(RuntimeError):
    """A ``side_effects=True`` tool would have run live during a replay; it never does."""


class ReplayNetworkError(ConnectionRefusedError):
    """A replay tried to open a network connection (blocked: replays are offline)."""


class ReplayError(RuntimeError):
    """A run cannot be replayed (no entry point, missing cassette, ...)."""


class ForkError(ReplayError):
    """A run cannot be forked as asked (fork step out of range, patch does not apply ...)."""


class PatchedToolError(RuntimeError):
    """Raised by a tool whose result a :class:`~crashlab.patch.ToolResultPatch` replaced
    with an error."""
