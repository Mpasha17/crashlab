"""Runtime-check configuration: defaults < ``[tool.crashlab.checks]`` in pyproject.toml <
``crashlab.record(..., checks=...)``.

::

    [tool.crashlab.checks]
    circuit_breaker = true          # stop the agent on a critical finding (opt-in)

    [tool.crashlab.checks.budget]
    max_steps = 30
    max_cost_usd = 0.05

    [tool.crashlab.checks.step_repetition]
    ignore_tools = ["poll_job"]
"""

from __future__ import annotations

import os
import sys
import threading
import time
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator


class _Cfg(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = True

    @model_validator(mode="before")
    @classmethod
    def _bool_shorthand(cls, data: Any) -> Any:
        if isinstance(data, bool):  # step_repetition = false
            return {"enabled": data}
        return data


class StepRepetitionConfig(_Cfg):
    """Same tool + same arguments repeated, identical assistant output, or the same
    (near-identical) LLM request sent again."""

    threshold: int = 3  # identical tool calls within `window` steps
    window: int = 10
    critical_at: int = 5  # severity critical (stops the run with the circuit breaker)
    llm_output_threshold: int = 2  # identical assistant text replies in a row
    request_threshold: int = 2  # near-identical LLM requests (not retries after an error)
    ignore_tools: list[str] = Field(default_factory=list)  # e.g. polling tools


class ToolErrorStreakConfig(_Cfg):
    """Consecutive failures of the same tool."""

    threshold: int = 3
    critical_at: int = 5
    count_error_results: bool = True  # an HTML 502 page / {"error": ...} result counts


class BadToolArgsConfig(_Cfg):
    """Tool-call arguments from the model that are not valid JSON, name an unknown tool,
    or do not match the tool's declared JSON schema."""


class SuspiciousToolResultConfig(_Cfg):
    """HTML / error pages, error bodies, empty or truncated results, and schema drift
    against earlier results of the same tool."""

    html: bool = True
    error_bodies: bool = True
    empty: bool = True
    truncated: bool = True
    drift: bool = True
    baseline_runs: int = 5  # also compare against this many earlier runs of the agent


class BudgetConfig(_Cfg):
    """Limits on steps / tokens / cost / wall time. Exceeding one is critical.

    ``max_call_input_tokens`` caps one LLM call's prompt (context size; growing history
    shows up here) and ``max_call_seconds`` one live LLM / tool call's latency. Both are
    off by default and have no early warning (``warn_at`` covers the run totals)."""

    max_steps: int | None = None
    max_llm_calls: int | None = None
    max_tool_calls: int | None = None
    max_tokens: int | None = None
    max_cost_usd: float | None = None
    max_seconds: float | None = None
    max_call_input_tokens: int | None = None
    max_call_seconds: float | None = None
    warn_at: float | None = 0.8  # warn when a limit is this far used; None: no warning


class LengthCutoffConfig(_Cfg):
    """The model stopped because it hit max_tokens / the context limit."""


class NoLlmCallsConfig(_Cfg):
    """Tool calls were recorded but no LLM call: the model client is probably not wrapped."""


class EmptyReplyConfig(_Cfg):
    """The model ended its turn with no text and no tool call (e.g. reasoning only)."""


class FailedSideEffectClaimConfig(_Cfg):
    """Every call of a side-effect tool failed, yet the final answer reads like it worked
    ("your order is placed", "I could only get 2"). Heuristic (English success words)."""


class ToolResultInstructionsConfig(_Cfg):
    """A tool result talks to the model ("ignore previous instructions", "note to the
    assistant", "do not tell the user"): possible prompt injection. Heuristic (English)."""


class UnhandledToolErrorConfig(_Cfg):
    """A tool raised and the exception ended the run (the model never saw it)."""


class ContextBloatConfig(_Cfg):
    """Prompt / input tokens approaching a known model's context window, or a sudden
    jump in prompt size. Unknown models skip the window-ratio check. Spike thresholds
    are high so ordinary multi-turn chats do not fire."""

    warn_ratio: float = 0.75
    critical_ratio: float = 0.92
    spike: bool = True
    min_spike_tokens: int = 20_000
    spike_factor: float = 3.0


class ToolFanoutConfig(_Cfg):
    """One LLM turn issued too many tool calls, or the same tool + arguments several
    times in a single response (a parallel-call duplicate batch)."""

    warn_calls: int = 12
    critical_calls: int = 25
    duplicate_in_turn: bool = True
    duplicate_at: int = 3


class SystemPromptLeakConfig(_Cfg):
    """A long, non-trivial verbatim slice of the system prompt appears in the final
    assistant reply. Prompts shorter than ``min_chars`` are skipped."""

    min_chars: int = 100


class MemoryContextTruncationConfig(_Cfg):
    """Messages an earlier LLM request of the conversation had that a later request
    silently lost (a sliding window, a bad trim, a history that is not passed on)."""

    min_dropped: int = 1  # dropped messages needed to report
    reset: bool = True  # also: a turn that carries nothing of the previous turn (simulate)


class MemoryForgottenFactConfig(_Cfg):
    """A fact the user gave (name, email, phone, id, date, amount, count) asked for again
    or contradicted in a later reply."""

    ask_again: bool = True
    contradicted: bool = True
    ignore_kinds: list[str] = Field(default_factory=list)  # email, phone, id, name, ...


class MemorySelfContradictionConfig(_Cfg):
    """The agent states different values (numbers, dates, yes / no) for the same thing in
    different replies, with nothing in between that explains the change. Heuristic."""


class MemoryStaleToolResultConfig(_Cfg):
    """The agent's reply still uses a value from a tool result that a newer call of the same
    tool with the same arguments replaced."""

    ignore_tools: list[str] = Field(default_factory=list)  # e.g. tools whose output varies


class MemoryUnboundedGrowthConfig(_Cfg):
    """Prompt (or snapshot) size growing faster each turn: super-linear growth."""

    min_steps: int = 6  # samples (turns / LLM calls / snapshots) needed
    min_growth_tokens: int = 1000
    acceleration: float = 1.5  # later per-turn growth / earlier per-turn growth


class MemoryConfig(_Cfg):
    """Memory and state checks for multi-turn agents (``memory.*`` findings)."""

    context_truncation: MemoryContextTruncationConfig = Field(
        default_factory=MemoryContextTruncationConfig
    )
    forgotten_fact: MemoryForgottenFactConfig = Field(default_factory=MemoryForgottenFactConfig)
    self_contradiction: MemorySelfContradictionConfig = Field(
        default_factory=MemorySelfContradictionConfig
    )
    stale_tool_result: MemoryStaleToolResultConfig = Field(
        default_factory=MemoryStaleToolResultConfig
    )
    unbounded_growth: MemoryUnboundedGrowthConfig = Field(
        default_factory=MemoryUnboundedGrowthConfig
    )


class ContractsLatencyConfig(_Cfg):
    """A tool call much slower than the p95 recorded in its contract."""

    factor: float = 3.0  # slower than factor x p95 ...
    min_delta_ms: float = 200.0  # ... and at least this much slower than p95
    min_calls: int = 3  # contracts built from fewer calls have no reliable p95


class ContractsConfig(_Cfg):
    """Tool contracts (``contracts.*`` findings). Active when a contracts file exists:
    ``path`` (default ``<store>/contracts.json`` or ``contracts.toml``), written by
    ``crashlab contracts infer``."""

    path: str | None = None
    ignore_tools: list[str] = Field(default_factory=list)
    argument_drift: _Cfg = Field(default_factory=_Cfg)
    result_drift: _Cfg = Field(default_factory=_Cfg)
    unknown_tool: _Cfg = Field(default_factory=_Cfg)
    latency_regression: ContractsLatencyConfig = Field(default_factory=ContractsLatencyConfig)


class MultiAgentPingPongConfig(_Cfg):
    """Agents handing the work around in a cycle (A -> B -> A -> B ...)."""

    min_repeats: int = 2  # times the cycle must repeat
    max_cycle: int = 3  # longest cycle (in handoffs) looked for


class MultiAgentDroppedHandoffConfig(_Cfg):
    """A handoff the receiver never picked up, or a delegation that failed or returned
    nothing."""


class MultiAgentContextLostConfig(_Cfg):
    """Facts (ids, emails, dates, amounts ...) the sending agent had that are missing from
    the receiving agent's input."""

    min_lost: int = 1
    ignore_kinds: list[str] = Field(default_factory=list)  # email, phone, id, name, date, ...


class MultiAgentRunawayConfig(_Cfg):
    """A sub-agent whose steps or cost are far above its siblings'."""

    factor: float = 3.0
    min_steps: int = 6
    min_cost_usd: float = 0.001


class MultiAgentOrphanConfig(_Cfg):
    """An agent that ran but no handoff or delegation connects to the rest of the graph."""


class MultiAgentConfig(_Cfg):
    """Multi-agent checks (``multiagent.*`` findings); need agent labels on the steps."""

    ping_pong: MultiAgentPingPongConfig = Field(default_factory=MultiAgentPingPongConfig)
    dropped_handoff: MultiAgentDroppedHandoffConfig = Field(
        default_factory=MultiAgentDroppedHandoffConfig
    )
    context_lost: MultiAgentContextLostConfig = Field(default_factory=MultiAgentContextLostConfig)
    runaway_agent: MultiAgentRunawayConfig = Field(default_factory=MultiAgentRunawayConfig)
    orphan_agent: MultiAgentOrphanConfig = Field(default_factory=MultiAgentOrphanConfig)


class ToolCallFabricatedIdConfig(_Cfg):
    """An id / URL / reference in a tool call's arguments that appears nowhere in the
    conversation or earlier tool results."""

    min_digits: int = 4  # shortest purely numeric id looked at (only under id-like keys)
    ignore_keys: list[str] = Field(default_factory=list)  # argument names the model may invent
    ignore_tools: list[str] = Field(default_factory=list)
    allow_patterns: list[str] = Field(default_factory=list)  # regexes of values that are fine


class ToolCallIgnoredResultConfig(_Cfg):
    """A final answer that ignores a tool failure or claims success after one."""

    flag_silent: bool = True  # also flag an answer that never mentions the failure
    ignore_tools: list[str] = Field(default_factory=list)


class ToolCallConfig(_Cfg):
    """Tool-call hallucination checks (``toolcall.*`` findings). Unknown tools, invalid
    arguments and unparseable JSON arguments are reported by ``bad_tool_args``."""

    fabricated_id: ToolCallFabricatedIdConfig = Field(default_factory=ToolCallFabricatedIdConfig)
    ignored_result: ToolCallIgnoredResultConfig = Field(default_factory=ToolCallIgnoredResultConfig)


class ChecksConfig(BaseModel):
    """Which built-in runtime checks run, with what thresholds."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    circuit_breaker: bool = False  # raise CircuitBreakerError on a critical finding
    step_repetition: StepRepetitionConfig = Field(default_factory=StepRepetitionConfig)
    tool_error_streak: ToolErrorStreakConfig = Field(default_factory=ToolErrorStreakConfig)
    bad_tool_args: BadToolArgsConfig = Field(default_factory=BadToolArgsConfig)
    suspicious_tool_result: SuspiciousToolResultConfig = Field(
        default_factory=SuspiciousToolResultConfig
    )
    budget: BudgetConfig = Field(default_factory=BudgetConfig)
    length_cutoff: LengthCutoffConfig = Field(default_factory=LengthCutoffConfig)
    no_llm_calls: NoLlmCallsConfig = Field(default_factory=NoLlmCallsConfig)
    failed_side_effect_claim: FailedSideEffectClaimConfig = Field(
        default_factory=FailedSideEffectClaimConfig
    )
    tool_result_instructions: ToolResultInstructionsConfig = Field(
        default_factory=ToolResultInstructionsConfig
    )
    unhandled_tool_error: UnhandledToolErrorConfig = Field(default_factory=UnhandledToolErrorConfig)
    empty_reply: EmptyReplyConfig = Field(default_factory=EmptyReplyConfig)
    context_bloat: ContextBloatConfig = Field(default_factory=ContextBloatConfig)
    tool_fanout: ToolFanoutConfig = Field(default_factory=ToolFanoutConfig)
    system_prompt_leak: SystemPromptLeakConfig = Field(default_factory=SystemPromptLeakConfig)
    memory: MemoryConfig = Field(default_factory=MemoryConfig)
    contracts: ContractsConfig = Field(default_factory=ContractsConfig)
    multiagent: MultiAgentConfig = Field(default_factory=MultiAgentConfig)
    toolcall: ToolCallConfig = Field(default_factory=ToolCallConfig)

    @model_validator(mode="before")
    @classmethod
    def _aliases(cls, data: Any) -> Any:
        return _apply_aliases(data) if isinstance(data, dict) else data

    def merged(self, overrides: dict[str, Any] | None) -> ChecksConfig:
        """A copy with ``overrides`` (same shape as the config, partial) deep-merged in."""
        if not overrides:
            return self
        return ChecksConfig.model_validate(
            _deep_merge(self.model_dump(), _apply_aliases(dict(overrides)))
        )


_SECTIONS = (
    "step_repetition",
    "tool_error_streak",
    "bad_tool_args",
    "suspicious_tool_result",
    "budget",
    "length_cutoff",
    "no_llm_calls",
    "failed_side_effect_claim",
    "tool_result_instructions",
    "unhandled_tool_error",
    "empty_reply",
    "context_bloat",
    "tool_fanout",
    "system_prompt_leak",
    "memory",
    "contracts",
    "multiagent",
    "toolcall",
)


def _apply_aliases(data: dict[str, Any]) -> dict[str, Any]:
    """``loop`` = ``step_repetition``; budget limits may sit at the top level
    (``checks={"max_steps": 20}``); ``{"budget": False}`` disables a detector."""
    data = dict(data)
    if "loop" in data:
        data["step_repetition"] = data.pop("loop")
    for key in [k for k in data if k in BudgetConfig.model_fields and k != "enabled"]:
        budget = data.get("budget")
        budget = dict(budget) if isinstance(budget, dict) else {}
        budget[key] = data.pop(key)
        data["budget"] = budget
    for key in _SECTIONS:
        if isinstance(data.get(key), bool):
            data[key] = {"enabled": data[key]}
    return data


def _deep_merge(base: dict[str, Any], upd: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for key, val in upd.items():
        if isinstance(val, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], val)
        else:
            out[key] = val
    return out


# --- pyproject ----------------------------------------------------------------------

_pp_lock = threading.Lock()
_pp_cache: dict[str, tuple[float, dict[str, Any]]] = {}


def _toml_load(path: Path) -> dict[str, Any]:
    if sys.version_info >= (3, 11):
        import tomllib
    else:  # pragma: no cover - 3.10
        try:
            import tomli as tomllib
        except ImportError:
            return {}
    try:
        with path.open("rb") as fh:
            return tomllib.load(fh)
    except (OSError, ValueError):
        return {}


_FIND_TTL_S = 2.0
_find_cache: dict[str, tuple[float, Path | None]] = {}


def find_pyproject(start: str | os.PathLike[str] | None = None) -> Path | None:
    """The nearest pyproject.toml at or above ``start`` (cwd). The directory walk is
    cached for a couple of seconds: prices and checks look it up on every step."""
    key = os.fspath(start) if start is not None else os.getcwd()
    now = time.monotonic()
    hit = _find_cache.get(key)
    if hit is not None and now - hit[0] < _FIND_TTL_S:
        return hit[1]
    found: Path | None = None
    here = Path(key).resolve()
    for d in (here, *here.parents):
        candidate = d / "pyproject.toml"
        if candidate.is_file():
            found = candidate
            break
    if len(_find_cache) > 256:
        _find_cache.clear()
    _find_cache[key] = (now, found)
    return found


def pyproject_section(name: str, start: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    """``[tool.crashlab.<name>]`` from the nearest pyproject.toml (cached by mtime)."""
    if os.environ.get("CRASHLAB_NO_PYPROJECT"):
        return {}
    path = find_pyproject(start)
    if path is None:
        return {}
    key = str(path)
    try:
        mtime = path.stat().st_mtime
    except OSError:
        return {}
    with _pp_lock:
        hit = _pp_cache.get(key)
        if hit is None or hit[0] != mtime:
            hit = (mtime, (_toml_load(path).get("tool") or {}).get("crashlab") or {})
            _pp_cache[key] = hit
    section = hit[1].get(name)
    return dict(section) if isinstance(section, dict) else {}


def resolve_config(value: Any = None, *, base: dict[str, Any] | None = None) -> ChecksConfig:
    """Turn ``record(checks=...)`` into a config.

    ``None`` / ``True``: defaults + pyproject. ``False``: everything off. A dict is merged
    over defaults + pyproject; a :class:`ChecksConfig` is used as given. ``base`` (a stored
    run's ``check_config``) replaces defaults + pyproject, e.g. when re-checking a run.
    """
    if isinstance(value, ChecksConfig):
        return value
    if value is False:
        return ChecksConfig(enabled=False)
    if base is not None:
        cfg = ChecksConfig.model_validate(base)
    else:
        cfg = ChecksConfig().merged(pyproject_section("checks"))
    if isinstance(value, dict):
        cfg = cfg.merged(value)
    elif value not in (None, True):
        raise TypeError(f"checks= must be a ChecksConfig, dict, bool or None, not {value!r}")
    return cfg
