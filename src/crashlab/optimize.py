"""Cost and latency optimizer: recorded runs in, concrete savings recommendations out.

``crashlab optimize`` / :func:`optimize` read runs already in the store and answer "what
would make this agent cheaper or faster, and by how much?" with an estimated dollar
figure for every suggestion. Everything is computed offline from the recording and the
price table in :mod:`crashlab.pricing`; nothing is called or changed.

Analyzers (``KINDS``):

* ``cache_repeated_calls`` - identical LLM calls (and identical tool calls) made again
  in the same run, or by different runs; a response cache serves the repeats.
* ``prompt_caching`` - a long stable prefix (tools + system prompt + early history)
  shared by consecutive calls that the provider could bill at the cached-input rate.
* ``trim_history`` / ``dedupe_context`` - history far above a token budget and messages
  copied into the prompt more than once (reuses :func:`crashlab.context_audit.analyze_context`).
* ``prune_tools`` - tool schemas sent on every call but never called (reuses
  :func:`crashlab.context_audit.audit_tool_schemas`).
* ``model_downgrade`` - short, classification-like calls on an expensive model where a
  cheaper model in the price table would fit; carries a ready ``ModelParamPatch`` that
  ``crashlab verify`` / ``repair`` can test.
* ``parallel_tools`` - sequential tool calls with independent arguments.
* ``retry_storm`` / ``wasted_calls`` - the same failing call repeated, and failed calls
  that were still billed.
* ``max_tokens`` - a ``max_tokens`` limit far above any output seen (worst-case spend and
  rate-limit headroom; no direct dollar saving).

Each :class:`Recommendation` carries evidence step refs (``RUN_ID#STEP``), the estimated
saving per run and per 1,000 runs, the latency saved per run, a confidence (0-1) and,
where possible, a patch. Estimates are averages over the analysed runs of the same
agent; recommendations can overlap, so their sum is an upper bound.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any

from .models import Run, Step
from .pricing import Price, price_for, provider_of, step_cost

__all__ = [
    "DOWNGRADES",
    "KINDS",
    "OptimizeReport",
    "Recommendation",
    "combined_patch",
    "optimize",
    "scan_optimize",
]

KINDS = (
    "cache_repeated_calls",
    "prompt_caching",
    "trim_history",
    "dedupe_context",
    "prune_tools",
    "model_downgrade",
    "parallel_tools",
    "retry_storm",
    "wasted_calls",
    "max_tokens",
)

# expensive model -> the next cheaper model of the same family (the closest fit)
DOWNGRADES: dict[str, str] = {
    "gpt-4o": "gpt-4o-mini",
    "gpt-4.1": "gpt-4.1-mini",
    "gpt-4.1-mini": "gpt-4.1-nano",
    "gpt-5": "gpt-5-mini",
    "gpt-5-mini": "gpt-5-nano",
    "o3": "o4-mini",
    "claude-opus-4-5": "claude-sonnet-4-6",
    "claude-sonnet-4-5": "claude-haiku-4-5",
    "claude-sonnet-4-6": "claude-haiku-4-5",
    "gemini-2.5-pro": "gemini-2.5-flash",
    "gemini-3.1-pro-preview": "gemini-3-flash-preview",
    "gemini-3.8-flash": "gemini-3.5-flash-lite",
    "gemini-3-flash-preview": "gemini-3.1-flash-lite",
    "gemini-2.5-flash": "gemini-2.5-flash-lite",
    "openai/gpt-oss-120b": "openai/gpt-oss-20b",
}

MIN_CACHE_PREFIX_TOKENS = 1024  # providers cache prefixes from about this size
CACHE_WINDOW_S = 600.0  # runs further apart than this do not share a warm cache
SIMPLE_OUTPUT_TOKENS = 120  # a call whose output is this short is "simple"
CLASSIFY_OUTPUT_TOKENS = 20  # ... and this short is classification-like
HISTORY_BUDGET_TOKENS = 4000
TRIM_RATIO = 0.5  # share of the history above the budget a trim removes
MAX_TOKENS_FACTOR = 4.0  # a limit this many times the largest output is "far above"
MAX_TOKENS_MIN = 1024
RETRY_STORM_MIN = 3
MIN_PARALLEL_MS = 20.0
_REFS = 8  # evidence refs kept per recommendation


@dataclass
class Recommendation:
    """One concrete saving. Savings are averages per run of the same ``agent``."""

    kind: str
    title: str
    detail: str = ""
    agent: str = ""
    runs: int = 0  # runs it applies to
    occurrences: int = 0  # steps / calls it applies to
    evidence: list[str] = field(default_factory=list)  # "RUN_ID#STEP"
    est_savings_usd: float = 0.0  # per run
    est_savings_per_1k_runs: float = 0.0
    est_latency_ms: float = 0.0  # per run
    total_savings_usd: float = 0.0  # over the analysed runs
    confidence: float = 0.5
    patch: dict[str, Any] | None = None  # a PatchSet as JSON, or None
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def patchset(self) -> Any:
        """The suggested patch as a :class:`crashlab.patch.PatchSet` (None if there is none)."""
        if not self.patch:
            return None
        from .patch import PatchSet

        return PatchSet.model_validate(self.patch)


@dataclass
class OptimizeReport:
    recommendations: list[Recommendation] = field(default_factory=list)
    runs_analyzed: int = 0
    unreadable: list[str] = field(default_factory=list)
    agents: dict[str, int] = field(default_factory=dict)  # agent -> runs

    @property
    def total_savings_usd(self) -> float:
        """Sum over recommendations, per run of the average agent (an upper bound)."""
        return sum(r.est_savings_usd for r in self.recommendations)

    @property
    def total_savings_per_1k_runs(self) -> float:
        return sum(r.est_savings_per_1k_runs for r in self.recommendations)

    @property
    def total_latency_ms(self) -> float:
        return sum(r.est_latency_ms for r in self.recommendations)

    def to_dict(self) -> dict[str, Any]:
        return {
            "runs_analyzed": self.runs_analyzed,
            "agents": self.agents,
            "unreadable": self.unreadable,
            "total_savings_usd": round(self.total_savings_usd, 8),
            "total_savings_per_1k_runs": round(self.total_savings_per_1k_runs, 4),
            "total_latency_ms": round(self.total_latency_ms, 1),
            "recommendations": [r.to_dict() for r in self.recommendations],
        }


@dataclass
class _Raw:
    """One finding in one run, before it is summed over runs."""

    kind: str
    key: tuple[str, ...]
    agent: str
    run_id: str
    steps: list[int]
    title: str
    detail: str = ""
    usd: float = 0.0
    ms: float = 0.0
    confidence: float = 0.5
    patch: dict[str, Any] | None = None
    notes: list[str] = field(default_factory=list)
    count: int = 1


# --- step helpers ---------------------------------------------------------------------


def _int(value: Any) -> int:
    if isinstance(value, bool):
        return 0
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def _chats(run: Run) -> list[Step]:
    return [s for s in sorted(run.steps, key=lambda s: s.idx) if s.operation == "chat"]


def _tools(run: Run) -> list[Step]:
    return [s for s in sorted(run.steps, key=lambda s: s.idx) if s.operation == "execute_tool"]


def _model(step: Step) -> str:
    a = step.attributes or {}
    for key in ("gen_ai.request.model", "gen_ai.response.model"):
        v = a.get(key)
        if isinstance(v, str) and v.strip():
            return v
    return step.name or ""


def _price(step: Step, model: str | None = None) -> Price | None:
    model = model or _model(step)
    if not model:
        return None
    try:
        return price_for(model, provider_of(step.attributes or {}, model), step.started_at)
    except Exception:
        return None


def _usd(step: Step) -> float:
    raw = (step.attributes or {}).get("crashlab.usage.cost_usd")
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return float(raw)
    try:
        return step_cost(step) or 0.0
    except Exception:
        return 0.0


def _in_tokens(step: Step) -> int:
    return _int((step.attributes or {}).get("gen_ai.usage.input_tokens"))


def _out_tokens(step: Step) -> int:
    a = step.attributes or {}
    out = _int(a.get("gen_ai.usage.output_tokens"))
    total = _int(a.get("crashlab.usage.total_tokens"))
    return max(out, total - _in_tokens(step)) if total else out


def _cached_tokens(step: Step) -> int:
    return _int((step.attributes or {}).get("gen_ai.usage.cache_read.input_tokens"))


def _canon(value: Any) -> str:
    return json.dumps(value, sort_keys=True, default=str, ensure_ascii=False)


def _chat_key(step: Step) -> str:
    req = step.request or {}
    blob = _canon(
        [_model(step), req.get("system"), req.get("messages"), req.get("tools"), req.get("params")]
    )
    return hashlib.sha1(blob.encode("utf-8", "replace")).hexdigest()  # noqa: S324


def _tool_key(step: Step) -> str:
    return step.name + ":" + _canon((step.request or {}).get("args"))


def _ref(run: Run, idx: int) -> str:
    return f"{run.run_id}#{idx}"


def _agent_label(step: Step) -> str | None:
    return step.agent


def _end_ms(step: Step) -> float:
    return step.started_at.timestamp() * 1000 + (step.duration_ms or 0.0)


def _secs(a: datetime, b: datetime) -> float:
    return abs((b - a).total_seconds())


def _passed(run: Run) -> bool:
    return run.outcome == "pass" and run.status != "error"


# --- 1. repeated identical calls ------------------------------------------------------


def _repeated_calls(runs: list[Run]) -> list[_Raw]:
    out: list[_Raw] = []
    seen_cross: dict[str, list[tuple[Run, Step]]] = defaultdict(list)
    for run in runs:
        agent = run.name
        groups: dict[str, list[Step]] = defaultdict(list)
        for s in _chats(run):
            if s.error is None and s.response is not None:
                groups[_chat_key(s)].append(s)
        for steps in groups.values():
            seen_cross[_chat_key(steps[0])].append((run, steps[0]))
            if len(steps) < 2:
                continue
            extra = steps[1:]
            temp = ((steps[0].request or {}).get("params") or {}).get("temperature")
            out.append(
                _Raw(
                    "cache_repeated_calls",
                    (agent, "chat"),
                    agent,
                    run.run_id,
                    [s.idx for s in steps],
                    "Cache identical LLM calls",
                    "The same request (model, prompt, tools, params) is sent again within a "
                    "run; a response cache keyed on the request serves the repeats.",
                    usd=sum(_usd(s) for s in extra),
                    ms=sum(s.duration_ms or 0 for s in extra),
                    confidence=0.8 if not temp else 0.6,
                    count=len(extra),
                )  # fmt: skip
            )
        tgroups: dict[str, list[Step]] = defaultdict(list)
        for s in _tools(run):
            if s.error is None:
                tgroups[_tool_key(s)].append(s)
        for steps in tgroups.values():
            if len(steps) < 2:
                continue
            extra = steps[1:]
            ms = sum(s.duration_ms or 0 for s in extra)
            out.append(
                _Raw(
                    "cache_repeated_calls",
                    (agent, "tool", steps[0].name),
                    agent,
                    run.run_id,
                    [s.idx for s in steps],
                    f"Cache repeated {steps[0].name} calls",
                    f"{steps[0].name} runs again with identical arguments in one run. Safe to "
                    "memoize only if the tool is read-only.",
                    ms=ms,
                    confidence=0.5,
                    count=len(extra),
                )  # fmt: skip
            )
    # the same request in several runs: one cached answer serves them all
    for entries in seen_cross.values():
        by_run = {r.run_id for r, _ in entries}
        if len(by_run) < 2:
            continue
        for run, s in entries[1:]:
            out.append(
                _Raw(
                    "cache_repeated_calls",
                    (run.name, "cross-run"),
                    run.name,
                    run.run_id,
                    [s.idx],
                    "Cache identical LLM calls across runs",
                    "The same request is sent by several runs; a shared response cache would "
                    "answer all but the first.",
                    usd=_usd(s),
                    ms=s.duration_ms or 0,
                    confidence=0.5,
                )  # fmt: skip
            )
    return out


# --- 2. prompt caching ----------------------------------------------------------------


def _segments(step: Step) -> list[str]:
    req = step.request or {}
    segs: list[str] = []
    if req.get("tools"):
        segs.append(_canon(req["tools"]))
    if req.get("system"):
        segs.append(_canon(req["system"]))
    segs.extend(_canon(m) for m in req.get("messages") or [])
    return segs


def _prefix_tokens(a: Step, b: Step) -> int:
    """Estimated tokens of the leading request segments ``a`` and ``b`` share."""
    sa, sb = _segments(a), _segments(b)
    shared = 0
    for x, y in zip(sa, sb, strict=False):
        if x != y:
            break
        shared += len(x)
    total = sum(len(x) for x in sb)
    if not shared or not total:
        return 0
    recorded = _in_tokens(b)
    return int(recorded * shared / total) if recorded else shared // 4


def _cache_saving(step: Step, prefix: int) -> tuple[float, int]:
    price = _price(step)
    if price is None or price.cached_input is None or price.cached_input >= price.input:
        return 0.0, 0
    uncached = max(prefix - _cached_tokens(step), 0)
    return uncached * (price.input - price.cached_input) / 1e6, uncached


def _prompt_caching(runs: list[Run]) -> list[_Raw]:
    out: list[_Raw] = []
    first_of: dict[str, tuple[Run, Step]] = {}
    for run in sorted(runs, key=lambda r: r.started_at):
        chats = [s for s in _chats(run) if s.error is None]
        for prev, cur in zip(chats, chats[1:], strict=False):
            if _model(prev) != _model(cur):
                continue
            prefix = _prefix_tokens(prev, cur)
            if prefix < MIN_CACHE_PREFIX_TOKENS:
                continue
            usd, uncached = _cache_saving(cur, prefix)
            if usd <= 0:
                continue
            out.append(_prefix_raw(run, cur, prefix, uncached, usd, "within a run"))
        if chats:
            before = first_of.get(run.name)
            first_of[run.name] = (run, chats[0])
            if before and _model(before[1]) == _model(chats[0]):
                prev_run, prev_step = before
                if _secs(prev_run.started_at, run.started_at) <= CACHE_WINDOW_S:
                    prefix = _prefix_tokens(prev_step, chats[0])
                    usd, uncached = _cache_saving(chats[0], prefix)
                    if prefix >= MIN_CACHE_PREFIX_TOKENS and usd > 0:
                        out.append(_prefix_raw(run, chats[0], prefix, uncached, usd, "across runs"))
    return out


def _prefix_raw(run: Run, step: Step, prefix: int, uncached: int, usd: float, where: str) -> _Raw:
    anthropic = provider_of(step.attributes or {}, _model(step)) == "anthropic"
    note = (
        "Anthropic needs explicit cache_control breakpoints on the stable prefix."
        if anthropic
        else "OpenAI and Gemini cache a stable prefix automatically; keep it byte-identical "
        "and put changing content (user input, timestamps, ids) last."
    )
    return _Raw(
        "prompt_caching", (run.name, _model(step), where), run.name, run.run_id, [step.idx],
        f"Use prompt caching for the stable prefix of {_model(step)} calls ({where})",
        f"~{prefix:,} tokens at the start of the request match the previous call "
        f"({uncached:,} not served from cache). {note}",
        usd=usd, confidence=0.7 if _cached_tokens(step) == 0 else 0.5,
        notes=[note], count=1,
    )  # fmt: skip


# --- 3. oversized context -------------------------------------------------------------


def _context(runs: list[Run], budget: int) -> list[_Raw]:
    from .context_audit import analyze_context

    out: list[_Raw] = []
    by_idx_cache: dict[str, dict[int, Step]] = {}
    for run in runs:
        chats = _chats(run)
        if not chats:
            continue
        by_idx_cache[run.run_id] = {s.idx: s for s in chats}
        try:
            report = analyze_context(run)
        except Exception:
            continue
        for sc in report.steps:
            step = by_idx_cache[run.run_id].get(sc.idx)
            price = _price(step) if step else None
            if step is None or price is None:
                continue
            hist = sum(
                x.estimated_tokens
                for x in sc.sections
                if x.name in ("user_messages", "assistant_messages", "tool_results")
            )
            excess = hist - budget
            if excess > 0:
                saved = int(excess * TRIM_RATIO)
                out.append(
                    _Raw(
                        "trim_history",
                        (run.name, _model(step)),
                        run.name,
                        run.run_id,
                        [sc.idx],
                        f"Trim or summarize conversation history ({_model(step)})",
                        f"The prompt carries {hist:,} tokens of history; keeping a window of "
                        f"~{budget:,} tokens (summarize or drop old tool results) would "
                        f"remove about {int(TRIM_RATIO * 100)}% of the excess. This changes "
                        "what the model sees: verify before adopting.",
                        usd=saved * price.input / 1e6,
                        confidence=0.35,
                    )  # fmt: skip
                )
        for rep in report.repeats:
            for idx in rep.steps:
                step = by_idx_cache[run.run_id].get(idx)
                price = _price(step) if step else None
                if step is None or price is None or rep.count < 2:
                    continue
                tokens = (rep.count - 1) * rep.chars // 4
                out.append(
                    _Raw(
                        "dedupe_context",
                        (run.name, _model(step)),
                        run.name,
                        run.run_id,
                        [idx],
                        f"Stop re-sending duplicated messages ({_model(step)})",
                        f"A {rep.role} message ({rep.preview!r}) is in the prompt {rep.count} "
                        "times; send it once.",
                        usd=tokens * price.input / 1e6,
                        confidence=0.6,
                    )  # fmt: skip
                )
    return out


def _unused_tools(runs: list[Run]) -> list[_Raw]:
    from .context_audit import audit_tool_schemas

    by_agent: dict[str, list[Run]] = defaultdict(list)
    for r in runs:
        by_agent[r.name].append(r)
    out: list[_Raw] = []
    for agent, items in by_agent.items():
        reports = []
        for r in items:
            try:
                reports.append((r, audit_tool_schemas(r)))
            except Exception:
                continue
        called: set[str] = set()
        for _, rep in reports:
            called.update(rep.called)
        for r, rep in reports:
            chats = {s.idx: s for s in _chats(r)}
            for info in rep.tools:
                if info.name in called or not info.defined_steps or info.chars <= 0:
                    continue
                if info.name not in rep.unused:
                    continue
                usd, steps = 0.0, []
                for idx in info.defined_steps:
                    step = chats.get(idx)
                    price = _price(step) if step else None
                    if step is not None and price is not None:
                        usd += info.chars / 4 * price.input / 1e6
                        steps.append(idx)
                if usd <= 0:
                    continue
                conf = min(0.85, 0.3 + 0.1 * len(items))
                out.append(
                    _Raw(
                        "prune_tools",
                        (agent, info.name),
                        agent,
                        r.run_id,
                        steps,
                        f"Stop sending the unused tool schema {info.name}",
                        f"{info.name} (~{info.chars // 4} tokens) is in every request but "
                        f"no run of {agent} calls it ({len(items)} runs seen). Send tools "
                        "only when needed.",
                        usd=usd,
                        confidence=conf,
                        count=len(steps),
                    )  # fmt: skip
                )
    return out


# --- 4. model downgrades --------------------------------------------------------------


def _cheaper(model: str, candidates: dict[str, str]) -> str | None:
    if model in candidates:
        return candidates[model]
    best = ""
    for base in candidates:
        dated = model.startswith(base + "-") and model[len(base) + 1 :].replace("-", "").isdigit()
        if dated and len(base) > len(best):
            best = base
    return candidates[best] if best else None


def _model_downgrades(runs: list[Run], candidates: dict[str, str]) -> list[_Raw]:
    passing: dict[str, set[str]] = defaultdict(set)  # agent -> models seen passing
    for r in runs:
        if _passed(r):
            passing[r.name].update(_model(s) for s in _chats(r) if _model(s))
    # simple share per (agent, model): a swap patch changes every call of that model
    totals: dict[tuple[str, str], int] = defaultdict(int)
    simple: dict[tuple[str, str], int] = defaultdict(int)
    plan: list[tuple[Run, Step, str, float, bool]] = []
    for run in runs:
        ok = _passed(run) or run.outcome == "unknown"
        for s in _chats(run):
            model = _model(s)
            if s.error is not None or not model:
                continue
            totals[(run.name, model)] += 1
            cand = _cheaper(model, candidates)
            out_t = _out_tokens(s)
            if not ok or cand is None or not out_t or out_t > SIMPLE_OUTPUT_TOKENS:
                continue
            old, new = _price(s), _price(s, cand)
            if old is None or new is None:
                continue
            cost_old = (_in_tokens(s) * old.input + out_t * old.output) / 1e6
            cost_new = (_in_tokens(s) * new.input + out_t * new.output) / 1e6
            if cost_old <= 0 or cost_new >= cost_old:
                continue
            usd = _usd(s) * (1 - cost_new / cost_old)
            simple[(run.name, model)] += 1
            plan.append((run, s, cand, usd, out_t <= CLASSIFY_OUTPUT_TOKENS))
    out: list[_Raw] = []
    for run, s, cand, usd, classify in plan:
        model = _model(s)
        share = simple[(run.name, model)] / max(totals[(run.name, model)], 1)
        conf = 0.45 + (0.2 if classify else 0.0)
        seen = cand in passing[run.name]
        if seen:
            conf += 0.25
        agent_label = _agent_label(s)
        patch = None
        notes = [
            "Test it first: crashlab verify RUN --patch FILE (or crashlab repair) replays the "
            "run with the cheaper model and checks the outcome."
        ]
        if share >= 0.8:
            from .patch import ModelParamPatch, PatchSet

            patch = PatchSet.of(ModelParamPatch(model=cand, agent=agent_label)).model_dump(
                mode="json", exclude_none=True
            )
        else:
            notes.append(
                f"Only {int(share * 100)}% of {model} calls are simple, so no blanket swap is "
                "suggested; route the simple calls to the cheaper model."
            )
        if seen:
            notes.append(f"{run.name} also has passing runs on {cand}.")
        out.append(
            _Raw(
                "model_downgrade",
                (run.name, model, cand),
                run.name,
                run.run_id,
                [s.idx],
                f"Use {cand} instead of {model} for short, simple calls",
                f"{model} answers in <= {SIMPLE_OUTPUT_TOKENS} output tokens here "
                f"({int(share * 100)}% of its calls); {cand} is cheaper per token.",
                usd=usd,
                confidence=min(conf, 0.9),
                patch=patch,
                notes=notes,
            )  # fmt: skip
        )
    return out


# --- 5. parallel tool calls -----------------------------------------------------------


def _leaves(value: Any) -> list[str]:
    out: list[str] = []
    if isinstance(value, dict):
        for v in value.values():
            out += _leaves(v)
    elif isinstance(value, (list, tuple)):
        for v in value:
            out += _leaves(v)
    elif isinstance(value, bool) or value is None:
        pass
    elif isinstance(value, (int, float)):
        if abs(value) >= 10:
            out.append(str(value))
    elif isinstance(value, str) and len(value.strip()) >= 3 and value.strip() != "[REDACTED]":
        out.append(value.strip())
    return out


def _depends(later: Step, earlier: Step) -> bool:
    """Does ``later`` use a value that ``earlier`` returned?"""
    produced = _leaves(earlier.result)
    used = _leaves(later.args)
    return any(p == u or (len(p) >= 4 and p in u) for p in produced for u in used)


def _parallel_tools(runs: list[Run]) -> list[_Raw]:
    out: list[_Raw] = []
    for run in runs:
        steps = sorted(run.steps, key=lambda s: s.idx)
        i = 0
        while i < len(steps):
            if steps[i].operation != "execute_tool" or steps[i].error is not None:
                i += 1
                continue
            group = [steps[i]]
            j = i + 1
            while j < len(steps) and steps[j].operation == "execute_tool":
                s = steps[j]
                prev = group[-1]
                sequential = s.started_at.timestamp() * 1000 >= _end_ms(prev) - 0.2 * (
                    prev.duration_ms or 0
                )
                if s.error is not None or not sequential or any(_depends(s, g) for g in group):
                    break
                group.append(s)
                j += 1
            if len(group) >= 2:
                durations = [g.duration_ms or 0.0 for g in group]
                saved = sum(durations) - max(durations)
                if saved >= MIN_PARALLEL_MS:
                    names = tuple(sorted({g.name for g in group}))
                    out.append(
                        _Raw(
                            "parallel_tools",
                            (run.name, *names),
                            run.name,
                            run.run_id,
                            [g.idx for g in group],
                            f"Run {' / '.join(names)} in parallel",
                            f"{len(group)} tool calls run back to back with independent "
                            "arguments; issuing them together (parallel tool calls, "
                            "asyncio.gather) costs only the slowest one.",
                            ms=saved,
                            confidence=0.7,
                        )  # fmt: skip
                    )
            i = max(j, i + 1)
        # tool calls separated by a model turn but not fed by each other
        tools = _tools(run)
        for a, b in zip(tools, tools[1:], strict=False):
            if a.error or b.error or b.idx - a.idx < 2 or a.name == b.name:
                continue
            between = [s for s in steps if a.idx < s.idx < b.idx]
            if any(s.operation == "execute_tool" for s in between) or _depends(b, a):
                continue
            saved = min(a.duration_ms or 0.0, b.duration_ms or 0.0)
            if saved >= MIN_PARALLEL_MS:
                names = tuple(sorted({a.name, b.name}))
                out.append(
                    _Raw(
                        "parallel_tools",
                        (run.name, "cross-turn", *names),
                        run.name,
                        run.run_id,
                        [a.idx, b.idx],
                        f"Ask for {' and '.join(names)} in one model turn",
                        "These tools are called in separate model turns although the second "
                        "call does not use the first result; asking for both at once saves a "
                        "round trip.",
                        ms=saved,
                        confidence=0.3,
                    )  # fmt: skip
                )
    return out


# --- 6. retry storms and wasted calls -------------------------------------------------


def _retries(runs: list[Run]) -> list[_Raw]:
    out: list[_Raw] = []
    for run in runs:
        groups: dict[tuple[str, str], list[Step]] = defaultdict(list)
        for s in run.steps:
            if s.error is None or s.operation not in ("chat", "execute_tool"):
                continue
            key = _chat_key(s) if s.operation == "chat" else _tool_key(s)
            groups[(s.operation, key)].append(s)
        stormed: set[int] = set()
        for (op, _), steps in groups.items():
            if len(steps) < RETRY_STORM_MIN:
                continue
            wasted = steps[1:]  # the first failure was unavoidable
            stormed.update(s.idx for s in steps)
            what = steps[0].name
            out.append(
                _Raw(
                    "retry_storm",
                    (run.name, op, what),
                    run.name,
                    run.run_id,
                    [s.idx for s in steps],
                    f"Stop retrying {what} blindly",
                    f"{what} failed {len(steps)} times with the same request "
                    f"({steps[0].error.type if steps[0].error else 'error'}). Back off, cap "
                    "retries (crashlab.guard) or fail fast.",
                    usd=sum(_usd(s) for s in wasted),
                    ms=sum(s.duration_ms or 0 for s in wasted),
                    confidence=0.8,
                    count=len(wasted),
                )  # fmt: skip
            )
        for s in run.steps:
            if s.operation == "chat" and s.error is not None and s.idx not in stormed:
                usd = _usd(s)
                if usd > 0:
                    out.append(
                        _Raw(
                            "wasted_calls",
                            (run.name, _model(s)),
                            run.name,
                            run.run_id,
                            [s.idx],
                            f"Avoid billed failed {_model(s)} calls",
                            "A call that errored was still billed for its tokens; validate "
                            "the request (size, schema) before sending.",
                            usd=usd,
                            ms=s.duration_ms or 0,
                            confidence=0.5,
                        )  # fmt: skip
                    )
    return out


# --- 7. max_tokens --------------------------------------------------------------------


def _max_tokens(runs: list[Run]) -> list[_Raw]:
    seen: dict[tuple[str, str, int], list[tuple[Run, Step, int]]] = defaultdict(list)
    peak: dict[tuple[str, str], int] = defaultdict(int)
    for run in runs:
        for s in _chats(run):
            if s.error is not None:
                continue
            cap = _int(((s.request or {}).get("params") or {}).get("max_tokens")) or _int(
                (s.attributes or {}).get("gen_ai.request.max_tokens")
            )
            out_t = _out_tokens(s)
            model = _model(s)
            peak[(run.name, model)] = max(peak[(run.name, model)], out_t)
            if cap:
                seen[(run.name, model, cap)].append((run, s, out_t))
    out: list[_Raw] = []
    for (agent, model, cap), entries in seen.items():
        top = peak[(agent, model)]
        if cap < MAX_TOKENS_MIN or cap < MAX_TOKENS_FACTOR * max(top, 1):
            continue
        new_cap = max(256, int(math.ceil(top * 2 / 64.0) * 64))
        price = _price(entries[0][1])
        exposure = (cap - new_cap) * price.output / 1e6 if price else 0.0
        labels = {_agent_label(s) for _, s, _ in entries}
        label = labels.pop() if len(labels) == 1 else None
        from .patch import ModelParamPatch, PatchSet

        patch = PatchSet.of(
            ModelParamPatch(params={"max_tokens": new_cap}, agent=label)
        ).model_dump(mode="json", exclude_none=True)
        for run, s, _ in entries:
            out.append(
                _Raw(
                    "max_tokens",
                    (agent, model, str(cap)),
                    agent,
                    run.run_id,
                    [s.idx],
                    f"Lower max_tokens for {model} from {cap:,} to {new_cap:,}",
                    f"The largest output seen is {top:,} tokens against a limit of {cap:,}. "
                    f"A tighter limit caps a runaway reply (worst case ${exposure:.4f} less "
                    "per call), frees rate-limit headroom and ends stuck generations "
                    "sooner. Billing is by tokens produced, so normal runs cost the same.",
                    confidence=0.6,
                    patch=patch,
                )  # fmt: skip
            )
    return out


# --- assembling -----------------------------------------------------------------------


def _collect(
    source: Any, since: Any, name: str | None, limit: int | None
) -> tuple[list[Run], list[str]]:
    from ._runscan import ScanStats, iter_runs, parse_since
    from .store import Store

    if source is None:
        source = Store()
    if isinstance(source, Run):
        return [source], []
    if isinstance(source, Store):
        cutoff = parse_since(since) if isinstance(since, str) and since else since
        stats = ScanStats()
        runs = []
        for run in iter_runs(source, since=cutoff, name=name, stats=stats):
            runs.append(run)
            if limit and len(runs) >= limit:
                break
        return runs, stats.unreadable
    items = [source] if isinstance(source, str) else list(source)
    runs, store = [], None
    for item in items:
        if isinstance(item, Run):
            runs.append(item)
        else:
            store = store or Store()
            runs.append(store.load_run(str(item)))
    if name:
        runs = [r for r in runs if r.name == name]
    return runs, []


def _finish(raws: list[_Raw], agents: dict[str, int]) -> list[Recommendation]:
    groups: dict[tuple[str, tuple[str, ...]], list[_Raw]] = defaultdict(list)
    for r in raws:
        groups[(r.kind, r.key)].append(r)
    recs: list[Recommendation] = []
    for (kind, _), items in groups.items():
        first = items[0]
        n = max(agents.get(first.agent, 1), 1)
        usd = sum(i.usd for i in items)
        ms = sum(i.ms for i in items)
        weights = [i.usd or 1.0 for i in items]
        conf = sum(i.confidence * w for i, w in zip(items, weights, strict=True)) / sum(weights)
        refs: list[str] = []
        for i in items:
            refs += [f"{i.run_id}#{s}" for s in i.steps]
        notes: list[str] = []
        for i in items:
            for note in i.notes:
                if note not in notes:
                    notes.append(note)
        recs.append(
            Recommendation(
                kind=kind,
                title=first.title,
                detail=first.detail,
                agent=first.agent,
                runs=len({i.run_id for i in items}),
                occurrences=sum(i.count for i in items),
                evidence=refs[:_REFS],
                est_savings_usd=round(usd / n, 8),
                est_savings_per_1k_runs=round(usd / n * 1000, 4),
                est_latency_ms=round(ms / n, 1),
                total_savings_usd=round(usd, 8),
                confidence=round(min(conf, 1.0), 2),
                patch=first.patch,
                notes=notes,
            )  # fmt: skip
        )
    recs.sort(key=lambda r: (-r.est_savings_usd, -r.est_latency_ms, -r.confidence, r.kind, r.title))
    return recs


def scan_optimize(
    source: Any = None,
    *,
    since: Any = None,
    name: str | None = None,
    min_savings: float = 0.0,
    kinds: Iterable[str] | None = None,
    limit_runs: int | None = None,
    candidates: dict[str, str] | None = None,
    history_budget: int = HISTORY_BUDGET_TOKENS,
) -> OptimizeReport:
    """Analyse runs and return an :class:`OptimizeReport`. See :func:`optimize`."""
    wanted = set(kinds) if kinds else set(KINDS)
    bad = wanted - set(KINDS)
    if bad:
        raise ValueError(f"unknown kind {sorted(bad)[0]!r}; choose from {', '.join(KINDS)}")
    runs, unreadable = _collect(source, since, name, limit_runs)
    agents: dict[str, int] = defaultdict(int)
    for r in runs:
        agents[r.name] += 1
    table = {**DOWNGRADES, **(candidates or {})}
    raws: list[_Raw] = []
    steps: list[tuple[set[str], Any]] = [
        ({"cache_repeated_calls"}, lambda: _repeated_calls(runs)),
        ({"prompt_caching"}, lambda: _prompt_caching(runs)),
        ({"trim_history", "dedupe_context"}, lambda: _context(runs, history_budget)),
        ({"prune_tools"}, lambda: _unused_tools(runs)),
        ({"model_downgrade"}, lambda: _model_downgrades(runs, table)),
        ({"parallel_tools"}, lambda: _parallel_tools(runs)),
        ({"retry_storm", "wasted_calls"}, lambda: _retries(runs)),
        ({"max_tokens"}, lambda: _max_tokens(runs)),
    ]
    for kinds_here, fn in steps:
        if kinds_here & wanted:
            raws += [r for r in fn() if r.kind in wanted]
    recs = _finish(raws, agents)
    if min_savings > 0:
        recs = [r for r in recs if r.est_savings_per_1k_runs >= min_savings]
    return OptimizeReport(recs, len(runs), unreadable, dict(agents))


def optimize(source: Any = None, **kwargs: Any) -> list[Recommendation]:
    """Savings recommendations for ``source``, biggest saving first.

    ``source`` is a :class:`crashlab.store.Store` (default: the default store), a
    :class:`Run`, a run id, or an iterable of runs / run ids. Options: ``since``
    (``"7d"`` or a datetime), ``name`` (agent name), ``min_savings`` (drop anything that
    saves less than this many USD per 1,000 runs), ``kinds`` (a subset of :data:`KINDS`),
    ``limit_runs``, ``candidates`` (extra ``{model: cheaper model}`` pairs) and
    ``history_budget`` (tokens of history kept before ``trim_history`` fires).
    """
    return scan_optimize(source, **kwargs).recommendations


def combined_patch(recs: Iterable[Recommendation]) -> tuple[Any, list[str]]:
    """Merge the suggested patches into one :class:`PatchSet` that ``crashlab verify`` /
    ``repair`` / ``fork --patch`` can test. Patches that would overwrite each other (two
    model swaps for the same agent) keep the bigger saving; returns ``(patchset, skipped)``."""
    from .patch import ModelParamPatch, PatchSet

    out = PatchSet()
    skipped: list[str] = []
    taken: set[tuple[str, str | None]] = set()
    for rec in sorted(recs, key=lambda r: -r.est_savings_usd):
        ps = rec.patchset()
        if ps is None:
            continue
        for p in ps.patches:
            kind = "model" if isinstance(p, ModelParamPatch) and p.model else "params"
            if isinstance(p, ModelParamPatch) and p.params:
                kind = "params"
            slot = (kind, p.agent)
            if slot in taken:
                skipped.append(rec.title)
                continue
            taken.add(slot)
            out = out + p
    return out, skipped
