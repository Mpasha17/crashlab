"""Cost, latency and token anomaly detection across the run fleet.

``crashlab anomalies`` / :func:`detect_anomalies` read the runs already in the store and
answer "what is unusually expensive, slow, big or broken right now?" with no thresholds
to configure:

* **outliers** - one run far from what its peers do. Runs are grouped by agent name,
  model and prompt fingerprint (the most specific group that has enough runs), and each
  metric is scored against the group with robust statistics (median / MAD by default;
  ``zscore`` and ``iqr`` are available).
* **shifts** - a change-point: the last N runs of an agent against the baseline before
  them ("cost per run doubled since the last deploy").
* **step outliers** - one LLM call or tool call far slower (or one LLM call far larger)
  than the same model / tool usually is.

Metrics: ``cost``, ``latency``, ``tokens``, ``steps``, ``tool_calls``, ``error_rate``,
plus ``step_latency`` and ``step_tokens`` for the per-step view. Everything is computed
from recorded runs; nothing is sent anywhere unless you pass sinks to
:func:`send_alerts`.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any

from ._runscan import _as_utc
from .models import Run
from .stats import _cost, _duration_s, _median, _parse_since, _pct, _step_model, _tokens
from .store import Store

__all__ = [
    "METHODS",
    "METRICS",
    "SEVERITIES",
    "Anomaly",
    "AnomalyReport",
    "alert_events",
    "detect_anomalies",
    "scan_anomalies",
    "send_alerts",
]

RUN_METRICS = ("cost", "latency", "tokens", "steps", "tool_calls", "error_rate")
STEP_METRICS = ("step_latency", "step_tokens")
METRICS = RUN_METRICS + STEP_METRICS
METHODS = ("mad", "zscore", "iqr")
SEVERITIES = ("low", "medium", "high")
DIRECTIONS = ("high", "low", "both")
GROUP_KEYS = ("agent", "model", "prompt")

DEFAULT_THRESHOLDS = {"mad": 3.5, "zscore": 3.0, "iqr": 1.5}
# a typical measurement error per metric: the smallest scale that is used, and (doubled)
# the smallest absolute change that can be called an anomaly
_UNIT = {
    "cost": 1e-6,
    "latency": 0.01,
    "tokens": 1.0,
    "steps": 1.0,
    "tool_calls": 1.0,
    "error_rate": 0.05,
    "step_latency": 0.01,
    "step_tokens": 1.0,
}
_LABEL = {
    "cost": "cost",
    "latency": "latency",
    "tokens": "tokens",
    "steps": "step count",
    "tool_calls": "tool calls",
    "error_rate": "error rate",
    "step_latency": "latency",
    "step_tokens": "tokens",
}
_MIN_REL_CHANGE = 0.2  # an outlier must also differ from the baseline by this share
_MIN_REL_SHIFT = 0.25  # a shift must move the median by this share
_SHIFT_MIN_SCORE = 3.0  # a shift needs at least this score, whatever --threshold says
_ERROR_RATE_COMMON = 0.2  # errors this common are not outliers; a shift can still fire
_MAD_TO_SIGMA = 1.4826
_MEANAD_TO_SIGMA = 1.2533
_IQR_TO_SIGMA = 1.349


@dataclass
class Anomaly:
    """One unusual measurement.

    ``kind`` is ``outlier`` (a run), ``shift`` (the latest runs against the baseline; ``run_id``
    is the newest of them and ``value`` the median over those runs) or ``step_outlier``
    (one step; ``step`` is its index). ``score`` is the robust z-like distance from
    ``baseline``; ``severity`` is ``low`` / ``medium`` / ``high``.
    """

    run_id: str
    metric: str
    value: float
    baseline: float
    score: float
    severity: str
    explanation: str
    kind: str = "outlier"
    group: str = ""
    agent: str = ""
    step: int | None = None
    started_at: str | None = None
    n_baseline: int = 0
    n_recent: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AnomalyReport:
    """What a scan looked at and what it found (anomalies are worst first)."""

    anomalies: list[Anomaly] = field(default_factory=list)
    runs_scanned: int = 0
    groups: dict[str, int] = field(default_factory=dict)
    skipped_groups: dict[str, int] = field(default_factory=dict)
    unreadable: list[str] = field(default_factory=list)
    method: str = "mad"
    threshold: float = 3.5
    metrics: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# --- numbers -----------------------------------------------------------------------------


def _mean_std(values: Sequence[float]) -> tuple[float, float]:
    n = len(values)
    mean = sum(values) / n
    if n < 2:
        return mean, 0.0
    return mean, math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1))


def _robust_scale(values: Sequence[float], method: str) -> float:
    """A sigma-like spread for ``values`` (before the per-metric floor is applied)."""
    xs = sorted(values)
    med = _median(xs) or 0.0
    if method == "zscore":
        return _mean_std(xs)[1]
    if method == "iqr":
        q1, q3 = _pct(xs, 25), _pct(xs, 75)
        return ((q3 - q1) / _IQR_TO_SIGMA) if q1 is not None and q3 is not None else 0.0
    mad = _median([abs(v - med) for v in xs]) or 0.0
    if mad > 0:
        return mad * _MAD_TO_SIGMA
    return _MEANAD_TO_SIGMA * (sum(abs(v - med) for v in xs) / len(xs))  # MAD is 0: >50% equal


def _floor(metric: str, center: float) -> float:
    return max(0.05 * abs(center), _UNIT[metric])


def _min_delta(metric: str, center: float, rel: float) -> float:
    return max(rel * abs(center), 2 * _UNIT[metric])


class _Baseline:
    """Robust statistics of one group's values; scores a value against them."""

    def __init__(self, metric: str, values: Sequence[float], method: str) -> None:
        self.metric, self.method = metric, method
        self.values = list(values)
        self.n = len(self.values)
        xs = sorted(self.values)
        self.median = _median(xs) or 0.0
        self.q1, self.q3 = _pct(xs, 25) or 0.0, _pct(xs, 75) or 0.0
        self.scale = max(_robust_scale(xs, method if method != "zscore" else "mad"), 0.0)
        self.iqr = self.q3 - self.q1
        self._sum = sum(self.values)
        self._sumsq = sum(v * v for v in self.values)

    def score(self, value: float) -> tuple[float, float]:
        """``(signed score, baseline)``: positive when ``value`` is above the baseline.
        ``zscore`` leaves ``value`` out of the mean and spread so one huge point cannot hide
        itself (with n runs a plain z-score can never exceed (n-1)/sqrt(n))."""
        m = self.metric
        if self.method == "zscore":
            n = self.n - 1
            if n < 2:
                return 0.0, self.median
            s, sq = self._sum - value, self._sumsq - value * value
            mean = s / n
            var = max((sq - n * mean * mean) / (n - 1), 0.0)
            return (value - mean) / max(math.sqrt(var), _floor(m, mean)), mean
        if self.method == "iqr":
            width = max(self.iqr, _floor(m, self.median))
            if value > self.q3:
                return (value - self.q3) / width, self.median
            if value < self.q1:
                return -(self.q1 - value) / width, self.median
            return 0.0, self.median
        return (value - self.median) / max(self.scale, _floor(m, self.median)), self.median


def _severity(score: float, threshold: float) -> str:
    ratio = abs(score) / threshold if threshold > 0 else abs(score)
    return "high" if ratio >= 2.0 else "medium" if ratio >= 1.5 else "low"


def _fmt(metric: str, v: float) -> str:
    if metric == "cost":
        return "$0" if v == 0 else f"${v:.4f}" if abs(v) >= 0.0001 else f"${v:.6f}"
    if metric in ("latency", "step_latency"):
        return f"{v * 1000:.0f}ms" if abs(v) < 1 else f"{v:.2f}s"
    if metric == "error_rate":
        return f"{v * 100:.0f}%"
    if metric in ("tokens", "step_tokens"):
        return f"{v:,.0f}"
    return f"{v:g}"


def _vs(metric: str, value: float, baseline: float) -> str:
    if baseline > 0 and value >= 0:
        ratio = value / baseline
        phrase = f"{ratio:.1f}x" if ratio >= 1 else f"{ratio * 100:.0f}% of"
        return f"{_fmt(metric, value)}, {phrase} the typical {_fmt(metric, baseline)}"
    return f"{_fmt(metric, value)} against a typical {_fmt(metric, baseline)}"


# --- reducing runs to numbers --------------------------------------------------------------


@dataclass
class _StepRec:
    idx: int
    operation: str
    key: str  # model for a chat step, tool name for a tool step
    name: str
    seconds: float
    tokens: float | None


@dataclass
class _Rec:
    run_id: str
    agent: str
    model: str
    prompt: str
    started: datetime | None
    metrics: dict[str, float | None]
    errored: bool
    steps: list[_StepRec] = field(default_factory=list)

    @property
    def started_iso(self) -> str | None:
        return self.started.isoformat() if self.started else None


def _step_tokens(step: Any) -> float | None:
    a = step.attributes or {}
    raw = a.get("crashlab.usage.total_tokens")
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return float(raw)
    try:
        inp, out = a.get("gen_ai.usage.input_tokens"), a.get("gen_ai.usage.output_tokens")
        if inp is None and out is None:
            return None
        return float(int(inp or 0) + int(out or 0))
    except (TypeError, ValueError):
        return None


def _common(values: Iterable[str | None]) -> str:
    counts = Counter(v for v in values if v)
    return counts.most_common(1)[0][0] if counts else "-"


def _reduce(run: Run) -> _Rec:
    from .prompts import step_prompt

    chat = [s for s in run.steps if s.operation == "chat"]
    tools = [s for s in run.steps if s.operation == "execute_tool"]
    n_steps = len(run.steps) or run.usage.steps
    n_tools = len(tools) if run.steps else run.usage.tool_calls
    failed = sum(1 for s in run.steps if s.error is not None) if run.steps else run.usage.errors
    errored = run.status == "error" or run.error is not None
    prompts = []
    for s in chat:
        try:
            info = step_prompt(s)
        except Exception:  # an odd request shape must not hide the run
            info = None
        prompts.append(info["id"] if info else None)
    steps = []
    for s in run.steps:
        if s.operation == "chat":
            key = _step_model(s) or s.name
        elif s.operation == "execute_tool":
            key = s.name
        else:
            continue
        steps.append(
            _StepRec(
                s.idx,
                s.operation,
                key,
                s.name,
                max(float(s.duration_ms or 0.0), 0.0) / 1000.0,
                _step_tokens(s) if s.operation == "chat" else None,
            )
        )
    return _Rec(
        run_id=run.run_id,
        agent=run.name or run.entrypoint or "-",
        model=_common(_step_model(s) for s in chat),
        prompt=_common(prompts),
        started=_as_utc(run.started_at),
        metrics={
            "cost": _cost(run),
            "latency": _duration_s(run),
            "tokens": float(_tokens(run)),
            "steps": float(n_steps),
            "tool_calls": float(n_tools),
            "error_rate": 1.0 if errored else (failed / n_steps if n_steps else 0.0),
        },
        errored=errored,
        steps=steps,
    )


def _load(
    store: Store, window: int, name: str | None, report: AnomalyReport
) -> list[_Rec]:  # fmt: skip
    """The newest ``window`` runs of every agent name, oldest first."""
    seen: Counter[str] = Counter()
    recs: list[_Rec] = []
    for row in store.list_runs(limit=None, name=name):
        agent = str(row.get("name") or "")
        if seen[agent] >= window:
            continue
        seen[agent] += 1
        try:
            run = store.load_run(row["run_id"])
        except Exception:  # a half-written or hand-edited run must not stop the scan
            report.unreadable.append(row["run_id"])
            continue
        try:
            recs.append(_reduce(run))
        except Exception:
            report.unreadable.append(row["run_id"])
    report.runs_scanned = len(recs)
    recs.sort(key=lambda r: (r.started.timestamp() if r.started else 0.0, r.run_id))
    return recs


def _group(
    recs: list[_Rec], group_by: Sequence[str], min_runs: int
) -> dict[str, tuple[list[_Rec], set[str]]]:  # fmt: skip
    """``{label: (baseline runs, ids of the runs judged against it)}``.

    A run is judged inside the most specific group (agent / model / prompt) that has
    ``min_runs`` runs. The rest fall back to a coarser group (down to the agent name
    alone); that group's baseline is every run with the coarser key, but only the fallen
    back runs are judged against it, so a rarely used model is compared with its agent."""
    levels = [tuple(group_by[:k]) for k in range(len(group_by), 0, -1)]
    out: dict[str, tuple[list[_Rec], set[str]]] = {}
    pending = recs
    for i, level in enumerate(levels):
        everyone: dict[tuple[str, ...], list[_Rec]] = defaultdict(list)
        for r in recs:
            everyone[tuple(getattr(r, k) for k in level)].append(r)
        mine: dict[tuple[str, ...], list[_Rec]] = defaultdict(list)
        for r in pending:
            mine[tuple(getattr(r, k) for k in level)].append(r)
        leftover: list[_Rec] = []
        for key, items in mine.items():
            base = everyone[key]
            if len(base) >= min_runs or i == len(levels) - 1:
                out[" / ".join(key)] = (base, {r.run_id for r in items})
            else:
                leftover.extend(items)
        pending = leftover
    return out


# --- detection -----------------------------------------------------------------------------


def _wanted(score: float, direction: str, threshold: float) -> bool:
    if direction == "high":
        return score >= threshold
    if direction == "low":
        return -score >= threshold
    return abs(score) >= threshold


def _run_outliers(
    group: str,
    recs: list[_Rec],
    metric: str,
    *,
    method: str,
    threshold: float,
    direction: str,
    min_runs: int,
    since: datetime | None,
    judged: set[str],
) -> list[Anomaly]:
    pairs = [(r, r.metrics.get(metric)) for r in recs]
    pairs = [(r, v) for r, v in pairs if v is not None]
    if len(pairs) < min_runs:
        return []
    if metric == "error_rate" and sum(v > 0 for _, v in pairs) / len(pairs) > _ERROR_RATE_COMMON:
        return []
    base = _Baseline(metric, [v for _, v in pairs], method)
    found = []
    for rec, value in pairs:
        if rec.run_id not in judged:
            continue
        if since is not None and rec.started is not None and rec.started < since:
            continue
        score, center = base.score(value)
        if not _wanted(score, direction, threshold):
            continue
        if abs(value - center) < _min_delta(metric, center, _MIN_REL_CHANGE):
            continue
        found.append(
            Anomaly(
                run_id=rec.run_id,
                metric=metric,
                value=value,
                baseline=center,
                score=round(score, 2),
                severity=_severity(score, threshold),
                explanation=(
                    f"{_LABEL[metric]} {_vs(metric, value, center)} for {group} "
                    f"(n={base.n}, {method} score {score:+.1f})"
                ),
                kind="outlier",
                group=group,
                agent=rec.agent,
                started_at=rec.started_iso,
                n_baseline=base.n,
            )
        )
    return found


def _shift(
    agent: str,
    recs: list[_Rec],
    metric: str,
    *,
    method: str,
    threshold: float,
    direction: str,
    min_runs: int,
    shift_window: int,
    since: datetime | None,
) -> tuple[Anomaly, set[str]] | None:
    n = len(recs)
    k = min(shift_window, n - min_runs)
    if k < 3:
        return None
    recent, prior = recs[-k:], recs[:-k]
    if since is not None and recent[-1].started is not None and recent[-1].started < since:
        return None
    limit = max(threshold, _SHIFT_MIN_SCORE)
    ids = {r.run_id for r in recent}
    last = recent[-1]
    if metric == "error_rate":
        xb, nb = sum(r.errored for r in prior), len(prior)
        xr = sum(r.errored for r in recent)
        from .prompts import two_proportion_z

        score = two_proportion_z(xb, nb, xr, k)[0]
        value, center = xr / k, xb / nb
        if not _wanted(score, direction, limit) or abs(value - center) < 0.1:
            return None
        text = (
            f"error rate went from {center * 100:.0f}% ({xb}/{nb} runs) to {value * 100:.0f}% "
            f"({xr}/{k} runs) over the last {k} runs of {agent} (z {score:+.1f})"
        )
    else:
        rv = [v for r in recent if (v := r.metrics.get(metric)) is not None]
        pv = [v for r in prior if (v := r.metrics.get(metric)) is not None]
        if len(rv) < 3 or len(pv) < min_runs:
            return None
        center = _median(pv) or 0.0
        value = _median(rv) or 0.0
        scale = max(_robust_scale(pv, method), _floor(metric, center))
        score = (value - center) / (scale / math.sqrt(len(rv)))
        if not _wanted(score, direction, limit):
            return None
        if abs(value - center) < _min_delta(metric, center, _MIN_REL_SHIFT):
            return None
        change = f"{(value - center) / center * 100:+.0f}%" if center else "from zero"
        text = (
            f"median {_LABEL[metric]} of the last {len(rv)} runs of {agent} is "
            f"{_fmt(metric, value)} against {_fmt(metric, center)} over the {len(pv)} runs "
            f"before them ({change}; score {score:+.1f})"
        )
    return (
        Anomaly(
            run_id=last.run_id,
            metric=metric,
            value=value,
            baseline=center,
            score=round(score, 2),
            severity=_severity(score, limit),
            explanation=text,
            kind="shift",
            group=agent,
            agent=agent,
            started_at=last.started_iso,
            n_baseline=len(prior),
            n_recent=k,
        ),
        ids,
    )


def _step_outliers(
    recs: list[_Rec],
    metric: str,
    *,
    method: str,
    threshold: float,
    direction: str,
    min_runs: int,
    since: datetime | None,
) -> list[Anomaly]:
    """The worst step of each run, for steps of the same agent and model (or tool)."""
    groups: dict[tuple[str, str, str], list[tuple[_Rec, _StepRec, float]]] = defaultdict(list)
    for r in recs:
        for s in r.steps:
            if metric == "step_tokens":
                value = s.tokens if s.operation == "chat" else None
            else:
                value = s.seconds
            if value is not None:
                groups[(r.agent, s.operation, s.key)].append((r, s, value))
    worst: dict[str, Anomaly] = {}
    for (agent, operation, key), items in groups.items():
        if len(items) < min_runs:
            continue
        base = _Baseline(metric, [v for _, _, v in items], method)
        for rec, step, value in items:
            if since is not None and rec.started is not None and rec.started < since:
                continue
            score, center = base.score(value)
            if not _wanted(score, direction, threshold):
                continue
            if abs(value - center) < _min_delta(metric, center, _MIN_REL_CHANGE):
                continue
            what = f"{'LLM call' if operation == 'chat' else 'tool'} {key}"
            anomaly = Anomaly(
                run_id=rec.run_id,
                metric=metric,
                value=value,
                baseline=center,
                score=round(score, 2),
                severity=_severity(score, threshold),
                explanation=(
                    f"step {step.idx} ({what}) {_LABEL[metric]} "
                    f"{_vs(metric, value, center)} over {base.n} similar steps of {agent} "
                    f"({method} score {score:+.1f})"
                ),
                kind="step_outlier",
                group=f"{agent} / {key}",
                agent=agent,
                step=step.idx,
                started_at=rec.started_iso,
                n_baseline=base.n,
            )
            cur = worst.get(rec.run_id)
            if cur is None or abs(anomaly.score) > abs(cur.score):
                worst[rec.run_id] = anomaly
    return list(worst.values())


def _check_args(
    metric: str | Sequence[str] | None,
    method: str,
    threshold: float | None,
    window: int,
    direction: str,
    min_runs: int,
    group_by: Sequence[str],
    min_severity: str,
    shift_window: int,
) -> tuple[list[str], float, list[str]]:
    if method not in METHODS:
        raise ValueError(f"method must be one of {', '.join(METHODS)}, not {method!r}")
    if direction not in DIRECTIONS:
        raise ValueError(f"direction must be one of {', '.join(DIRECTIONS)}, not {direction!r}")
    if min_severity not in SEVERITIES:
        raise ValueError(f"severity must be one of {', '.join(SEVERITIES)}, not {min_severity!r}")
    if threshold is not None and threshold <= 0:
        raise ValueError("threshold must be > 0")
    if window < 3:
        raise ValueError("window must be >= 3")
    if min_runs < 3:
        raise ValueError("min_runs must be >= 3")
    if shift_window < 3:
        raise ValueError("shift_window must be >= 3")
    if isinstance(metric, str):
        metric = [metric]
    names: list[str] = []
    for m in metric or ["all"]:
        if m == "all":
            names.extend(METRICS)
        elif m in METRICS:
            names.append(m)
        else:
            raise ValueError(f"unknown metric {m!r}: use {', '.join(METRICS)} or all")
    names = list(dict.fromkeys(names))
    bad = [g for g in group_by if g not in GROUP_KEYS]
    if bad or not group_by:
        raise ValueError(f"group_by takes {', '.join(GROUP_KEYS)}, not {list(group_by)!r}")
    keys = [g for g in GROUP_KEYS if g in group_by]
    return names, threshold if threshold is not None else DEFAULT_THRESHOLDS[method], keys


def scan_anomalies(
    store: Store,
    metric: str | Sequence[str] | None = None,
    window: int = 200,
    method: str = "mad",
    threshold: float | None = None,
    *,
    since: datetime | str | None = None,
    name: str | None = None,
    direction: str = "high",
    min_runs: int = 8,
    shifts: bool = True,
    shift_window: int = 10,
    group_by: Sequence[str] = GROUP_KEYS,
    min_severity: str = "low",
) -> AnomalyReport:
    """:func:`detect_anomalies` plus what was scanned (groups, unreadable runs)."""
    metrics, thr, keys = _check_args(
        metric, method, threshold, window, direction, min_runs, group_by, min_severity,
        shift_window,
    )  # fmt: skip
    cutoff = _parse_since(since)
    report = AnomalyReport(method=method, threshold=thr, metrics=metrics)
    recs = _load(store, window, name, report)

    run_metrics = [m for m in metrics if m in RUN_METRICS]
    step_metrics = [m for m in metrics if m in STEP_METRICS]
    found: list[Anomaly] = []
    in_shift: set[tuple[str, str, str]] = set()  # (agent, metric, run id)

    by_agent: dict[str, list[_Rec]] = defaultdict(list)
    for r in recs:
        by_agent[r.agent].append(r)
    if shifts:
        for agent, items in by_agent.items():
            for m in run_metrics:
                hit = _shift(
                    agent, items, m, method=method, threshold=thr, direction=direction,
                    min_runs=min_runs, shift_window=shift_window, since=cutoff,
                )  # fmt: skip
                if hit:
                    found.append(hit[0])
                    in_shift.update((agent, m, rid) for rid in hit[1])

    groups = _group(recs, keys, min_runs)
    for label, (items, judged) in groups.items():
        report.groups[label] = len(items)
        if len(items) < min_runs:
            report.skipped_groups[label] = len(items)
            continue
        for m in run_metrics:
            for a in _run_outliers(
                label, items, m, method=method, threshold=thr, direction=direction,
                min_runs=min_runs, since=cutoff, judged=judged,
            ):  # fmt: skip
                if (a.agent, m, a.run_id) not in in_shift:  # the shift already says it
                    found.append(a)
    for m in step_metrics:
        for items in by_agent.values():
            found.extend(
                _step_outliers(
                    items,
                    m,
                    method=method,
                    threshold=thr,
                    direction=direction,
                    min_runs=min_runs,
                    since=cutoff,
                )  # fmt: skip
            )
    floor = SEVERITIES.index(min_severity)
    found = [a for a in found if SEVERITIES.index(a.severity) >= floor]
    found.sort(key=lambda a: (-SEVERITIES.index(a.severity), -abs(a.score), a.run_id, a.metric))
    report.anomalies = found
    return report


def detect_anomalies(
    store: Store,
    metric: str | Sequence[str] | None = None,
    window: int = 200,
    method: str = "mad",
    threshold: float | None = None,
    *,
    since: datetime | str | None = None,
    name: str | None = None,
    direction: str = "high",
    min_runs: int = 8,
    shifts: bool = True,
    shift_window: int = 10,
    group_by: Sequence[str] = GROUP_KEYS,
    min_severity: str = "low",
) -> list[Anomaly]:
    """Unusual runs, shifts and steps in ``store``, worst first.

    ``metric``: one name or a list from ``cost``, ``latency``, ``tokens``, ``steps``,
    ``tool_calls``, ``error_rate``, ``step_latency``, ``step_tokens`` (default: all).
    ``window``: how many of each agent's newest runs form the baseline. ``method``:
    ``mad`` (median / MAD, default), ``zscore`` or ``iqr``; ``threshold`` is its cutoff
    (3.5, 3.0 and 1.5 by default). ``since`` (``"1d"``, an ISO date or a datetime) only
    limits what is *reported*; the baseline still uses the whole window. ``direction``:
    ``high`` (default), ``low`` or ``both``. ``group_by``: any of ``agent``, ``model``,
    ``prompt``; a run joins the most specific group with at least ``min_runs`` runs.
    Shifts compare the last ``shift_window`` runs of an agent with the runs before them
    and need a score of at least 3 whatever ``threshold`` is. A group with fewer than
    ``min_runs`` runs is skipped. Raises ``ValueError`` on a bad argument.
    """
    return scan_anomalies(
        store, metric, window, method, threshold, since=since, name=name, direction=direction,
        min_runs=min_runs, shifts=shifts, shift_window=shift_window, group_by=group_by,
        min_severity=min_severity,
    ).anomalies  # fmt: skip


# --- alerts --------------------------------------------------------------------------------

_ALERT_SEVERITY = {"low": "warn", "medium": "error", "high": "critical"}


def alert_events(anomalies: Iterable[Anomaly]) -> list[Any]:
    """The anomalies as :class:`crashlab.alerts.AlertEvent` s (``kind="anomaly"``)."""
    from .alerts import AlertEvent

    events = []
    for a in anomalies:
        events.append(
            AlertEvent(
                kind="anomaly",
                signature=f"anomaly:{a.kind}:{a.metric}",
                run_id=a.run_id,
                agent_name=a.agent,
                message=f"{a.severity} {a.kind.replace('_', ' ')}: {a.explanation}",
                severity=_ALERT_SEVERITY.get(a.severity, "warn"),
                cost_usd=a.value if a.metric == "cost" else None,
                latency_ms=a.value * 1000 if a.metric in ("latency", "step_latency") else None,
            )
        )
    return events


def send_alerts(anomalies: Iterable[Anomaly], sinks: Sequence[Any]) -> int:
    """Emit every anomaly to every sink (:class:`~crashlab.alerts.WebhookSink`,
    ``JsonlSink``, ``CallbackSink``). A failing sink is skipped, never raised. Returns the
    number of events built."""
    events = alert_events(anomalies)
    for event in events:
        for sink in sinks:
            try:
                sink.emit(event)
            except Exception:  # delivery must not break the scan
                continue
    return len(events)
