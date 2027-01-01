"""``crashlab top``: an htop-style live dashboard of agent runs.

Two layers: :func:`snapshot` is a pure data layer (store in, :class:`DashboardState`
out; no terminal, no sleeping) and :func:`render` turns a state into a Rich renderable.
In-progress runs are found the way ``crashlab watch`` finds them: the store index rows
whose status is ``running``. The anomaly and guard numbers need those modules and are
imported lazily, so a missing or failing one just leaves its count as ``None``.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from ._isotime import parse_iso
from .store import Store

__all__ = [
    "DashboardState",
    "FleetTotals",
    "RunRow",
    "parse_window",
    "render",
    "snapshot",
]

MAX_ROWS = 1000  # newest index rows looked at per snapshot
FINDING_RUNS = 100  # flagged runs loaded for findings / guard counts
LAST_STEP_RUNS = 20  # running runs whose cassette is read for the "last step" column


@dataclass
class RunRow:
    run_id: str
    name: str
    status: str
    outcome: str
    steps: int
    cost_usd: float | None
    tokens: int
    elapsed_s: float | None
    started_at: str
    last_step: str = ""
    active: bool = False
    failed: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class FleetTotals:
    runs: int = 0
    active: int = 0
    finished: int = 0
    failed: int = 0
    runs_per_min: float = 0.0
    pass_rate: float | None = None
    cost_usd: float = 0.0
    cost_per_hour: float = 0.0
    tokens: int = 0
    p50_latency_s: float | None = None
    p95_latency_s: float | None = None


@dataclass
class DashboardState:
    generated_at: str = ""
    window_s: float = 3600.0
    name: str | None = None
    active: list[RunRow] = field(default_factory=list)
    recent: list[RunRow] = field(default_factory=list)
    totals: FleetTotals = field(default_factory=FleetTotals)
    top_failing: list[dict[str, Any]] = field(default_factory=list)
    findings: list[dict[str, Any]] = field(default_factory=list)
    anomaly_count: int | None = None
    guard_violations: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def parse_window(value: str | float | int) -> float:
    """``"90s"``, ``"15m"``, ``"1h"``, ``"2d"``, ``"1w"`` or plain seconds -> seconds."""
    if isinstance(value, (int, float)):
        secs = float(value)
    else:
        text = str(value).strip().lower()
        units = {"s": 1.0, "m": 60.0, "h": 3600.0, "d": 86400.0, "w": 604800.0}
        try:
            mult = units.get(text[-1:], 1.0)
            secs = float(text[:-1] if text[-1:] in units else text) * mult
        except ValueError:
            raise ValueError(f"--window expects 90s / 15m / 1h / 2d, not {value!r}") from None
    if not math.isfinite(secs) or secs <= 0:
        raise ValueError(f"--window must be > 0, not {value!r}")
    return secs


def _dt(value: Any) -> datetime | None:
    if isinstance(value, datetime):
        dt = value
    elif isinstance(value, str) and value:
        try:
            dt = parse_iso(value)
        except ValueError:
            return None
    else:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def _percentile(values: list[float], q: float) -> float | None:
    """Linear-interpolated percentile (``q`` in 0..100); None for no values."""
    if not values:
        return None
    vals = sorted(values)
    pos = (len(vals) - 1) * q / 100.0
    lo, hi = math.floor(pos), math.ceil(pos)
    return vals[lo] + (vals[hi] - vals[lo]) * (pos - lo)


def _is_failed(row: dict[str, Any]) -> bool:
    return row.get("status") == "error" or row.get("outcome") == "fail"


def _last_step(store: Store, run_id: str) -> str:
    from .store.cassette import read_cassette

    try:
        steps = read_cassette(Path(store.cassette_path(run_id)))
    except Exception:  # being written, or damaged: show nothing
        return ""
    if not steps:
        return ""
    s = steps[-1]
    what = "tool" if s.operation == "execute_tool" else s.operation
    text = f"#{s.idx} {what} {s.name or ''}".strip()
    return text + (" !" if s.error is not None else "")


def _row(store: Store, r: dict[str, Any], now: datetime, *, last: bool) -> RunRow:
    started, ended = _dt(r.get("started_at")), _dt(r.get("ended_at"))
    active = r.get("status") == "running"
    elapsed: float | None = None
    if started is not None:
        end = now if active or ended is None else ended
        elapsed = max(0.0, (end - started).total_seconds())
    return RunRow(
        run_id=r["run_id"],
        name=r.get("name") or "",
        status=r.get("status") or "",
        outcome=r.get("outcome") or "",
        steps=int(r.get("steps") or 0),
        cost_usd=r.get("cost_usd"),
        tokens=int(r.get("total_tokens") or 0),
        elapsed_s=elapsed,
        started_at=str(r.get("started_at") or ""),
        last_step=_last_step(store, r["run_id"]) if last else "",
        active=active,
        failed=_is_failed(r),
    )


def _anomaly_count(store: Store, window_s: float, name: str | None) -> int | None:
    try:
        from .anomaly import scan_anomalies

        since = datetime.now(timezone.utc) - timedelta(seconds=window_s)
        return len(scan_anomalies(store, since=since, name=name).anomalies)
    except Exception:  # module missing or a store it cannot read: no number
        return None


def snapshot(
    store: Store | None = None,
    *,
    window: str | float = "1h",
    name: str | None = None,
    recent: int = 15,
    now: datetime | None = None,
    with_anomalies: bool = True,
    with_findings: bool = True,
) -> DashboardState:
    """One frame of data: runs started inside ``window`` (plus every running run),
    fleet totals, top failing agents, the latest findings and the anomaly / guard counts."""
    store = store or Store()
    window_s = parse_window(window)
    now = now or datetime.now(timezone.utc)
    cutoff = now - timedelta(seconds=window_s)
    rows = store.list_runs(limit=MAX_ROWS, name=name)  # newest first

    inside: list[dict[str, Any]] = []
    for r in rows:
        started = _dt(r.get("started_at"))
        if r.get("status") == "running" or (started is not None and started >= cutoff):
            inside.append(r)

    running = [r for r in inside if r.get("status") == "running"]
    finished = [r for r in inside if r.get("status") != "running"]
    failed = [r for r in finished if _is_failed(r)]

    lat: list[float] = []
    for r in finished:
        s, e = _dt(r.get("started_at")), _dt(r.get("ended_at"))
        if s is not None and e is not None:
            lat.append(max(0.0, (e - s).total_seconds()))
    cost = sum(float(r.get("cost_usd") or 0.0) for r in inside)
    started_in_window = [r for r in inside if (_dt(r.get("started_at")) or now) >= cutoff]
    totals = FleetTotals(
        runs=len(inside),
        active=len(running),
        finished=len(finished),
        failed=len(failed),
        runs_per_min=round(len(started_in_window) / (window_s / 60.0), 4),
        pass_rate=(round((len(finished) - len(failed)) / len(finished), 4) if finished else None),
        cost_usd=round(cost, 6),
        cost_per_hour=round(cost / (window_s / 3600.0), 6),
        tokens=sum(int(r.get("total_tokens") or 0) for r in inside),
        p50_latency_s=_percentile(lat, 50),
        p95_latency_s=_percentile(lat, 95),
    )

    by_agent: dict[str, list[int]] = {}
    for r in finished:
        c = by_agent.setdefault(r.get("name") or "", [0, 0])
        c[0] += 1
        c[1] += int(_is_failed(r))
    top_failing = [
        {"name": n, "failed": f, "runs": t, "fail_rate": round(f / t, 4)}
        for n, (t, f) in by_agent.items()
        if f
    ]
    top_failing.sort(key=lambda d: (-d["failed"], -d["fail_rate"], d["name"]))

    state = DashboardState(
        generated_at=now.isoformat(),
        window_s=window_s,
        name=name,
        active=[_row(store, r, now, last=i < LAST_STEP_RUNS) for i, r in enumerate(running)],
        recent=[_row(store, r, now, last=False) for r in finished[: max(0, recent)]],
        totals=totals,
        top_failing=top_failing[:5],
    )

    guard_on = False
    try:
        from . import guard as _guard  # noqa: F401

        guard_on = True
    except Exception:
        pass
    if guard_on:
        state.guard_violations = 0
    if with_findings:
        _collect_findings(store, inside, state, guard_on)
    if with_anomalies:
        state.anomaly_count = _anomaly_count(store, window_s, name)
    return state


def _collect_findings(
    store: Store, inside: list[dict[str, Any]], state: DashboardState, guard_on: bool
) -> None:
    out: list[dict[str, Any]] = []
    flagged = [r for r in inside if int(r.get("flag_count") or 0) > 0][:FINDING_RUNS]
    for r in flagged:
        try:
            meta = store._load_meta(r["run_id"])  # findings live in the run row, no cassette
        except Exception:
            continue
        for f in meta.findings:
            if guard_on and f.kind.startswith("guard."):
                state.guard_violations = (state.guard_violations or 0) + 1
            out.append(
                {
                    "run_id": r["run_id"],
                    "agent": r.get("name") or "",
                    "kind": f.kind,
                    "severity": f.severity,
                    "step": f.step,
                    "message": f.message,
                }
            )
    state.findings = out[:8]  # newest runs first


# --- rendering -----------------------------------------------------------------------------

_STATUS_STYLE = {"running": "cyan", "ok": "green", "error": "bold red", "interrupted": "magenta"}
_SEV_STYLE = {"error": "bold red", "critical": "bold red", "warn": "yellow", "info": "dim"}


def _dur(s: float | None) -> str:
    if s is None:
        return "-"
    if s < 60:
        return f"{s:.1f}s"
    if s < 3600:
        return f"{int(s // 60)}m{int(s % 60):02d}s"
    return f"{int(s // 3600)}h{int(s % 3600 // 60):02d}m"


def _money(v: float | None) -> str:
    if v is None:
        return "-"
    return f"${v:.4f}" if v < 1 else f"${v:,.2f}"


def _window_label(secs: float) -> str:
    for unit, size in (("d", 86400), ("h", 3600), ("m", 60)):
        if secs >= size and secs % size == 0:
            return f"{int(secs // size)}{unit}"
    return f"{secs:g}s"


def _runs_table(title: str, rows: list[RunRow], empty: str) -> Any:
    from rich.markup import escape
    from rich.table import Table
    from rich.text import Text

    t = Table(title=title, title_justify="left", expand=True, pad_edge=False)
    for col, right in (("run", 0), ("agent", 0), ("status", 0), ("steps", 1), ("cost", 1),
                       ("tokens", 1), ("elapsed", 1), ("last step", 0)):  # fmt: skip
        t.add_column(col, justify="right" if right else "left", no_wrap=True, overflow="ellipsis")
    if not rows:
        t.add_row(Text(empty, style="dim"), "", "", "", "", "", "", "")
    for r in rows:
        label = "running" if r.active else ("FAIL" if r.failed else (r.status or "-"))
        style = "bold red" if r.failed else _STATUS_STYLE.get(r.status, "")
        t.add_row(
            escape(r.run_id[-8:]),
            escape(r.name),
            Text(label, style=style),
            str(r.steps),
            _money(r.cost_usd),
            f"{r.tokens:,}",
            _dur(r.elapsed_s),
            escape(r.last_step),
        )
    return t


def render(state: DashboardState) -> Any:
    """A Rich renderable: header, active and recent runs, fleet totals, failing agents,
    findings. Plain data in, no terminal access."""
    from rich.console import Group
    from rich.markup import escape
    from rich.panel import Panel
    from rich.table import Table
    from rich.text import Text

    tt = state.totals
    pass_txt = "-" if tt.pass_rate is None else f"{tt.pass_rate * 100:.0f}%"
    pass_style = (
        "dim" if tt.pass_rate is None else "green" if tt.pass_rate >= 0.9
        else "yellow" if tt.pass_rate >= 0.6 else "bold red"
    )  # fmt: skip
    head = Text()
    head.append("crashlab top", style="bold")
    head.append(f"  window {_window_label(state.window_s)}")
    if state.name:
        head.append(f"  agent {state.name}")
    head.append(f"  {tt.active} running  ", style="cyan")
    head.append(f"{tt.runs} runs  {tt.failed} failed", style="red" if tt.failed else "")
    anom = "-" if state.anomaly_count is None else str(state.anomaly_count)
    guard = "-" if state.guard_violations is None else str(state.guard_violations)
    head.append(f"  anomalies {anom}  guard violations {guard}")

    fleet = Table.grid(padding=(0, 2))
    fleet.add_column(style="dim")
    fleet.add_column(justify="right")
    fleet.add_row("runs/min", f"{tt.runs_per_min:.2f}")
    fleet.add_row("pass rate", Text(pass_txt, style=pass_style))
    fleet.add_row("cost/hr", _money(tt.cost_per_hour))
    fleet.add_row("cost total", _money(tt.cost_usd))
    fleet.add_row("tokens", f"{tt.tokens:,}")
    fleet.add_row("p50 latency", _dur(tt.p50_latency_s))
    fleet.add_row("p95 latency", _dur(tt.p95_latency_s))

    fail = Table.grid(padding=(0, 2))
    fail.add_column()
    fail.add_column(justify="right")
    fail.add_column(justify="right", style="dim")
    for d in state.top_failing:
        fail.add_row(
            escape(d["name"]), f"{d['failed']}/{d['runs']}", f"{d['fail_rate'] * 100:.0f}%"
        )
    if not state.top_failing:
        fail.add_row(Text("no failing agents", style="dim"), "", "")

    fnd = Table.grid(padding=(0, 1))
    fnd.add_column(no_wrap=True)
    fnd.add_column(no_wrap=True)
    fnd.add_column(overflow="ellipsis", no_wrap=True)
    for f in state.findings:
        fnd.add_row(
            Text(str(f["severity"]), style=_SEV_STYLE.get(str(f["severity"]), "")),
            escape(f["kind"]),
            escape(f"{f['agent']} {f['message']}"),
        )
    if not state.findings:
        fnd.add_row(Text("no findings", style="dim"), "", "")

    grid = Table.grid(expand=True, padding=(0, 1))
    grid.add_column(ratio=1)
    grid.add_column(ratio=1)
    grid.add_row(
        Panel(fleet, title="fleet", title_align="left"),
        Panel(fail, title="top failing agents", title_align="left"),
    )
    return Group(
        head,
        _runs_table("active runs", state.active, "no runs in progress"),
        _runs_table("recent runs", state.recent, "no runs in this window"),
        grid,
        Panel(fnd, title="latest findings", title_align="left"),
    )
