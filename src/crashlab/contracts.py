"""Tool contracts: what each tool of an agent normally accepts, returns and costs.

:func:`infer_contracts` reads recorded runs and writes one contract per tool: a JSON
schema of its arguments and of its results, typical latency (p50 / p95 / max), error rate
and a few example values. :func:`check_contracts` compares a run with those contracts and
reports :class:`~crashlab.models.Finding` s (the ``contracts.*`` runtime checks, also run by
``crashlab check`` once a contracts file exists):

``contracts.argument_drift``    the agent called a tool with new, missing or mistyped arguments
``contracts.result_drift``      a tool's result changed shape (an upstream API changed)
``contracts.unknown_tool``      a tool the contracts have never seen was called
``contracts.latency_regression`` a tool call was far slower than its recorded p95

:func:`generate_from_schema` builds a value that satisfies a schema; ``crashlab.mock_tools``
uses it to serve results generated from a contract. Everything is deterministic and local.
"""

from __future__ import annotations

import json
import math
import os
import sys
import threading
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from .checks.detectors import Detector, History, as_text, excerpt
from .models import Evidence, Finding, Run, Step

CONTRACTS_VERSION = 1
CONTRACT_FILE = "contracts.json"
MOCK_ATTR = "crashlab.tool.mock"  # set on steps served by crashlab.mock_tools
KINDS = (
    "contracts.argument_drift",
    "contracts.result_drift",
    "contracts.unknown_tool",
    "contracts.latency_regression",
)
_MAX_DEPTH = 8
_MAX_PROPS = 60  # an object with more keys than this is a dict of ids, not a record
_MAX_EXAMPLES = 3
_SAMPLE_CAP = 5000  # latency samples kept per tool while inferring


class ContractError(ValueError):
    """A contracts file that cannot be read or written."""


# --- schema inference -------------------------------------------------------------------


def _type_name(v: Any) -> str:
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "boolean"
    if isinstance(v, int):
        return "integer"
    if isinstance(v, float):
        return "number"
    if isinstance(v, str):
        return "string"
    if isinstance(v, (list, tuple)):
        return "array"
    if isinstance(v, Mapping):
        return "object"
    return "string"  # anything exotic was stored as its repr


def _types(schema: dict[str, Any]) -> set[str]:
    t = schema.get("type")
    if t is None:
        return set()
    return {t} if isinstance(t, str) else set(t)


def _set_types(schema: dict[str, Any], types: set[str]) -> None:
    if "integer" in types and "number" in types:
        types = types - {"integer"}
    ordered = sorted(types)
    schema["type"] = ordered[0] if len(ordered) == 1 else ordered


def schema_of(value: Any, _depth: int = 0) -> dict[str, Any]:
    """The JSON schema of one value (objects list every key as required)."""
    t = _type_name(value)
    out: dict[str, Any] = {"type": t}
    if _depth >= _MAX_DEPTH:
        return out
    if t == "object":
        items = list(value.items())[:_MAX_PROPS]
        out["properties"] = {str(k): schema_of(v, _depth + 1) for k, v in items}
        out["required"] = sorted(out["properties"])
        if len(value) > _MAX_PROPS:
            out["additionalProperties"] = True
    elif t == "array" and value:
        merged: dict[str, Any] | None = None
        for v in list(value)[:100]:
            s = schema_of(v, _depth + 1)
            merged = s if merged is None else merge_schemas(merged, s)
        out["items"] = merged
    return out


def merge_schemas(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    """The schema both ``a`` and ``b`` satisfy: types unioned, properties merged, a key
    required only if both sides require it."""
    ta, tb = _types(a), _types(b)
    # integer is a number: 1 and 1.5 -> number
    out: dict[str, Any] = {}
    _set_types(out, ta | tb)
    if "object" in ta | tb:
        pa = a.get("properties") if "object" in ta else None
        pb = b.get("properties") if "object" in tb else None
        props: dict[str, Any] = {}
        for src in (pa or {}, pb or {}):
            for k, s in src.items():
                props[k] = merge_schemas(props[k], s) if k in props else s
        out["properties"] = props
        ra = set(a.get("required") or []) if "object" in ta else set()
        rb = set(b.get("required") or []) if "object" in tb else set()
        out["required"] = sorted(ra & rb) if (pa is not None and pb is not None) else []
        if a.get("additionalProperties") or b.get("additionalProperties"):
            out["additionalProperties"] = True
    if "array" in ta | tb:
        ia = a.get("items") if "array" in ta else None
        ib = b.get("items") if "array" in tb else None
        if ia and ib:
            out["items"] = merge_schemas(ia, ib)
        elif ia or ib:
            out["items"] = ia or ib
    return out


def infer_schema(values: Iterable[Any]) -> dict[str, Any] | None:
    """One schema for every value in ``values`` (None when there are none)."""
    merged: dict[str, Any] | None = None
    for v in values:
        s = schema_of(v)
        merged = s if merged is None else merge_schemas(merged, s)
    return merged


# --- schema diff ------------------------------------------------------------------------


class Drift(BaseModel):
    """One way a value differs from its schema."""

    model_config = ConfigDict(extra="forbid")

    kind: str  # missing | unexpected | type
    path: str
    detail: str

    @property
    def code(self) -> str:
        return f"{self.kind}:{self.path}"


def _fits(value: Any, types: set[str]) -> bool:
    if not types:
        return True
    t = _type_name(value)
    if t in types:
        return True
    return t == "integer" and "number" in types


def diff_value(value: Any, schema: dict[str, Any] | None, path: str = "$") -> list[Drift]:
    """How ``value`` differs from ``schema``: missing required keys, keys the schema has
    never seen, and values of another type."""
    if not isinstance(schema, dict) or not schema:
        return []
    out: list[Drift] = []
    types = _types(schema)
    if not _fits(value, types):
        want = "/".join(sorted(types))
        out.append(Drift(kind="type", path=path,
                         detail=f"{path} is {_type_name(value)}, expected {want}"))  # fmt: skip
        return out
    if isinstance(value, Mapping) and "object" in types:
        props = schema.get("properties") or {}
        for key in schema.get("required") or []:
            if key not in value:
                out.append(Drift(kind="missing", path=f"{path}.{key}",
                                 detail=f"missing key {path}.{key}"))  # fmt: skip
        open_ = bool(schema.get("additionalProperties")) or not props
        for key, v in value.items():
            k = str(key)
            if k in props:
                out.extend(diff_value(v, props[k], f"{path}.{k}"))
            elif not open_:
                out.append(Drift(kind="unexpected", path=f"{path}.{k}",
                                 detail=f"new key {path}.{k}"))  # fmt: skip
    elif isinstance(value, (list, tuple)) and "array" in types and schema.get("items"):
        seen: set[str] = set()
        for v in list(value)[:50]:
            for d in diff_value(v, schema["items"], f"{path}[]"):
                if d.code not in seen:
                    seen.add(d.code)
                    out.append(d)
    return out


# --- contract model ---------------------------------------------------------------------


class ToolContract(BaseModel):
    """What one tool normally accepts, returns and costs."""

    model_config = ConfigDict(extra="ignore")

    name: str
    calls: int = 0
    errors: int = 0
    error_rate: float = 0.0
    side_effects: bool | None = None
    arguments: dict[str, Any] = Field(default_factory=dict)
    result: dict[str, Any] | None = None
    latency_ms: dict[str, float] = Field(default_factory=dict)  # min / p50 / p95 / max / mean
    examples: dict[str, list[Any]] = Field(default_factory=dict)  # arguments / results


class Contracts(BaseModel):
    """The contracts of every tool seen in a set of runs."""

    model_config = ConfigDict(extra="ignore")

    version: int = CONTRACTS_VERSION
    runs: int = 0
    generated_at: str | None = None
    tools: dict[str, ToolContract] = Field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        return self.model_dump(mode="json")

    def save(self, path: str | os.PathLike[str]) -> Path:
        """Write ``path``: TOML when it ends in ``.toml``, JSON otherwise."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        if p.suffix.lower() == ".toml":
            text = _to_toml(self.to_json())
        else:
            text = json.dumps(self.to_json(), indent=2, sort_keys=False, ensure_ascii=False)
        tmp = p.with_name(p.name + ".tmp")
        tmp.write_text(text + "\n", "utf-8")
        os.replace(tmp, p)
        return p

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> Contracts:
        p = Path(path)
        try:
            raw = p.read_text("utf-8")
        except OSError as exc:
            raise ContractError(f"cannot read contracts file {p}: {exc.strerror or exc}") from exc
        try:
            data = _toml_loads(raw) if p.suffix.lower() == ".toml" else json.loads(raw)
        except ValueError as exc:
            raise ContractError(
                f"{p} is not valid {p.suffix.lstrip('.') or 'JSON'}: {exc}"
            ) from exc
        if not isinstance(data, dict) or not isinstance(data.get("tools", {}), dict):
            raise ContractError(f"{p} is not a crashlab contracts file (no 'tools' table)")
        for name, tool in list(data.get("tools", {}).items()):
            if isinstance(tool, dict):
                tool.setdefault("name", name)
        try:
            return cls.model_validate(data)
        except ValueError as exc:
            raise ContractError(f"{p} is not a crashlab contracts file: {exc}") from exc


def _toml_loads(text: str) -> dict[str, Any]:
    if sys.version_info >= (3, 11):
        import tomllib
    else:  # pragma: no cover - 3.10
        import tomli as tomllib
    return tomllib.loads(text)


def _toml_value(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        if math.isnan(v):
            return "nan"
        if math.isinf(v):
            return "inf" if v > 0 else "-inf"
        return repr(v)
    if isinstance(v, str):
        return json.dumps(v, ensure_ascii=False)
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_toml_value(x) for x in v if x is not None) + "]"
    if isinstance(v, Mapping):
        body = ", ".join(
            f"{json.dumps(str(k), ensure_ascii=False)} = {_toml_value(x)}"
            for k, x in v.items()
            if x is not None
        )
        return "{ " + body + " }" if body else "{}"
    return json.dumps(str(v), ensure_ascii=False)


def _to_toml(data: dict[str, Any]) -> str:
    """TOML has no null: ``None`` values are dropped (only example values can hold them)."""
    lines = [f"version = {int(data.get('version', CONTRACTS_VERSION))}",
             f"runs = {int(data.get('runs', 0))}"]  # fmt: skip
    if data.get("generated_at"):
        lines.append(f"generated_at = {_toml_value(data['generated_at'])}")
    for name, tool in (data.get("tools") or {}).items():
        lines.append("")
        lines.append(f"[tools.{json.dumps(name, ensure_ascii=False)}]")
        for k, v in tool.items():
            if v is not None:
                lines.append(f"{k} = {_toml_value(v)}")
    return "\n".join(lines)


# --- inference --------------------------------------------------------------------------


def _percentile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    rank = max(1, math.ceil(q * len(sorted_vals)))
    return sorted_vals[min(rank, len(sorted_vals)) - 1]


def _shrink(v: Any, depth: int = 0) -> Any:
    if isinstance(v, str):
        return v if len(v) <= 200 else v[:200]
    if isinstance(v, Mapping):
        if depth >= 4:
            return {}
        return {str(k): _shrink(x, depth + 1) for k, x in list(v.items())[:30]}
    if isinstance(v, (list, tuple)):
        return [_shrink(x, depth + 1) for x in list(v)[:3]]
    return v


def _is_mock(step: Step) -> bool:
    return bool(step.attributes.get(MOCK_ATTR))


def _usable(step: Step) -> bool:
    """A step that tells us about the real tool: it ran (or was recorded) for real."""
    return (
        step.operation == "execute_tool"
        and not _is_mock(step)
        and step.source in ("live", "cassette", "fake")
    )


def contracts_from_runs(runs: Iterable[Run], *, examples: bool = True) -> Contracts:
    """Infer a :class:`Contracts` from loaded runs (no file is written)."""
    args_s: dict[str, dict[str, Any] | None] = {}
    res_s: dict[str, dict[str, Any] | None] = {}
    stats: dict[str, dict[str, Any]] = {}
    n_runs = 0
    for run in runs:
        n_runs += 1
        for s in sorted(run.steps, key=lambda s: s.idx):
            if not _usable(s):
                continue
            if s.source == "cassette" and run.replay_of:
                continue  # a replay repeats its source run; do not count it twice
            st = stats.setdefault(
                s.name,
                {
                    "calls": 0,
                    "errors": 0,
                    "lat": [],
                    "se": None,
                    "ex_a": [],
                    "ex_r": [],
                    "seen": set(),
                },
            )
            st["calls"] += 1
            if s.attributes.get("crashlab.tool.side_effects") is not None:
                st["se"] = bool(s.attributes["crashlab.tool.side_effects"])
            args = s.args if isinstance(s.args, dict) else {}
            a = schema_of(args)
            args_s[s.name] = a if args_s.get(s.name) is None else merge_schemas(args_s[s.name], a)  # type: ignore[arg-type]
            if s.error is not None:
                st["errors"] += 1
            else:
                r = schema_of(s.result)
                res_s[s.name] = r if res_s.get(s.name) is None else merge_schemas(res_s[s.name], r)  # type: ignore[arg-type]
                if s.source == "live" and len(st["lat"]) < _SAMPLE_CAP:
                    st["lat"].append(float(s.duration_ms or 0.0))
                if examples:
                    key = json.dumps([args, s.result], sort_keys=True, default=str)
                    if len(st["ex_a"]) < _MAX_EXAMPLES and key not in st["seen"]:
                        st["seen"].add(key)
                        st["ex_a"].append(_shrink(args))
                        st["ex_r"].append(_shrink(s.result))
    tools: dict[str, ToolContract] = {}
    for name in sorted(stats):
        st = stats[name]
        lat = sorted(st["lat"])
        latency: dict[str, float] = {}
        if lat:
            latency = {
                "min": round(lat[0], 1),
                "p50": round(_percentile(lat, 0.5), 1),
                "p95": round(_percentile(lat, 0.95), 1),
                "max": round(lat[-1], 1),
                "mean": round(sum(lat) / len(lat), 1),
            }
        tools[name] = ToolContract(
            name=name,
            calls=st["calls"],
            errors=st["errors"],
            error_rate=round(st["errors"] / st["calls"], 4) if st["calls"] else 0.0,
            side_effects=st["se"],
            arguments=args_s.get(name) or {"type": "object"},
            result=res_s.get(name),
            latency_ms=latency,
            examples={"arguments": st["ex_a"], "results": st["ex_r"]} if st["ex_a"] else {},
        )
    from datetime import datetime, timezone

    return Contracts(
        runs=n_runs,
        generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        tools=tools,
    )


def default_contracts_path(store: Any = None) -> Path:
    """``<store>/contracts.json`` (``.crashlab/contracts.json`` by default); an existing
    ``contracts.toml`` next to it is used when there is no JSON file."""
    from .store import Store

    root = (store or Store()).root
    js, toml = root / CONTRACT_FILE, root / "contracts.toml"
    return toml if toml.is_file() and not js.is_file() else js


def infer_contracts(
    source: Any = None,
    *,
    name: str | None = None,
    limit: int | None = 200,
    path: str | os.PathLike[str] | None = None,
    write: bool = True,
    examples: bool = True,
) -> Contracts:
    """Infer a contract per tool from recorded runs and write the contracts file.

    ``source`` is a :class:`~crashlab.store.Store` (default: the current store), a
    :class:`~crashlab.models.Run`, or an iterable of runs. ``name`` limits a store to one
    agent's runs and ``limit`` to its newest N runs. The file goes to ``path`` (``.toml``
    for TOML), or ``<store>/contracts.json`` for a store; runs given directly are only
    written when ``path`` is set. ``write=False`` just returns the contracts.
    ``examples=False`` leaves example arguments and results out of the file.
    """
    from .store import Store

    target: Path | None = Path(path) if path is not None else None
    if source is None:
        source = Store()
    if isinstance(source, Store):
        if target is None and write:
            target = source.root / CONTRACT_FILE
        runs = [source.load_run(r["run_id"]) for r in source.list_runs(limit=limit, name=name)]
    elif isinstance(source, Run):
        runs = [source]
    else:
        runs = list(source)
    contracts = contracts_from_runs(runs, examples=examples)
    if write and target is not None:
        contracts.save(target)
    return contracts


def load_contracts(source: Any = None) -> Contracts:
    """A :class:`Contracts` from itself, a dict, a path, or (None) the store's file."""
    if isinstance(source, Contracts):
        return source
    if isinstance(source, Mapping):
        return Contracts.model_validate(dict(source))
    return Contracts.load(source if source is not None else default_contracts_path())


# --- checking ---------------------------------------------------------------------------


def _cfg(config: Any) -> Any:
    if config is None:
        from .checks.config import ContractsConfig

        return ContractsConfig()
    return config


def _enabled(cfg: Any, section: str) -> bool:
    sub = getattr(cfg, section, None)
    return bool(getattr(sub, "enabled", True))


def _ev(step: Step, fld: str, value: Any) -> Evidence:
    return Evidence(step_idx=step.idx, field=fld, quote=excerpt(as_text(value)))


def _add(
    found: dict[str, Finding], kind: str, severity: str, key: str, step: Step,
    message: str, evidence: Evidence,
) -> None:  # fmt: skip
    f = found.get(key)
    if f is None:
        found[key] = Finding(kind=kind, severity=severity, step=step.idx, steps=[step.idx],  # type: ignore[arg-type]
                             message=message, evidence=[evidence], key=key)  # fmt: skip
        return
    if step.idx not in f.steps:
        f.steps.append(step.idx)
        if len(f.evidence) < 3:
            f.evidence.append(evidence)


def _describe(drifts: list[Drift], limit: int = 4) -> str:
    parts = [d.detail for d in drifts[:limit]]
    if len(drifts) > limit:
        parts.append(f"+{len(drifts) - limit} more")
    return "; ".join(parts)


def check_contracts(run: Run, contracts: Any = None, *, config: Any = None) -> list[Finding]:
    """Compare a run's tool calls with ``contracts`` and return the ``contracts.*`` findings.

    ``contracts`` is a :class:`Contracts`, a path, a dict, or None for the store's file.
    ``config`` is a :class:`~crashlab.checks.config.ContractsConfig` (thresholds, which
    checks run, ``ignore_tools``). Steps served by ``crashlab.mock_tools`` are skipped.
    """
    cfg = _cfg(config)
    book = load_contracts(contracts)
    ignore = set(cfg.ignore_tools)
    found: dict[str, Finding] = {}
    for step in sorted(run.steps, key=lambda s: s.idx):
        if step.operation != "execute_tool" or _is_mock(step) or step.name in ignore:
            continue
        if step.source not in ("live", "cassette", "fake"):
            continue
        tc = book.tools.get(step.name)
        if tc is None:
            if _enabled(cfg, "unknown_tool"):
                _add(found, "contracts.unknown_tool", "warn", f"unknown:{step.name}", step,
                     f"tool {step.name!r} is not in the contracts: it was never seen in the "
                     "runs the contracts were inferred from (a new or renamed tool)",
                     _ev(step, "args", step.args))  # fmt: skip
            continue
        if _enabled(cfg, "argument_drift"):
            drifts = diff_value(step.args if isinstance(step.args, dict) else {}, tc.arguments)
            if drifts:
                bad = any(d.kind != "unexpected" for d in drifts)
                sig = "|".join(sorted(d.code for d in drifts))
                _add(found, "contracts.argument_drift", "error" if bad else "warn",
                     f"args:{step.name}:{sig}", step,
                     f"tool {step.name!r} was called with arguments that differ from its "
                     f"contract: {_describe(drifts)}",
                     _ev(step, "args", step.args))  # fmt: skip
        if step.error is None and tc.result is not None and _enabled(cfg, "result_drift"):
            drifts = diff_value(step.result, tc.result)
            if drifts:
                bad = any(d.kind != "unexpected" for d in drifts)
                sig = "|".join(sorted(d.code for d in drifts))
                _add(found, "contracts.result_drift", "error" if bad else "warn",
                     f"result:{step.name}:{sig}", step,
                     f"tool {step.name!r} returned a result whose shape differs from its "
                     f"contract (did the upstream API change?): {_describe(drifts)}",
                     _ev(step, "result", step.result))  # fmt: skip
        lat = cfg.latency_regression
        if lat.enabled and step.source == "live" and step.error is None:
            p95 = float(tc.latency_ms.get("p95") or 0.0)
            if tc.calls >= lat.min_calls and p95 > 0:
                limit = max(p95 * lat.factor, p95 + lat.min_delta_ms)
                if step.duration_ms > limit:
                    key = f"latency:{step.name}"
                    msg = (f"tool {step.name!r} took {step.duration_ms:,.0f} ms at step "
                           f"{step.idx}; its contract has p95 {p95:,.0f} ms over {tc.calls} "
                           f"calls (limit {limit:,.0f} ms)")  # fmt: skip
                    _add(found, "contracts.latency_regression", "warn", key, step, msg,
                         Evidence(step_idx=step.idx, field="duration_ms",
                                  quote=f"{step.duration_ms:.0f}"))  # fmt: skip
    return list(found.values())


# --- the contracts.* detectors ----------------------------------------------------------


_cache_lock = threading.Lock()
_cache: dict[str, tuple[tuple[float, int], Contracts]] = {}


def _load_cached(path: Path) -> Contracts | None:
    try:
        st = path.stat()
    except OSError:
        return None
    sig = (st.st_mtime, st.st_size)
    key = str(path)
    with _cache_lock:
        hit = _cache.get(key)
        if hit is not None and hit[0] == sig:
            return hit[1]
    try:
        loaded = Contracts.load(path)
    except ContractError:
        return None
    with _cache_lock:
        if len(_cache) > 32:
            _cache.clear()
        _cache[key] = (sig, loaded)
    return loaded


def resolve_contracts_path(cfg: Any) -> Path:
    if getattr(cfg, "path", None):
        return Path(cfg.path).expanduser()
    from .store import crashlab_dir

    root = crashlab_dir()
    js, toml = root / CONTRACT_FILE, root / "contracts.toml"
    return toml if toml.is_file() and not js.is_file() else js


class _ContractDetector(Detector):
    """Runs :func:`check_contracts` once per run and reports one ``contracts.*`` kind."""

    def __init__(self, cfg: Any, contracts: Contracts) -> None:
        super().__init__(cfg)
        self.contracts = contracts

    def on_end(self, run: Run, h: History) -> list[Finding]:
        shadow = run.model_copy(update={"steps": list(h.steps), "findings": []})
        return [f for f in check_contracts(shadow, self.contracts, config=self.cfg)
                if f.kind == self.kind]  # fmt: skip


class ArgumentDrift(_ContractDetector):
    kind = "contracts.argument_drift"


class ResultDrift(_ContractDetector):
    kind = "contracts.result_drift"


class UnknownTool(_ContractDetector):
    kind = "contracts.unknown_tool"


class LatencyRegression(_ContractDetector):
    kind = "contracts.latency_regression"


def build_detectors(cfg: Any) -> list[Detector]:
    """The enabled ``contracts.*`` detectors; none when there is no contracts file."""
    contracts = _load_cached(resolve_contracts_path(cfg))
    if contracts is None or not contracts.tools:
        return []
    pairs = (
        (cfg.argument_drift, ArgumentDrift),
        (cfg.result_drift, ResultDrift),
        (cfg.unknown_tool, UnknownTool),
        (cfg.latency_regression, LatencyRegression),
    )
    return [cls(cfg, contracts) for c, cls in pairs if c.enabled]


# --- generating values from a schema ----------------------------------------------------


def generate_from_schema(schema: Any, *, seed: int | None = 0, name: str = "value") -> Any:
    """A value that satisfies ``schema`` (a contract's argument or result schema).

    Objects get every known property, arrays one item, strings look like ``"<name>-1234"``
    (``name`` is the property they sit under), numbers are small and positive. The same
    ``seed`` gives the same value; unions use their first non-null type.
    """
    import random

    rng = random.Random(seed)

    def gen(s: Any, key: str, depth: int) -> Any:
        if not isinstance(s, dict) or depth > _MAX_DEPTH:
            return None
        if "const" in s:
            return s["const"]
        if s.get("enum"):
            return s["enum"][0]
        types = sorted(_types(s), key=lambda t: (t == "null", t))
        if not types and "properties" in s:
            types = ["object"]
        t = types[0] if types else "string"
        if t == "object":
            props = s.get("properties") or {}
            return {k: gen(v, k, depth + 1) for k, v in props.items()}
        if t == "array":
            item = s.get("items")
            return [gen(item, key, depth + 1)] if item else []
        if t == "string":
            return f"{key}-{rng.randint(1000, 9999)}"
        if t == "integer":
            return rng.randint(1, 100)
        if t == "number":
            return round(rng.uniform(1, 100), 2)
        if t == "boolean":
            return True
        return None

    return gen(schema, name, 0)
