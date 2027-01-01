"""USD cost estimates for LLM calls.

``step_cost(step)`` prices one recorded chat step from its token counts, using (in order)
prices you set (``crashlab.pricing.set_price(...)`` or ``[tool.crashlab.prices]`` in
``pyproject.toml``), a small built-in table of list prices, and LiteLLM's cost map when
LiteLLM is installed. Calls to a local server (Ollama, vLLM, LM Studio on localhost) cost
0. Anything else returns ``None``: an unknown model is never guessed.

These are list-price *estimates*: free tiers, batch discounts, regional surcharges and
negotiated rates are not modelled.
"""

from __future__ import annotations

import importlib.util
import os
import sys
import threading
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any

PRICES_AS_OF = "2026-10-18"


@dataclass(frozen=True)
class Price:
    """USD per 1M tokens. ``cached_input`` applies to cache-read input tokens and
    ``cache_write`` to cache-creation tokens (Anthropic); both default to ``input``."""

    input: float
    output: float
    cached_input: float | None = None
    cache_write: float | None = None
    until: date | None = None  # last day this price applies (inclusive)
    source: str = "builtin"


def _p(
    i: float, o: float, c: float | None = None, w: float | None = None, until: str | None = None
) -> Price:  # noqa: E501
    return Price(i, o, c, w, date.fromisoformat(until) if until else None)


# provider -> model -> [prices, oldest first]; checked against the providers' pricing pages
# on PRICES_AS_OF (OpenAI, Anthropic, Groq, Google AI for Developers).
_GEMINI_FLASH = [_p(0.75, 3.75, 0.075, until="2026-12-31"), _p(1.50, 7.50, 0.15)]
BUILTIN: dict[str, dict[str, list[Price]]] = {
    "openai": {
        "gpt-4o-mini": [_p(0.15, 0.60, 0.075)],
        "gpt-4o": [_p(2.50, 10.00, 1.25)],
        "gpt-4.1": [_p(2.00, 8.00, 0.50)],
        "gpt-4.1-mini": [_p(0.40, 1.60, 0.10)],
        "gpt-4.1-nano": [_p(0.10, 0.40, 0.025)],
        "gpt-5": [_p(1.25, 10.00, 0.125)],
        "gpt-5-mini": [_p(0.25, 2.00, 0.025)],
        "gpt-5-nano": [_p(0.05, 0.40, 0.005)],
        "o3": [_p(2.00, 8.00, 0.50)],
        "o4-mini": [_p(1.10, 4.40, 0.275)],
    },
    "anthropic": {
        "claude-haiku-4-5": [_p(1.00, 5.00, 0.10, 1.25)],
        "claude-sonnet-4-5": [_p(3.00, 15.00, 0.30, 3.75)],
        "claude-sonnet-4-6": [_p(3.00, 15.00, 0.30, 3.75)],
        "claude-opus-4-5": [_p(5.00, 25.00, 0.50, 6.25)],
    },
    "groq": {
        "openai/gpt-oss-120b": [_p(0.15, 0.60, 0.075)],
        "openai/gpt-oss-20b": [_p(0.075, 0.30, 0.0375)],
    },
    "gemini": {
        "gemini-4-carbon": [_p(2.00, 10.00, 0.10, until="2026-11-30"), _p(4.00, 20.00, 0.20)],
        "gemini-4-argon": [_p(2.00, 10.00, 0.10, until="2026-11-30"), _p(4.00, 20.00, 0.20)],
        "gemini-4-neon": [_p(3.00, 15.00, 0.15)],
        "gemini-4-hydrogen": [_p(1.50, 7.50, 0.075)],
        "gemini-3.8-flash": _GEMINI_FLASH,
        "gemini-3.7-flash": _GEMINI_FLASH,  # deprecated, served by 3.8 Flash
        "gemini-3.6-flash": _GEMINI_FLASH,
        "gemini-3.5-flash-lite": [_p(0.30, 2.50, 0.03)],
        "gemini-3.1-flash-lite": [_p(0.25, 1.50, 0.025)],
        "gemini-3.1-pro-preview": [_p(2.00, 12.00, 0.20)],
        "gemini-3-flash-preview": [_p(0.50, 3.00, 0.05)],
        # 2.5 Pro / Flash: official rates until they reroute on 2026-12-01
        "gemini-2.5-pro": [
            _p(1.25, 10.00, 0.125, until="2026-11-30"),
            _p(0.75, 3.75, 0.075, until="2026-12-31"),  # routed to 3.8 Flash
            _p(1.50, 7.50, 0.15),
        ],
        "gemini-2.5-flash": [_p(0.30, 2.50, 0.03)],
        "gemini-2.5-flash-lite": [_p(0.10, 0.40, 0.01)],
    },
}

# OpenAI-compatible hosts -> provider key
_HOSTS = {
    "api.openai.com": "openai",
    "api.anthropic.com": "anthropic",
    "api.groq.com": "groq",
    "generativelanguage.googleapis.com": "gemini",
    "aiplatform.googleapis.com": "gemini",
}
_LOCAL_HOSTS = ("localhost", "127.0.0.1", "0.0.0.0", "::1", "host.docker.internal")
_LOCAL_PREFIXES = ("ollama/", "ollama_chat/", "lm_studio/", "hosted_vllm/", "llamafile/")
# LiteLLM model prefixes -> provider key
_LITELLM_PREFIX = {"groq": "groq", "gemini": "gemini", "anthropic": "anthropic", "openai": "openai"}

_custom: dict[tuple[str | None, str], Price] = {}
_lock = threading.Lock()

# Prices from the JSON file named by $CRASHLAB_PRICES (see ``_env_prices``).
_env_cache: tuple[str, float, dict[tuple[str | None, str], Price]] | None = None


def _price_from_spec(spec: Any, source: str) -> Price | None:
    """``{"input": 1, "output": 2, "cached_input": .., "cache_write": ..}`` or
    ``[input, output]`` / ``[input, output, cached_input]`` (USD per 1M tokens)."""
    try:
        if isinstance(spec, (list, tuple)):
            if len(spec) < 2:
                return None
            spec = dict(zip(("input", "output", "cached_input"), spec, strict=False))
        if not isinstance(spec, dict) or "input" not in spec or "output" not in spec:
            return None

        def opt(v: Any) -> float | None:
            return None if v is None else float(v)

        return Price(
            float(spec["input"]),
            float(spec["output"]),
            opt(spec.get("cached_input", spec.get("cached"))),
            opt(spec.get("cache_write")),
            source=source,
        )
    except (TypeError, ValueError):
        return None


def _parse_prices(data: Any, source: str) -> dict[tuple[str | None, str], Price]:
    out: dict[tuple[str | None, str], Price] = {}
    if not isinstance(data, dict):
        return out
    for model, spec in data.items():
        provider = None
        if isinstance(spec, dict) and isinstance(spec.get("provider"), str):
            provider = spec["provider"]
        price = _price_from_spec(spec, source)
        if price is not None:
            out[(provider, str(model))] = price
    return out


def set_prices(prices: dict[str, Any]) -> None:
    """Set (or override) prices for several models at once, USD per 1M tokens::

        crashlab.set_prices({
            "gpt-4o-mini": {"input": 0.15, "output": 0.60, "cached_input": 0.075},
            "my-model": [1.0, 3.0],
        })

    A value may also carry `"provider"` to apply only when that provider served the
    call. These prices win over ``$CRASHLAB_PRICES``, ``pyproject.toml`` and the built-in
    table."""
    parsed = _parse_prices(prices, "custom")
    with _lock:
        _custom.update(parsed)


def _env_prices() -> dict[tuple[str | None, str], Price]:
    """Prices from the JSON file named by ``$CRASHLAB_PRICES`` (re-read when it changes)."""
    global _env_cache
    path = os.environ.get("CRASHLAB_PRICES")
    if not path:
        return {}
    try:
        mtime = os.path.getmtime(path)
    except OSError:
        mtime = -1.0
    if _env_cache is not None and _env_cache[0] == path and _env_cache[1] == mtime:
        return _env_cache[2]
    import json
    import warnings

    prices: dict[tuple[str | None, str], Price] = {}
    try:
        with open(path, encoding="utf-8") as fh:
            prices = _parse_prices(json.load(fh), "env")
    except (OSError, ValueError) as err:
        warnings.warn(
            f"crashlab: cannot read CRASHLAB_PRICES={path!r}: {type(err).__name__}: {err}",
            RuntimeWarning,
            stacklevel=3,
        )
    _env_cache = (path, mtime, prices)
    return prices


def set_price(
    model: str,
    *,
    input: float,
    output: float,
    cached_input: float | None = None,
    cache_write: float | None = None,
    provider: str | None = None,
) -> None:
    """Set (or override) the USD-per-1M-token price of ``model`` (optionally only when
    served by ``provider``: openai, anthropic, groq, gemini, or a host name)."""
    with _lock:
        _custom[(provider, model)] = Price(input, output, cached_input, cache_write,
                                           source="custom")  # fmt: skip


def clear_prices() -> None:
    with _lock:
        _custom.clear()


def provider_of(attributes: dict[str, Any], model: str) -> str | None:
    """Best guess of who served (and bills) the call: a provider key, "local", or the
    server host when it is not one we know."""
    host = str(attributes.get("server.address") or "").lower()
    if host:
        if host in _HOSTS:
            return _HOSTS[host]
        if host.split(":")[0] in _LOCAL_HOSTS or host.endswith(".local"):
            return "local"
        return host
    if model.startswith(_LOCAL_PREFIXES):
        return "local"
    name = str(attributes.get("gen_ai.provider.name") or "")
    if name == "litellm":
        head = model.split("/", 1)[0]
        return _LITELLM_PREFIX.get(head, head if "/" in model else "openai")
    if name in ("openai", "anthropic"):
        return name  # SDK default endpoint
    if name in ("google_genai", "google", "genai"):
        return "gemini"
    return name or None


def _strip_prefix(model: str, provider: str | None) -> str:
    if provider and model.startswith(provider + "/"):
        return model[len(provider) + 1 :]
    return model


def _pick(prices: list[Price], when: date | None) -> Price:
    for p in prices:
        if p.until is None or when is None or when <= p.until:
            return p
    return prices[-1]


def _builtin(provider: str | None, model: str, when: date | None) -> Price | None:
    table = BUILTIN.get(provider or "", {})
    names = [model, _strip_prefix(model, provider)]
    if "/" in model:  # a LiteLLM route prefix: openai/openai/gpt-oss-20b served by Groq
        names.append(model.split("/", 1)[1])
    for name in names:
        if name in table:
            return _pick(table[name], when)
        # dated snapshots: gpt-4o-mini-2024-07-18, claude-haiku-4-5-20251001
        for base in sorted(table, key=len, reverse=True):
            rest = name[len(base) :]
            if name.startswith(base + "-") and rest[1:].replace("-", "").isdigit():
                return _pick(table[base], when)
    return None


_litellm_map: dict[str, Any] | None = None


def _litellm_cost_map() -> dict[str, Any]:
    """LiteLLM's bundled cost map, if LiteLLM is installed (never fetched from the
    network by crashlab)."""
    global _litellm_map
    if _litellm_map is not None:
        return _litellm_map
    cost_map: dict[str, Any] = {}
    mod = sys.modules.get("litellm")
    if mod is None and importlib.util.find_spec("litellm") is not None:
        old = os.environ.get("LITELLM_LOCAL_MODEL_COST_MAP")
        os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"  # use the bundled copy
        try:
            import litellm as mod  # type: ignore[no-redef]
        except Exception:  # pragma: no cover - broken install
            mod = None
        finally:
            if old is None:
                os.environ.pop("LITELLM_LOCAL_MODEL_COST_MAP", None)
            else:
                os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = old
    if mod is not None:
        cost_map = dict(getattr(mod, "model_cost", None) or {})
    _litellm_map = cost_map
    return cost_map


def _from_litellm(provider: str | None, model: str) -> Price | None:
    cmap = _litellm_cost_map()
    if not cmap:
        return None
    bare = _strip_prefix(model, provider)
    keys = [model] + ([f"{provider}/{bare}", bare] if provider else [])
    for key in keys:
        info = cmap.get(key)
        if not isinstance(info, dict):
            continue
        pin, pout = info.get("input_cost_per_token"), info.get("output_cost_per_token")
        if pin is None or pout is None:
            continue
        lp = info.get("litellm_provider")
        if provider and lp and key == bare and _LITELLM_PREFIX.get(lp, lp) != provider:
            continue  # the same model name from a different provider: not our price
        cache = info.get("cache_read_input_token_cost")
        write = info.get("cache_creation_input_token_cost")
        return Price(
            pin * 1e6,
            pout * 1e6,
            cache * 1e6 if cache is not None else None,
            write * 1e6 if write is not None else None,
            source="litellm",
        )
    return None


def price_for(
    model: str, provider: str | None = None, when: date | datetime | None = None
) -> Price | None:
    """The price that applies to ``model`` served by ``provider`` on ``when``; None if
    unknown. Local servers are free."""
    if isinstance(when, datetime):
        when = when.date()
    if provider == "local":
        return Price(0.0, 0.0, source="local")
    with _lock:
        custom = _custom.get((provider, model)) or _custom.get((None, model))
    if custom is None:
        env = _env_prices()
        custom = env.get((provider, model)) or env.get((None, model))
    if custom is None:
        custom = _pyproject_prices().get((provider, model)) or _pyproject_prices().get(
            (None, model)
        )
    if custom is not None:
        return custom
    return _builtin(provider, model, when) or _from_litellm(provider, model)


def _pyproject_prices() -> dict[tuple[str | None, str], Price]:
    from .checks.config import pyproject_section

    out: dict[tuple[str | None, str], Price] = {}
    for model, spec in (pyproject_section("prices") or {}).items():
        if not isinstance(spec, dict) or "input" not in spec or "output" not in spec:
            continue
        out[(spec.get("provider"), model)] = Price(
            float(spec["input"]),
            float(spec["output"]),
            spec.get("cached_input"),
            spec.get("cache_write"),
            source="pyproject",
        )
    return out


def _int(value: Any) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def step_cost(step: Any) -> float | None:
    """Estimated USD cost of one chat step; None when the price (or usage) is unknown,
    0.0 for calls that reported no tokens (e.g. a failed request)."""
    if getattr(step, "operation", None) != "chat":
        return None
    attrs = step.attributes or {}
    inp = _int(attrs.get("gen_ai.usage.input_tokens"))
    out = _int(attrs.get("gen_ai.usage.output_tokens"))
    total = _int(attrs.get("crashlab.usage.total_tokens"))
    if not (inp or out or total):
        return 0.0 if step.error is not None else None
    model = str(attrs.get("gen_ai.response.model") or attrs.get("gen_ai.request.model")
                or step.name or "")  # fmt: skip
    provider = provider_of(attrs, model)
    price = price_for(model, provider, step.started_at)
    if price is None and attrs.get("gen_ai.request.model") not in (None, model):
        req_model = str(attrs["gen_ai.request.model"])
        price = price_for(req_model, provider_of(attrs, req_model), step.started_at)
    if price is None:
        return None
    cached = _int(attrs.get("gen_ai.usage.cache_read.input_tokens"))
    written = _int(attrs.get("gen_ai.usage.cache_creation.input_tokens"))
    if provider == "anthropic" or str(attrs.get("crashlab.api", "")).startswith("anthropic"):
        fresh = inp  # Anthropic reports cache reads / writes separately from input_tokens
    else:
        fresh = max(inp - cached, 0)  # OpenAI-style input_tokens include cached tokens
        written = 0
    # thinking tokens some providers leave out of output_tokens (Gemini) but bill
    out = max(out, total - inp - cached - written if provider == "anthropic" else total - inp)
    usd = (
        fresh * price.input
        + cached * (price.cached_input if price.cached_input is not None else price.input)
        + written * (price.cache_write if price.cache_write is not None else price.input)
        + out * price.output
    ) / 1e6
    return round(usd, 8)


__all__ = [
    "BUILTIN",
    "PRICES_AS_OF",
    "Price",
    "clear_prices",
    "price_for",
    "run_cost",
    "provider_of",
    "set_price",
    "set_prices",
    "step_cost",
]


def run_cost(run: Any) -> float | None:
    """A run's estimated cost: the stored total, or (older runs) the sum of its chat
    steps' costs; None if any priced call is unknown."""
    if run.usage.cost_usd is not None:
        return run.usage.cost_usd
    total, any_chat = 0.0, False
    for step in run.steps:
        if step.operation != "chat":
            continue
        any_chat = True
        cost = step.attributes.get("crashlab.usage.cost_usd")
        cost = step_cost(step) if cost is None else cost
        if cost is None:
            return None
        total += cost
    return round(total, 8) if any_chat else None
