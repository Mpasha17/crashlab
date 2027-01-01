from __future__ import annotations

import inspect
import os
import sys
from collections.abc import Callable
from typing import Any

from .normalize import to_jsonable


def _safe_jsonable(value: Any) -> Any:
    """``to_jsonable`` that never raises: recording an argument must not crash the call."""
    try:
        return to_jsonable(value)
    except Exception as exc:  # a hostile __dict__ / property, a broken model_dump ...
        return f"<unrecordable {type(value).__qualname__}: {type(exc).__name__}>"


def _is_bound_receiver(fn: Callable[..., Any], obj: Any) -> bool:
    """True when ``obj`` is the ``self``/``cls`` receiver of a method ``fn``.

    Handles methods whose first parameter is not literally named ``self``/``cls`` (e.g.
    ``def run(this, ...)`` or ``def run(*args, **kwargs)``) and wrappers where
    ``inspect.signature`` fails, without ever dropping a normal positional argument.
    """
    if obj is None or isinstance(obj, (str, bytes, int, float, bool, list, dict, tuple, set)):
        return False
    name = getattr(fn, "__name__", None)
    qualname = getattr(fn, "__qualname__", "") or ""
    if not name or "." not in qualname:
        return False
    owner = obj if isinstance(obj, type) else type(obj)
    try:
        attr = inspect.getattr_static(owner, name)
    except AttributeError:
        return False
    if isinstance(attr, classmethod):
        attr = attr.__func__
    if isinstance(attr, staticmethod):
        return False
    target = inspect.unwrap(fn)
    cur = attr
    seen: set[int] = set()
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if cur is fn or cur is target:
            return True
        cur = getattr(cur, "__wrapped__", None)
    return False


def bind_arguments(
    fn: Callable[..., Any],
    args: tuple,
    kwargs: dict,
    ignore: tuple[str, ...] = (),
    skip_value: Callable[[Any], bool] | None = None,
) -> dict[str, Any]:
    """Map a call's positional/keyword args to parameter names (JSON-able). Parameters
    named in ``ignore``, bound ``self``/``cls`` receivers, or values ``skip_value`` accepts,
    are left out."""
    try:
        sig = inspect.signature(fn)
        try:
            bound = sig.bind(*args, **kwargs)
        except TypeError:
            # a staticmethod or bound method whose __signature__ still lists `self`
            # (smolagents' @tool sets one on SimpleTool.forward): bind without it
            params = list(sig.parameters.values())
            if not params or params[0].name not in ("self", "cls"):
                raise
            sig = sig.replace(parameters=params[1:])
            bound = sig.bind(*args, **kwargs)
        bound.apply_defaults()
    except (TypeError, ValueError):
        pos = list(args)
        if pos and _is_bound_receiver(fn, pos[0]):
            pos = pos[1:]
        return {"args": _safe_jsonable(pos), "kwargs": _safe_jsonable(kwargs)}
    out: dict[str, Any] = {}
    first = True
    for name, value in bound.arguments.items():
        was_first = first
        first = False
        if name in ("self", "cls") or name in ignore:
            continue
        param = sig.parameters[name]
        if param.kind is inspect.Parameter.VAR_KEYWORD:
            out.update({k: _safe_jsonable(v) for k, v in value.items()
                        if k not in ignore and not (skip_value and skip_value(v))})  # fmt: skip
        elif param.kind is inspect.Parameter.VAR_POSITIONAL:
            items = list(value)
            if was_first and items and _is_bound_receiver(fn, items[0]):
                items = items[1:]
            out[name] = _safe_jsonable([v for v in items if not (skip_value and skip_value(v))])
        elif was_first and _is_bound_receiver(fn, value):
            continue
        elif not (skip_value and skip_value(value)):
            out[name] = _safe_jsonable(value)
    return out


REPLAY_MODULE_PREFIX = "crashlab_replay_"


def entrypoint_of(fn: Callable[..., Any]) -> str:
    """``module:qualname``; for scripts run as __main__ use the file path relative to cwd."""
    module = getattr(fn, "__module__", None) or "?"
    qualname = getattr(fn, "__qualname__", getattr(fn, "__name__", "?"))
    # a script (``__main__``) or a script file that replay imported by path
    # (``crashlab_replay_<stem>``, see ``resolve_entrypoint``): record the file path, so
    # a replay of a replay resolves too
    if module == "__main__" or module.startswith(REPLAY_MODULE_PREFIX):
        main_file = getattr(sys.modules.get(module), "__file__", None)
        if main_file:
            path = os.path.abspath(main_file)
            try:
                rel = os.path.relpath(path)
                path = rel if not rel.startswith("..") else path
            except ValueError:
                pass
            return f"{path}:{qualname}"
    return f"{module}:{qualname}"


def first_doc_line(fn: Callable[..., Any]) -> str | None:
    doc = inspect.getdoc(fn)
    if not doc:
        return None
    return doc.strip().splitlines()[0].strip() or None
