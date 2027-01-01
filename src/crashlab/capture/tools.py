"""``@crashlab.tool`` records each tool execution as an ``execute_tool`` step."""

from __future__ import annotations

import asyncio
import dataclasses
import functools
import inspect
import time
import weakref
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypeVar, overload

from ..context import _PENDING_AGENT, AGENT_ATTR, GUARD_STACK
from ..faults import FAULT_ATTR, take_tool_fault
from ..guard import after_tool, before_tool
from ..mocking import MOCK_ATTR, mock_covers, mocks_active, plan_mock
from ..replay.divergence import PatchedToolError, SideEffectBlockedError
from ..replay.rebuild import rebuild_exception, recancel
from ._steps import begin_step
from ._util import bind_arguments, first_doc_line
from .normalize import to_jsonable

if TYPE_CHECKING:
    from ..models import Step

F = TypeVar("F", bound=Callable[..., Any])


@dataclass(frozen=True)
class ToolSpec:
    name: str
    side_effects: bool
    description: str | None
    fake: Callable[..., Any] | None = None
    ignore_args: tuple[str, ...] = ()


# Framework objects passed to tools that describe the run, not the call: PydanticAI's
# ``ctx: RunContext[Deps]`` (deps, usage, the whole conversation). Not recorded: they are
# not tool input, hold unserializable state, and would make replay hashes run-specific.
_FRAMEWORK_CONTEXT_TYPES = {("pydantic_ai", "RunContext")}


def is_framework_context(value: Any) -> bool:
    """True for a framework context object a tool receives (not recorded as an arg)."""
    cls = type(value)
    root = (getattr(cls, "__module__", "") or "").split(".", 1)[0]
    return (root, cls.__name__) in _FRAMEWORK_CONTEXT_TYPES


# tool name -> fake implementation, see :func:`fake_tool`
_FAKES: dict[str, Callable[..., Any]] = {}


def fake_tool(name: str, fn: Callable[..., Any] | None = None) -> Any:
    """Register a fake for the ``side_effects=True`` tool ``name``: forks (``fork``,
    ``verify``, ``fix --verify``) call it instead of blocking when the agent makes a
    side-effect call the recording never made, so those trials are graded without touching
    the real world. Same signature as the tool; record mode always runs the real tool.

    ``crashlab.fake_tool("place_order", fake_order)`` or as a decorator
    ``@crashlab.fake_tool("place_order")``. :func:`clear_fakes` removes them."""
    if fn is not None:
        _FAKES[name] = fn
        return fn

    def register(f: Callable[..., Any]) -> Callable[..., Any]:
        _FAKES[name] = f
        return f

    return register


def clear_fakes() -> None:
    """Remove every fake registered with :func:`fake_tool`."""
    _FAKES.clear()


def _fake_for(spec: ToolSpec) -> Callable[..., Any] | None:
    return spec.fake or _FAKES.get(spec.name)


def _begin(spec: ToolSpec, fn: Callable[..., Any], args: tuple, kwargs: dict):
    call_args = bind_arguments(fn, args, kwargs, spec.ignore_args, is_framework_context)
    attrs: dict[str, Any] = {
        "gen_ai.tool.name": spec.name,
        "gen_ai.tool.type": "function",
        "crashlab.tool.side_effects": spec.side_effects,
    }
    if spec.description:
        attrs["gen_ai.tool.description"] = spec.description
    pending = begin_step(
        "execute_tool",
        spec.name,
        {"args": call_args},
        attributes=attrs,
        hash_input={"tool": spec.name, "args": call_args},
    )
    if pending is not None:
        call = pending.ctx.claim_tool_call(spec.name, call_args)
        if call is not None:
            if call.get("id"):
                pending.attributes["gen_ai.tool.call.id"] = call["id"]
            # the agent whose chat step requested this call, unless a scope names one
            if call.get(_PENDING_AGENT) and AGENT_ATTR not in pending.attributes:
                pending.attributes[AGENT_ATTR] = call[_PENDING_AGENT]
    return pending


def _serve_replay(
    pending: Any, spec: ToolSpec, fn: Callable[..., Any]
) -> tuple[bool, Any, Callable[..., Any] | None]:
    """Outside record mode: ``(True, value, None)`` when the call is served without running
    the tool, ``(False, None, impl)`` when ``impl`` should run: the tool itself, or its
    fake (:func:`fake_tool`) for a side-effect call that would otherwise be blocked; raises
    the served exception.

    Strict replay serves every call from the cassette. A fork past its fork step serves a
    ``ToolResultPatch``, an identical recorded call, or runs the tool live; tools with
    ``side_effects=True`` are never run live there (``SideEffectBlockedError``) unless
    the fork allows it, or run their registered fake.
    """
    rp = pending.ctx.replayer
    if rp is None:
        if spec.side_effects and pending.ctx.mode != "record":
            fake = _fake_for(spec)
            if fake is not None:
                return False, None, fake
            _block(pending, f"tool {spec.name!r} has side effects and is never run live "
                            f"during {pending.ctx.mode}")  # fmt: skip
        return False, None, fn
    kind, payload = rp.tool_decision(pending, spec.side_effects)
    if kind == "cassette":
        src = payload
        # steps recorded inside this tool (a sub-agent, an LLM call ...) are not re-made
        skipped = rp.served_from_cassette(src) if pending.idx == src.idx else []
        if skipped:
            pending.attributes["crashlab.replay.skipped_steps"] = skipped
        pending.finish_from(src)
        if skipped:
            pending.ctx.skip_idx(src.idx, skipped)
            _copy_served_steps(pending, rp, src, skipped)
        kind = src.attributes.get(RESULT_TYPE)
        if kind in (GEN_TYPE, AGEN_TYPE):
            items = _restore_numbers((src.response or {}).get("result") or [],
                                     src.attributes.get(RESULT_NUMBERS))  # fmt: skip
            error = rebuild_exception(src.error) if src.error is not None else None
            make = _replay_agen if kind == AGEN_TYPE else _replay_gen
            return True, make(list(items), error), None
        if src.error is not None:
            raise rebuild_exception(src.error)
        return True, _revive((src.response or {}).get("result"), src, fn), None
    if kind == "patched":
        attrs = {"crashlab.fork.patches": [payload.describe()]}
        if payload.error is not None:
            err = PatchedToolError(payload.error)
            pending.fail(err, is_tool_error=True, attributes=attrs, source="patched")
            raise err
        pending.finish({"result": to_jsonable(payload.result)}, attributes=attrs,
                       source="patched")  # fmt: skip
        return True, payload.result, None
    if kind == "blocked":
        fake = _fake_for(spec)
        if fake is not None:
            return False, None, fake
        if mocks_active() and mock_covers(spec.name):
            return False, None, fn  # crashlab.mock_tools answers it: the tool never runs
        _block(pending, payload)
    return False, None, fn


def _copy_served_steps(pending: Any, rp: Any, src: Step, idxs: list[int]) -> None:
    """The steps recorded inside a tool served whole (a sub-agent used as a tool) are
    copied into the replay as served from the cassette, so the replayed run has the same
    steps as the recording: @crashlab.check oracles, runtime checks, usage and exported
    tests judge the same run, not one missing the sub-agent's calls."""
    from .._ids import new_span_id

    spans = {src.span_id: pending.span_id}
    for i in idxs:
        s = rp.steps.get(i)
        if s is None:  # a replay of a 0.0.3 replay: the skipped steps were never stored
            continue
        span = new_span_id()
        spans[s.span_id] = span
        attrs = {**s.attributes, "crashlab.replay.source_step": s.idx,
                 "crashlab.replay.served_inside": pending.idx}  # fmt: skip
        copy = s.model_copy(
            deep=True,
            update={
                "run_id": pending.ctx.run.run_id,
                "span_id": span,
                "parent_span_id": spans.get(s.parent_span_id or "", pending.span_id),
                "attributes": attrs,
                "source": "cassette",
            },
        )
        pending.ctx.add_step(copy, link_tool_calls=False)


# --- typed results ------------------------------------------------------------------
# Results are stored as JSON. A tool that returns a pydantic model or a dataclass (or a
# list of them) gets the same type back on replay, so ``order.total`` still works; so do
# tuples, sets, datetimes, Decimals, UUIDs, paths and enums (by the returned value's type,
# or nested ones by the return annotation, ``-> dict[str, date]``).

RESULT_TYPE = "crashlab.result.type"


def _is_rich(obj: Any) -> bool:
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return True
    try:
        from pydantic import BaseModel
    except ImportError:  # pragma: no cover - pydantic is a dependency
        return False
    return isinstance(obj, BaseModel)


def _is_typed_scalar(obj: Any) -> bool:
    """Values stored as JSON that come back as another type unless their type is kept:
    tuples and sets become lists, datetimes / Decimals / UUIDs / paths become strings,
    enums their value."""
    import datetime
    import decimal
    import enum
    import pathlib
    import uuid

    kinds = (tuple, set, frozenset, datetime.date, datetime.time, datetime.timedelta,
             decimal.Decimal, uuid.UUID, pathlib.PurePath, enum.Enum)  # fmt: skip
    return isinstance(obj, kinds) and not hasattr(obj, "_fields")  # not namedtuples


def _result_type(result: Any) -> dict[str, Any] | None:
    attrs: dict[str, Any] = {}
    special = _special_numbers(result)
    if special:
        attrs[RESULT_NUMBERS] = special
    if _is_rich(result) or _is_typed_scalar(result):
        cls = type(result)
        attrs[RESULT_TYPE] = f"{cls.__module__}:{cls.__qualname__}"
    if not _is_rich(result):
        nested = _nested_types(result)
        if nested:
            attrs[RESULT_TYPES] = nested
    return attrs or None


# Models / dataclasses inside a plain dict / list / tuple result (``{"messages":
# [ChatMessage, ...]}`` from an agent used as a tool): their paths and types, so replay
# validates each back into its type. Not descended into: pydantic rebuilds their insides.
RESULT_TYPES = "crashlab.result.types"
_MAX_TYPED = 1000


def _nested_types(obj: Any) -> list[list[Any]]:
    out: list[list[Any]] = []
    path: list[Any] = []

    def walk(o: Any) -> None:
        if len(out) >= _MAX_TYPED or len(path) > 50:
            return
        if isinstance(o, dict):
            items: Any = ((str(k), v) for k, v in o.items())
        elif isinstance(o, (list, tuple)) and not hasattr(o, "_fields"):
            items = enumerate(o)
        else:
            return
        for key, v in items:
            path.append(key)
            if _is_rich(v):
                cls = type(v)
                if "<locals>" not in cls.__qualname__:
                    out.append([list(path), f"{cls.__module__}:{cls.__qualname__}"])
            elif isinstance(v, (dict, list, tuple)):
                walk(v)
            path.pop()

    walk(obj)
    return out


def _restore_types(value: Any, typed: Any) -> Any:
    """Validate the recorded JSON at each path of ``typed`` back into its type; a path or
    type that no longer fits is left as the recorded JSON."""
    if not isinstance(typed, list) or not typed:
        return value
    import copy

    from pydantic import TypeAdapter

    value = copy.deepcopy(value)  # never change the source run's recorded step
    adapters: dict[str, Any] = {}
    for entry in typed:
        try:
            path, ref = entry
            if not path or not isinstance(ref, str) or ":" not in ref:
                continue
            if ref not in adapters:
                adapters[ref] = TypeAdapter(_import_type(ref))
            parent = value
            for key in path[:-1]:
                parent = parent[key]
            parent[path[-1]] = adapters[ref].validate_python(parent[path[-1]])
        except Exception:
            continue
    return value


# Numbers strict JSON cannot hold: NaN / inf are stored as "nan" / "inf" strings and
# ints too long for str() as hex. Their places in the result are kept, so replay gives
# the numbers back (``mean([])`` -> nan, then ``math.isnan(x)`` still works).
RESULT_NUMBERS = "crashlab.result.numbers"
_MAX_SPECIAL = 1000


def _special_numbers(obj: Any) -> list[list[Any]]:
    import math

    from .normalize import huge_int

    out: list[list[Any]] = []
    path: list[Any] = []  # shared; copied only for a hit
    isfinite = math.isfinite

    def walk(o: Any) -> None:
        if len(out) >= _MAX_SPECIAL or len(path) > 50:  # to_jsonable stops at depth 50 too
            return
        cls = type(o)
        if cls is float or (cls is not bool and isinstance(o, float)):
            if not isfinite(o):
                out.append([list(path), "float"])
        elif cls is str or cls is bool or o is None:
            return
        elif isinstance(o, int):
            if not isinstance(o, bool) and huge_int(o):
                out.append([list(path), "int"])
        elif isinstance(o, dict):
            for k, v in o.items():
                path.append(str(k))
                walk(v)
                path.pop()
        elif isinstance(o, (list, tuple)):
            for i, v in enumerate(o):
                path.append(i)
                walk(v)
                path.pop()

    walk(obj)
    return out


def _restore_numbers(value: Any, special: Any) -> Any:
    if not isinstance(special, list) or not special:
        return value
    import copy

    value = copy.deepcopy(value)  # never change the source run's recorded step

    def convert(s: Any, kind: Any) -> Any:
        if not isinstance(s, str):
            return s
        try:
            return float(s) if kind == "float" else int(s, 16)
        except ValueError:
            return s

    for entry in special:
        try:
            path, kind = entry
            if not path:
                value = convert(value, kind)
                continue
            parent = value
            for key in path[:-1]:
                parent = parent[key]
            parent[path[-1]] = convert(parent[path[-1]], kind)
        except (KeyError, IndexError, TypeError, ValueError):
            continue  # a result shape this does not match: leave it as recorded
    return value


def _import_type(ref: str) -> Any:
    import importlib

    module, _, qualname = ref.partition(":")
    obj: Any = importlib.import_module(module)
    for part in qualname.split("."):
        obj = getattr(obj, part)
    return obj


def _mentions_rich_type(ann: Any) -> bool:
    """Whether a return annotation names a type JSON does not round-trip (a model, a
    dataclass, a tuple / set, a datetime ...), so the recorded JSON is validated into it."""
    import typing

    origin = typing.get_origin(ann)
    if origin is not None:  # list[Model], dict[str, date], Model | None ...
        if origin in (tuple, set, frozenset):
            return True
        return any(_mentions_rich_type(a) for a in typing.get_args(ann))
    if isinstance(ann, type):
        try:
            from pydantic import BaseModel
        except ImportError:  # pragma: no cover
            return False
        if ann in (tuple, set, frozenset) or (
            issubclass(ann, tuple) and not hasattr(ann, "_fields")
        ):
            return True
        return (dataclasses.is_dataclass(ann) or issubclass(ann, BaseModel)
                or _is_typed_type(ann))  # fmt: skip
    return any(_mentions_rich_type(a) for a in typing.get_args(ann))


def _is_typed_type(ann: type) -> bool:
    import datetime
    import decimal
    import enum
    import pathlib
    import uuid

    return issubclass(ann, (datetime.date, datetime.time, datetime.timedelta, decimal.Decimal,
                            uuid.UUID, pathlib.PurePath, enum.Enum))  # fmt: skip


def _revive(value: Any, src: Any, fn: Callable[..., Any]) -> Any:
    """The recorded JSON result as the type the tool returned, when that is knowable."""
    if value is None:
        return value
    value = _restore_numbers(value, src.attributes.get(RESULT_NUMBERS))
    value = _restore_types(value, src.attributes.get(RESULT_TYPES))
    target: Any = None
    ref = src.attributes.get(RESULT_TYPE)
    if isinstance(ref, str) and ":" in ref and "<locals>" not in ref:
        try:
            target = _import_type(ref)
        except Exception:
            target = None
    if target is None or target in (tuple, set, frozenset):  # -> tuple[Order, ...] is finer
        try:
            import typing

            ann = typing.get_type_hints(fn).get("return")
        except Exception:
            ann = None
        if ann is not None and _mentions_rich_type(ann):
            target = ann
    if target is None:
        return value
    import datetime

    if target in (datetime.datetime, datetime.date, datetime.time) and isinstance(value, str):
        try:  # exact inverse of isoformat() (pydantic would swap timezone.utc for its TzInfo)
            return target.fromisoformat(value)
        except ValueError:
            return value
    try:
        from pydantic import TypeAdapter

        return TypeAdapter(target).validate_python(value)
    except Exception:  # not rebuildable: serve the recorded JSON as before
        return value


def _block(pending: Any, message: str) -> None:
    blocked = getattr(pending.ctx.replayer, "blocked_calls", None)
    if isinstance(blocked, list):
        blocked.append((pending.idx, pending.name))
    err = SideEffectBlockedError(message)
    pending.fail(err, is_tool_error=True, source="blocked")
    raise err


FAKE_ATTR = {"crashlab.tool.fake": True}


def _done(pending: Any, result: Any, faked: bool) -> None:
    attrs = _result_type(result)
    if faked:
        attrs = {**(attrs or {}), **FAKE_ATTR}
    pending.finish(
        {"result": to_jsonable(result)}, attributes=attrs, source="fake" if faked else None
    )


# A tool that yields is recorded as the items its caller took, when the generator ends
# (exhausted, closed early, or raising); replay hands back a generator of those items.
GEN_TYPE = "crashlab:generator"
AGEN_TYPE = "crashlab:async_generator"


def _gen_done(pending: Any, items: list[Any], kind: str, faked: bool, exc: Any = None) -> None:
    if pending.done:
        return
    attrs = {RESULT_TYPE: kind, **(FAKE_ATTR if faked else {})}
    special = _special_numbers(items)
    if special:
        attrs[RESULT_NUMBERS] = special
    if exc is None:
        pending.finish({"result": to_jsonable(items)}, attributes=attrs,
                       source="fake" if faked else None)  # fmt: skip
    else:
        pending.fail(exc, is_tool_error=True, response={"result": to_jsonable(items)},
                     attributes=attrs, source="fake" if faked else None)  # fmt: skip


class _OpenGen:
    """A recording generator still open at run end (kept, never exhausted) is stored
    with the items taken so far (``RunContext.finish_open_streams``)."""

    def __init__(self, pending: Any, kind: str, faked: bool) -> None:
        self.pending, self.kind, self.faked = pending, kind, faked
        self.items: list[Any] = []
        pending.ctx.open_streams.append(weakref.ref(self))

    def _finish(self, complete: bool = False) -> None:
        _gen_done(self.pending, self.items, self.kind, self.faked)


def _record_gen(pending: Any, gen: Any, faked: bool) -> Any:
    # the generator's frame holds the _OpenGen, so its weakref lives as long as it does
    return _gen_body(pending, gen, faked, _OpenGen(pending, GEN_TYPE, faked))


def _gen_body(pending: Any, gen: Any, faked: bool, holder: _OpenGen) -> Any:
    items = holder.items
    try:
        for item in gen:
            items.append(item)
            yield item
    except GeneratorExit:
        gen.close()
        _gen_done(pending, items, GEN_TYPE, faked)
        raise
    except BaseException as exc:
        _gen_done(pending, items, GEN_TYPE, faked, exc)
        raise
    _gen_done(pending, items, GEN_TYPE, faked)


def _record_agen(pending: Any, agen: Any, faked: bool) -> Any:
    return _agen_body(pending, agen, faked, _OpenGen(pending, AGEN_TYPE, faked))


async def _agen_body(pending: Any, agen: Any, faked: bool, holder: _OpenGen) -> Any:
    items = holder.items
    try:
        async for item in agen:
            items.append(item)
            yield item
    except GeneratorExit:
        await agen.aclose()
        _gen_done(pending, items, AGEN_TYPE, faked)
        raise
    except BaseException as exc:
        _gen_done(pending, items, AGEN_TYPE, faked, exc)
        raise
    _gen_done(pending, items, AGEN_TYPE, faked)


def _replay_gen(items: list[Any], error: BaseException | None) -> Any:
    yield from items
    if error is not None:
        raise error


async def _replay_agen(items: list[Any], error: BaseException | None) -> Any:
    for item in items:
        yield item
    if error is not None:
        raise error


def _pre_live_fault(pending: Any, tool_name: str) -> Any:
    """Apply a pre-call tool fault. Raises, or returns the rule (maybe None)."""
    fault = take_tool_fault(pending, tool_name)
    if fault is None:
        return None
    if pending is not None:
        pending.attributes[FAULT_ATTR] = fault.as_dict()
    if fault.kind == "tool_error":
        exc = fault.exception()
        if pending is not None:
            pending.fail(exc, is_tool_error=True)
        raise exc
    if fault.kind == "tool_delay" and fault.seconds:
        time.sleep(fault.seconds)
    return fault


def _maybe_corrupt(result: Any, fault: Any) -> Any:
    if fault is not None and fault.kind == "tool_result":
        return fault.materialize(result)
    return result


def _mock_plan(
    pending: Any, fn: Callable[..., Any], spec: ToolSpec, args: tuple, kwargs: dict, *, early: bool
) -> Any:
    """The ``crashlab.mock_tools`` plan for this call, or None to run the tool.

    Asked twice per call: ``early`` (before replay serving) answers outside replays and
    forks; after serving, only a fork's live-path call asks again. A strict replay serves
    the cassette and never mocks."""
    if not mocks_active():
        return None
    has_replayer = pending is not None and pending.ctx.replayer is not None
    if early == has_replayer:
        return None
    call_args = bind_arguments(fn, args, kwargs, spec.ignore_args, is_framework_context)
    try:
        if GUARD_STACK.get() and mock_covers(spec.name):
            # the mock answers instead of the tool, but the call still has to pass the
            # guard (allowlist / denylist, args validation, limits, loop breaker) and
            # must not reach the mock (or be recorded as one of its calls) when it fails
            handled, value = before_tool(pending, spec.name, fn)
            if handled:
                return _GuardAnswer(value)
        return plan_mock(spec.name, call_args)
    except BaseException as exc:
        if pending is not None and not pending.done:
            pending.fail(exc, is_tool_error=True)
        raise


class _GuardAnswer:
    """``repair_tool_args`` answered a mocked call with an argument error for the model."""

    def __init__(self, value: Any) -> None:
        self.value = value


def _finish_mock(pending: Any, plan: Any) -> Any:
    """Record the mocked call (when a run is recorded) and return / raise its outcome."""
    if pending is not None:
        pending.attributes[MOCK_ATTR] = True
        if plan.fault is not None:
            pending.attributes[FAULT_ATTR] = plan.fault.as_dict()
    if plan.error is not None:
        if pending is not None and not pending.done:
            pending.fail(plan.error, is_tool_error=True)
        raise plan.error
    result = after_tool(pending, plan.result) if GUARD_STACK.get() else plan.result
    if pending is not None:
        _done(pending, result, False)
    return result


def _wrap(fn: Callable[..., Any], spec: ToolSpec) -> Callable[..., Any]:
    if inspect.iscoroutinefunction(fn):

        @functools.wraps(fn)
        async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
            pending = _begin(spec, fn, args, kwargs)
            plan = _mock_plan(pending, fn, spec, args, kwargs, early=True)
            if pending is None and plan is None:
                return await fn(*args, **kwargs)
            if plan is None:
                try:
                    served, value, impl = _serve_replay(pending, spec, fn)
                except BaseException as exc:
                    await recancel(exc)
                    raise
                if served:
                    return value
                plan = _mock_plan(pending, fn, spec, args, kwargs, early=False)
            if plan is not None:
                if isinstance(plan, _GuardAnswer):
                    return plan.value
                if plan.delay:
                    await asyncio.sleep(plan.delay)
                result = _finish_mock(pending, plan)
                return await result if inspect.isawaitable(result) else result
            faked = impl is not fn
            if GUARD_STACK.get():
                handled, value = before_tool(pending, spec.name, fn)
                if handled:
                    return value
            fault = _pre_live_fault(pending, spec.name)
            if fault is not None and fault.replaces_call():
                result = fault.materialize(None)
                _done(pending, result, faked)
                return result
            try:
                with pending.activate():
                    result = impl(*args, **kwargs)  # type: ignore[misc]
                    if inspect.isawaitable(result):
                        result = await result
            except BaseException as exc:
                pending.fail(exc, is_tool_error=True, attributes=FAKE_ATTR if faked else None,
                             source="fake" if faked else None)  # fmt: skip
                raise
            result = _maybe_corrupt(result, fault)
            if GUARD_STACK.get():
                result = after_tool(pending, result)
            _done(pending, result, faked)
            return result

        wrapper: Callable[..., Any] = async_wrapper
    else:

        @functools.wraps(fn)
        def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
            pending = _begin(spec, fn, args, kwargs)
            plan = _mock_plan(pending, fn, spec, args, kwargs, early=True)
            if pending is None and plan is None:
                return fn(*args, **kwargs)
            if plan is None:
                served, value, impl = _serve_replay(pending, spec, fn)
                if served:
                    return value
                plan = _mock_plan(pending, fn, spec, args, kwargs, early=False)
            if plan is not None:
                if isinstance(plan, _GuardAnswer):
                    return plan.value
                if plan.delay:
                    time.sleep(plan.delay)
                return _finish_mock(pending, plan)
            faked = impl is not fn
            if GUARD_STACK.get():
                handled, value = before_tool(pending, spec.name, fn)
                if handled:
                    return value
            fault = _pre_live_fault(pending, spec.name)
            if fault is not None and fault.replaces_call():
                result = fault.materialize(None)
                _done(pending, result, faked)
                return result
            try:
                with pending.activate():
                    result = impl(*args, **kwargs)  # type: ignore[misc]
            except BaseException as exc:
                pending.fail(exc, is_tool_error=True, attributes=FAKE_ATTR if faked else None,
                             source="fake" if faked else None)  # fmt: skip
                raise
            if inspect.isgenerator(result):
                return _record_gen(pending, result, faked)
            if inspect.isasyncgen(result):
                return _record_agen(pending, result, faked)
            result = _maybe_corrupt(result, fault)
            if GUARD_STACK.get():
                result = after_tool(pending, result)
            _done(pending, result, faked)
            return result

        wrapper = sync_wrapper
    wrapper.__crashlab_tool__ = spec  # type: ignore[attr-defined]
    return wrapper


@overload
def tool(fn: F, /) -> F: ...
@overload
def tool(
    *,
    name: str | None = None,
    side_effects: bool = False,
    side_effect: bool | None = None,
    description: str | None = None,
    fake: Callable[..., Any] | None = None,
    ignore_args: tuple[str, ...] | list[str] = (),
) -> Callable[[F], F]: ...


def tool(
    fn: Callable[..., Any] | None = None,
    /,
    *,
    name: str | None = None,
    side_effects: bool = False,
    side_effect: bool | None = None,
    description: str | None = None,
    fake: Callable[..., Any] | None = None,
    ignore_args: tuple[str, ...] | list[str] = (),
) -> Any:
    """Record a tool function's arguments, result and exceptions.

    Use ``side_effects=True`` (alias ``side_effect=True``) for tools that change the world
    (payments, emails, writes). Such tools never run live outside record mode. In a strict
    replay *no* tool runs: every result (or exception) is served from the cassette. In a
    fork, a side-effect tool gets the result of an identical recorded call or raises
    ``SideEffectBlockedError`` (unless the fork passes ``allow_live_side_effects=True``),
    or calls ``fake`` (same signature, e.g. returns a fake order id) when one is given here
    or registered with :func:`fake_tool`, so ``verify`` can grade those trials safely.

    ``ignore_args`` names parameters left out of the recorded arguments and the replay
    hash (a per-run context, a client, a request id). PydanticAI's ``RunContext`` is left
    out automatically.

    Works as ``@crashlab.tool`` or ``@crashlab.tool(...)`` on sync and async functions.
    """

    def decorate(f: Any) -> Any:
        if isinstance(f, classmethod):
            return classmethod(decorate(f.__func__))
        if isinstance(f, staticmethod):
            return staticmethod(decorate(f.__func__))
        spec = ToolSpec(
            name=name or f.__name__,
            side_effects=bool(side_effects or side_effect),
            description=description or first_doc_line(f),
            fake=fake,
            ignore_args=tuple(ignore_args),
        )
        return _wrap(f, spec)

    if fn is not None:
        return decorate(fn)
    return decorate
