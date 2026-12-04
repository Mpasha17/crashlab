"""``crashlab.mock_tools``: run an agent against fake tools.

::

    with crashlab.mock_tools({"get_order": {"id": "A17", "total": 40}}) as mocks:
        run_agent("Refund order A17")          # get_order never runs for real
    assert mocks.calls_for("get_order")

A mock replaces the *call* of a ``@crashlab.tool`` function, so the agent code is unchanged.
Results come from, in this order: the ``mocks`` mapping (a canned value, a callable, a
:class:`Responses` sequence, or an exception to raise), ``from_run=`` (results recorded in
a run, matched by arguments), then ``contracts=`` (a value generated from the tool's result
schema). Tools none of these cover run for real, or raise :class:`UnmockedToolError` with
``strict=True``.

Faults reuse :mod:`crashlab.faults` (same rules, same trigger options): ``latency=`` sleeps,
``error=`` raises, ``malformed=`` corrupts the result (``truncated``, ``html_502``,
``empty`` or ``schema_drift``), ``faults=[crashlab.faults.tool_error(...)]`` adds any rule.
Mocked calls are recorded like real ones (when a run is being recorded) and marked
``crashlab.tool.mock``; strict replay still serves the cassette.
"""

from __future__ import annotations

import contextvars
import functools
import inspect
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from .context import current_agent
from .faults import FaultPolicy, FaultRule, tool_delay, tool_error, tool_result

MOCK_ATTR = "crashlab.tool.mock"
_MALFORMED = ("truncated", "html_502", "empty", "schema_drift")
_NO_MOCK = object()


class UnmockedToolError(RuntimeError):
    """A tool without a mock was called inside ``mock_tools(..., strict=True)``."""


class Responses:
    """Results served in order, one per call; the last one repeats::

    crashlab.mock_tools({"search": crashlab.mock_tools.Responses([], [{"id": 1}])})
    """

    def __init__(self, *items: Any) -> None:
        if not items:
            raise ValueError("Responses needs at least one result")
        self.items = items


@dataclass
class MockCall:
    """One intercepted tool call."""

    tool: str
    args: dict[str, Any]
    result: Any = None
    error: BaseException | None = None
    source: str = "mock"  # mock | run | contract
    delay: float = 0.0
    fault: str | None = None


@dataclass
class MockPlan:
    result: Any = None
    error: BaseException | None = None
    delay: float = 0.0
    fault: FaultRule | None = None


@dataclass
class _Raise:
    exc: BaseException


_stack: contextvars.ContextVar[tuple[mock_tools, ...]] = contextvars.ContextVar(
    "crashlab_mocks", default=()
)


def mocks_active() -> bool:
    return bool(_stack.get())


def plan_mock(name: str, args: dict[str, Any]) -> MockPlan | None:
    """The innermost active mock's plan for this tool call, or None to run the real tool."""
    for m in reversed(_stack.get()):
        plan = m._plan(name, args)
        if plan is not None:
            return plan
    return None


def mock_covers(name: str) -> bool:
    """True when an active mock answers calls of this tool (a strict mock answers all)."""
    return any(m._covers(name) for m in _stack.get())


def _canon(args: Any) -> str:
    from .checks.detectors import canonical

    return canonical(args)


def _fault_rules(
    latency: float | None, error: Any, error_rate: float, malformed: Any,
    malformed_rate: float, seed: int | None, extra: Any,
) -> tuple[FaultRule, ...]:  # fmt: skip
    rules: list[FaultRule] = []

    def prob(rate: float) -> float | None:
        if not 0 < rate <= 1:
            raise ValueError("error_rate / malformed_rate must be in (0, 1]")
        return None if rate >= 1 else rate

    if latency is not None:
        rules.append(tool_delay("*", float(latency)))
    if error not in (None, False):
        kw: dict[str, Any] = {}
        if isinstance(error, bool):
            pass  # True: a plain RuntimeError, like faults.tool_error()
        elif isinstance(error, int):
            kw["status"] = error
        elif isinstance(error, str):
            kw["message"] = error
        else:
            kw["exc"] = error
        rules.append(tool_error("*", probability=prob(error_rate), seed=seed, **kw))
    if malformed not in (None, False):
        mode = "truncated" if malformed is True else malformed
        if mode not in _MALFORMED:
            raise ValueError(f"malformed must be True or one of {', '.join(_MALFORMED)}")
        rules.append(tool_result("*", mode=mode, probability=prob(malformed_rate), seed=seed))
    if extra:
        items = [extra] if isinstance(extra, (FaultRule, FaultPolicy)) else list(extra)
        for it in items:
            rules.extend(it.rules if isinstance(it, FaultPolicy) else [it])
    return tuple(rules)


class mock_tools:
    """Context manager and decorator that answers tool calls without running the tools.

    ``mocks``      tool name (or ``"*"``) -> canned result | callable(**args) |
                   :class:`Responses` | exception to raise
    ``from_run``   a run (or run id) whose recorded tool results are served, matched by
                   arguments, then in order, then the last one
    ``contracts``  :class:`~crashlab.contracts.Contracts` (or a path): tools it covers get
                   a result generated from their result schema (``seed`` makes it stable)
    ``strict``     an uncovered tool raises :class:`UnmockedToolError` instead of running
    ``latency`` / ``error`` / ``malformed`` / ``faults``   see the module docs; they apply
                   to every mocked call (``error_rate`` / ``malformed_rate`` / ``seed``
                   make them probabilistic and repeatable)
    """

    def __init__(
        self,
        mocks: Mapping[str, Any] | None = None,
        *,
        from_run: Any = None,
        contracts: Any = None,
        strict: bool = False,
        seed: int | None = 0,
        latency: float | None = None,
        error: Any = None,
        error_rate: float = 1.0,
        malformed: Any = None,
        malformed_rate: float = 1.0,
        faults: Any = None,
    ) -> None:
        for k in mocks or {}:
            if not isinstance(k, str) or not k:
                raise ValueError("mock keys must be tool names")
        if latency is not None and (isinstance(latency, bool) or latency < 0):
            raise ValueError("latency must be a non-negative number of seconds")
        self.mocks: dict[str, Any] = dict(mocks or {})
        self.strict = strict
        self.seed = seed
        self.calls: list[MockCall] = []
        self._counts: dict[str, int] = {}
        self._rules = _fault_rules(latency, error, error_rate, malformed, malformed_rate,
                                   seed, faults)  # fmt: skip
        self._recorded: dict[str, list[Any]] = {}
        self._used: dict[str, set[int]] = {}
        if from_run is not None:
            self._load_run(from_run)
        self._contracts = None
        if contracts is not None:
            from .contracts import load_contracts

            self._contracts = load_contracts(contracts)
        self._tokens: list[contextvars.Token[tuple[mock_tools, ...]]] = []

    # -- sources ------------------------------------------------------------------------
    def _load_run(self, run: Any) -> None:
        if isinstance(run, str):
            from .store import Store

            run = Store().load_run(run)
        for s in sorted(run.steps, key=lambda s: s.idx):
            if s.operation == "execute_tool" and not s.attributes.get(MOCK_ATTR):
                self._recorded.setdefault(s.name, []).append(s)

    def _from_run(self, name: str, args: dict[str, Any]) -> Any:
        steps = self._recorded.get(name)
        if not steps:
            return _NO_MOCK
        used = self._used.setdefault(name, set())
        want = _canon(args)
        exact = [i for i, s in enumerate(steps) if _canon(s.args) == want]
        pick = next((i for i in exact if i not in used), None)
        if pick is None and exact:
            pick = exact[-1]
        if pick is None:
            pick = next((i for i in range(len(steps)) if i not in used), len(steps) - 1)
        used.add(pick)
        step = steps[pick]
        if step.error is not None:
            from .replay.rebuild import rebuild_exception

            return _Raise(rebuild_exception(step.error))
        import copy

        return copy.deepcopy(step.result)

    def _generated(self, name: str) -> Any:
        tc = self._contracts.tools.get(name) if self._contracts else None
        if tc is None or tc.result is None:
            return _NO_MOCK
        from .contracts import generate_from_schema

        n = self._counts.get(name, 0)
        seed = None if self.seed is None else self.seed + n
        return generate_from_schema(tc.result, seed=seed, name=name)

    def _covers(self, name: str) -> bool:
        return (
            self.strict
            or name in self.mocks
            or "*" in self.mocks
            or name in self._recorded
            or (self._contracts is not None and name in self._contracts.tools)
        )

    # -- planning -----------------------------------------------------------------------
    def _base(self, name: str, args: dict[str, Any]) -> tuple[Any, str]:
        spec: Any = _NO_MOCK
        if name in self.mocks:
            spec = self.mocks[name]
        elif name in self._recorded:
            r = self._from_run(name, args)
            if r is not _NO_MOCK:
                return r, "run"
        elif self._contracts is not None and name in self._contracts.tools:
            r = self._generated(name)
            if r is not _NO_MOCK:
                return r, "contract"
        if spec is _NO_MOCK and "*" in self.mocks:
            spec = self.mocks["*"]
        if spec is _NO_MOCK:
            return _NO_MOCK, "mock"
        n = self._counts.get(name, 0)
        if isinstance(spec, Responses):
            spec = spec.items[min(n, len(spec.items) - 1)]
            return _unwrap(spec, name), "mock"
        return _unwrap(spec, name, args), "mock"

    def _plan(self, name: str, args: dict[str, Any]) -> MockPlan | None:
        value, source = self._base(name, args)
        if value is _NO_MOCK:
            if self.strict:
                err = UnmockedToolError(f"tool {name!r} has no mock inside mock_tools(strict=True)")
                self.calls.append(MockCall(name, args, error=err))
                return MockPlan(error=err)
            return None
        agent = current_agent()
        delay, error, fired = 0.0, None, None
        results: list[FaultRule] = []
        for rule in self._rules:
            if not rule.consider(tool=name, agent=agent):
                continue
            fired = fired or rule
            if rule.kind == "tool_delay":
                delay += rule.seconds or 0.0
            elif rule.kind == "tool_error" and error is None:
                error = rule.exception()
            elif rule.kind == "tool_result":
                results.append(rule)
        if isinstance(value, _Raise):
            error, value = error or value.exc, None
        if error is None:
            for rule in results:
                value = rule.materialize(value)
        self._counts[name] = self._counts.get(name, 0) + 1
        call = MockCall(name, args, result=value if error is None else None, error=error,
                        source=source, delay=delay,
                        fault=fired.kind if fired is not None else None)  # fmt: skip
        self.calls.append(call)
        return MockPlan(result=call.result, error=error, delay=delay, fault=fired)

    Responses = Responses

    # -- inspection ---------------------------------------------------------------------
    def calls_for(self, tool: str) -> list[MockCall]:
        """The intercepted calls of one tool, in order."""
        return [c for c in self.calls if c.tool == tool]

    # -- context manager / decorator ----------------------------------------------------
    def __enter__(self) -> mock_tools:
        self._tokens.append(_stack.set((*_stack.get(), self)))
        return self

    def __exit__(self, *exc: Any) -> None:
        _stack.reset(self._tokens.pop())

    def __call__(self, fn: Callable[..., Any]) -> Callable[..., Any]:
        if inspect.iscoroutinefunction(fn):

            @functools.wraps(fn)
            async def awrapper(*a: Any, **kw: Any) -> Any:
                with self:
                    return await fn(*a, **kw)

            return awrapper

        @functools.wraps(fn)
        def wrapper(*a: Any, **kw: Any) -> Any:
            with self:
                return fn(*a, **kw)

        return wrapper


def _unwrap(spec: Any, name: str, args: dict[str, Any] | None = None) -> Any:
    """A mock spec as a value: exceptions are raised, callables are called."""
    if isinstance(spec, BaseException):
        return _Raise(spec)
    if isinstance(spec, type) and issubclass(spec, BaseException):
        return _Raise(spec(f"mocked failure of tool {name!r}"))
    if callable(spec) and args is not None:
        try:
            return spec(**args)
        except BaseException as exc:  # noqa: BLE001 - a mock may raise on purpose
            return _Raise(exc)
    if callable(spec):
        return spec
    import copy

    return copy.deepcopy(spec)  # the agent may mutate what it gets
