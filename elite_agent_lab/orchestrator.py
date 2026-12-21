"""Deterministic multi-agent orchestration with tool budgets and a critic.

Original, standard-library-only implementation inspired by common agent
patterns (planner / executor / critic, tool registries, traces, loop
detection). No model calls: planners and tools are plain callables, which
makes every run reproducible and unit-testable.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from typing import Any, Callable


class BudgetExceeded(RuntimeError):
    """Raised when a run exceeds its tool-call or step budget."""


class LoopDetected(RuntimeError):
    """Raised when the same tool call repeats too many times."""


class ToolNotAllowed(PermissionError):
    """Raised when a tool is missing from the registry or allow-list."""


@dataclass(frozen=True)
class Step:
    """One planned unit of work."""

    name: str
    tool: str
    args: dict[str, Any] = field(default_factory=dict)
    required_terms: tuple[str, ...] = ()


@dataclass
class TraceEvent:
    kind: str
    detail: str
    at_ms: float


@dataclass
class RunResult:
    goal: str
    outputs: dict[str, Any]
    trace: list[TraceEvent]
    tool_calls: int
    retries: int
    ok: bool


ToolFn = Callable[..., Any]
PlannerFn = Callable[[str], list[Step]]


class ToolRegistry:
    """Allow-listed tools with light argument-type validation."""

    _TYPES: dict[str, type] = {"str": str, "int": int, "float": (int, float), "bool": bool, "list": list, "dict": dict}  # type: ignore[dict-item]

    def __init__(self, allowed: set[str] | None = None) -> None:
        self._tools: dict[str, tuple[ToolFn, dict[str, str]]] = {}
        self._allowed = allowed

    def register(self, name: str, fn: ToolFn, schema: dict[str, str] | None = None) -> None:
        if self._allowed is not None and name not in self._allowed:
            raise ToolNotAllowed(f"tool {name!r} is not on the allow-list")
        self._tools[name] = (fn, schema or {})

    def names(self) -> list[str]:
        return sorted(self._tools)

    def call(self, name: str, args: dict[str, Any]) -> Any:
        if name not in self._tools:
            raise ToolNotAllowed(f"unknown tool {name!r}")
        fn, schema = self._tools[name]
        for key, type_name in schema.items():
            if key not in args:
                raise ValueError(f"tool {name!r} missing argument {key!r}")
            expected = self._TYPES[type_name]
            # bool is a subclass of int; reject it where a number is wanted.
            if isinstance(args[key], bool) and type_name in ("int", "float"):
                raise TypeError(f"argument {key!r} must be {type_name}")
            if not isinstance(args[key], expected):
                raise TypeError(f"argument {key!r} must be {type_name}")
        extra = set(args) - set(schema) if schema else set()
        if extra:
            raise ValueError(f"tool {name!r} got unexpected arguments {sorted(extra)}")
        return fn(**args)


def keyword_planner(goal: str) -> list[Step]:
    """A tiny deterministic planner: route by intent keywords in the goal."""
    text = goal.lower()
    steps: list[Step] = []
    if any(w in text for w in ("sum", "add", "total", "calculate")):
        numbers = [int(tok) for tok in text.replace(",", " ").split() if tok.lstrip("-").isdigit()]
        steps.append(Step("calculate", "add", {"numbers": numbers or [0]}))
    if any(w in text for w in ("upper", "shout", "uppercase")):
        steps.append(Step("shout", "upper", {"text": goal}))
    if any(w in text for w in ("count", "words", "length")):
        steps.append(Step("count", "word_count", {"text": goal}))
    if not steps:
        steps.append(Step("echo", "echo", {"text": goal}, required_terms=tuple(goal.split()[:1])))
    return steps


def default_registry() -> ToolRegistry:
    registry = ToolRegistry(allowed={"add", "upper", "word_count", "echo"})
    registry.register("add", lambda numbers: sum(numbers), {"numbers": "list"})
    registry.register("upper", lambda text: text.upper(), {"text": "str"})
    registry.register("word_count", lambda text: len(text.split()), {"text": "str"})
    registry.register("echo", lambda text: text, {"text": "str"})
    return registry


class Critic:
    """Validates a step output; returns a list of problems (empty = pass)."""

    def review(self, step: Step, output: Any) -> list[str]:
        problems: list[str] = []
        if output is None or (isinstance(output, str) and not output.strip()):
            problems.append("empty output")
        rendered = str(output).lower()
        for term in step.required_terms:
            if term.lower() not in rendered:
                problems.append(f"missing required term {term!r}")
        return problems


class Orchestrator:
    """Planner -> Executor -> Critic loop with budgets and loop detection."""

    def __init__(
        self,
        registry: ToolRegistry,
        planner: PlannerFn = keyword_planner,
        critic: Critic | None = None,
        max_tool_calls: int = 20,
        max_retries_per_step: int = 1,
        max_identical_calls: int = 2,
    ) -> None:
        if max_tool_calls < 1:
            raise ValueError("max_tool_calls must be >= 1")
        self.registry = registry
        self.planner = planner
        self.critic = critic or Critic()
        self.max_tool_calls = max_tool_calls
        self.max_retries_per_step = max_retries_per_step
        self.max_identical_calls = max_identical_calls

    @staticmethod
    def _fingerprint(step: Step) -> str:
        payload = json.dumps({"tool": step.tool, "args": step.args}, sort_keys=True, default=str)
        return hashlib.sha256(payload.encode()).hexdigest()[:16]

    def run(self, goal: str) -> RunResult:
        if not goal.strip():
            raise ValueError("goal must not be empty")
        started = time.perf_counter()
        trace: list[TraceEvent] = []

        def log(kind: str, detail: str) -> None:
            trace.append(TraceEvent(kind, detail, (time.perf_counter() - started) * 1000))

        steps = self.planner(goal)
        log("plan", f"{len(steps)} step(s): {[s.name for s in steps]}")
        outputs: dict[str, Any] = {}
        seen: dict[str, int] = {}
        calls = 0
        retries = 0
        ok = True

        for step in steps:
            attempt = 0
            while True:
                if calls >= self.max_tool_calls:
                    raise BudgetExceeded(f"tool-call budget {self.max_tool_calls} exceeded")
                fingerprint = self._fingerprint(step)
                seen[fingerprint] = seen.get(fingerprint, 0) + 1
                if seen[fingerprint] > self.max_identical_calls:
                    raise LoopDetected(f"identical call to {step.tool!r} repeated {seen[fingerprint]} times")
                calls += 1
                output = self.registry.call(step.tool, dict(step.args))
                log("tool", f"{step.name} -> {step.tool} (call {calls})")
                problems = self.critic.review(step, output)
                if not problems:
                    outputs[step.name] = output
                    log("critic", f"{step.name} passed")
                    break
                log("critic", f"{step.name} failed: {problems}")
                if attempt >= self.max_retries_per_step:
                    ok = False
                    outputs[step.name] = output
                    break
                attempt += 1
                retries += 1
        return RunResult(goal=goal, outputs=outputs, trace=trace, tool_calls=calls, retries=retries, ok=ok)
