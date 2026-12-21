"""Free-first execution: result cache, provider fallback, offline planner.

Agent loops burn quota fast when every step calls a hosted model.
This module adds the zero-cost path used before any paid call:

* ``StepCache`` -- memoises step results by (tool, normalised input)
  with a TTL, so a retried or repeated step is free.
* ``FallbackChain`` -- tries callables in order (free tier first,
  then the next free tier, then a local function); a failure or a
  ``RateLimited`` signal moves to the next link instead of aborting.
  Every attempt is recorded so the trace shows which link answered.
* ``offline_plan`` -- a deterministic keyword planner (no model) that
  turns a goal into ordered steps, for fully offline runs and tests.

Standard library only; no network calls are made here.
"""

from __future__ import annotations

import hashlib
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Callable, Optional


class RateLimited(Exception):
    """Raised by a provider callable when its free quota is exhausted."""


class AllProvidersFailed(Exception):
    """Raised when every link in a fallback chain failed."""


def _normalise(text: str) -> str:
    return " ".join(text.lower().split())


class StepCache:
    """Thread-safe bounded LRU cache for agent step results."""

    def __init__(self, maxsize: int = 256, ttl_seconds: float = 3600.0,
                 clock: Callable[[], float] = time.monotonic) -> None:
        if maxsize <= 0:
            raise ValueError("maxsize must be positive")
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive")
        self.maxsize = maxsize
        self.ttl_seconds = ttl_seconds
        self._clock = clock
        self._entries: "OrderedDict[str, tuple[float, object]]" = OrderedDict()
        self._lock = threading.Lock()
        self._hits = 0
        self._misses = 0

    @staticmethod
    def key(tool: str, payload: str) -> str:
        raw = f"{tool}\0{_normalise(payload)}".encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def get(self, tool: str, payload: str):
        key = self.key(tool, payload)
        now = self._clock()
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                self._misses += 1
                return None
            stored_at, value = entry
            if now - stored_at > self.ttl_seconds:
                del self._entries[key]
                self._misses += 1
                return None
            self._entries.move_to_end(key)
            self._hits += 1
            return value

    def put(self, tool: str, payload: str, value) -> None:
        key = self.key(tool, payload)
        with self._lock:
            self._entries[key] = (self._clock(), value)
            self._entries.move_to_end(key)
            while len(self._entries) > self.maxsize:
                self._entries.popitem(last=False)

    def stats(self) -> dict:
        with self._lock:
            total = self._hits + self._misses
            return {"size": len(self._entries), "maxsize": self.maxsize,
                    "hits": self._hits, "misses": self._misses,
                    "hit_rate": round(self._hits / total, 4) if total else 0.0}


@dataclass
class Attempt:
    provider: str
    ok: bool
    error: str = ""


@dataclass
class FallbackChain:
    """Ordered providers: first success wins, failures fall through."""

    providers: list  # list[tuple[str, Callable[[str], str]]]
    cache: Optional[StepCache] = None
    attempts: list = field(default_factory=list)

    def run(self, prompt: str, *, tool: str = "complete") -> tuple[str, str]:
        """Return ``(source, result)``; source is provider or ``cache``."""
        if not prompt or not prompt.strip():
            raise ValueError("prompt must not be empty")
        if self.cache is not None:
            cached = self.cache.get(tool, prompt)
            if cached is not None:
                return "cache", cached
        errors = []
        for name, handler in self.providers:
            try:
                result = handler(prompt)
            except RateLimited:
                self.attempts.append(Attempt(name, False, "rate limited"))
                errors.append(f"{name}: rate limited")
                continue
            except Exception as exc:  # provider boundary: fall through
                self.attempts.append(Attempt(name, False, str(exc)))
                errors.append(f"{name}: {exc}")
                continue
            self.attempts.append(Attempt(name, True))
            if self.cache is not None:
                self.cache.put(tool, prompt, result)
            return name, result
        raise AllProvidersFailed(
            "all providers failed: " + ("; ".join(errors) or "none configured"))


# Verb -> step template for the offline planner. Deliberately small
# and predictable: offline planning should be boring and testable.
_PLAN_RULES = (
    (("search", "find", "look up", "research"), "search for: {goal}"),
    (("summarise", "summarize", "summary"), "summarise the findings"),
    (("write", "draft", "compose"), "draft the output"),
    (("check", "verify", "test", "review"), "verify the result"),
    (("send", "email", "message"), "ask for approval before sending"),
)


def offline_plan(goal: str) -> list[str]:
    """Deterministic step list for a goal, with no model involved.

    Always ends with a verification step; sending anything always
    requires an approval step first.
    """
    text = _normalise(goal)
    if not text:
        raise ValueError("goal must not be empty")
    steps = []
    for keywords, template in _PLAN_RULES:
        if any(keyword in text for keyword in keywords):
            steps.append(template.format(goal=goal.strip()))
    if not steps:
        steps.append(f"work on: {goal.strip()}")
    if "verify the result" not in steps:
        steps.append("verify the result")
    return steps
