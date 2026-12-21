"""Episodic memory with decay + input/output guardrails (stdlib only).

Original implementation of two agent patterns:
- memory that ranks by relevance x importance x recency decay, evicts
  under capacity pressure, and merges near-duplicates;
- a policy layer that redacts PII, blocks obvious prompt-injection
  phrasing, enforces per-role tool permissions and a rate limit.
Time is injected (`now` parameters) so behaviour is deterministic in tests.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

from .rag_eval import tokenize


# ---------------------------------------------------------------- memory
@dataclass
class MemoryItem:
    text: str
    importance: float  # 0..1
    created_at: float
    last_accessed: float
    accesses: int = 0
    tokens: frozenset[str] = field(default=frozenset(), repr=False)


class EpisodicMemory:
    def __init__(self, *, capacity: int = 500, half_life_seconds: float = 7 * 24 * 3600) -> None:
        if capacity < 1 or half_life_seconds <= 0:
            raise ValueError("capacity and half-life must be positive")
        self.capacity = capacity
        self.half_life = half_life_seconds
        self._items: list[MemoryItem] = []

    def __len__(self) -> int:
        return len(self._items)

    def _decay(self, item: MemoryItem, now: float) -> float:
        age = max(0.0, now - item.last_accessed)
        return 0.5 ** (age / self.half_life)

    def _strength(self, item: MemoryItem, now: float) -> float:
        return (0.2 + item.importance) * self._decay(item, now) * (1.0 + math.log1p(item.accesses))

    def remember(self, text: str, *, importance: float = 0.5, now: float) -> MemoryItem:
        if not text.strip():
            raise ValueError("memory text must not be empty")
        if not 0.0 <= importance <= 1.0:
            raise ValueError("importance must be within [0, 1]")
        # Consolidation: a near-duplicate refreshes the existing item
        # instead of storing a second copy.
        new_tokens = set(tokenize(text))
        for item in self._items:
            union = new_tokens | item.tokens
            if union and len(new_tokens & item.tokens) / len(union) >= 0.85:
                item.importance = max(item.importance, importance)
                item.last_accessed = now
                item.accesses += 1
                return item
        item = MemoryItem(text=text, importance=importance, created_at=now, last_accessed=now, tokens=frozenset(new_tokens))
        self._items.append(item)
        if len(self._items) > self.capacity:
            weakest = min(self._items, key=lambda it: self._strength(it, now))
            self._items.remove(weakest)
        return item

    def recall(self, query: str, *, k: int = 5, now: float) -> list[tuple[MemoryItem, float]]:
        q_tokens = set(tokenize(query))
        if not q_tokens:
            return []
        scored: list[tuple[MemoryItem, float]] = []
        for item in self._items:
            tokens = item.tokens
            overlap = len(q_tokens & tokens) / len(q_tokens | tokens) if tokens else 0.0
            if overlap == 0:
                continue
            score = overlap * self._strength(item, now)
            scored.append((item, score))
        scored.sort(key=lambda pair: -pair[1])
        top = scored[:k]
        for item, _score in top:  # recalling a memory strengthens it
            item.accesses += 1
            item.last_accessed = now
        return top

    def forget_before(self, cutoff: float) -> int:
        before = len(self._items)
        self._items = [it for it in self._items if it.last_accessed >= cutoff]
        return before - len(self._items)


# ------------------------------------------------------------ guardrails
_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
_PHONE = re.compile(r"(?<!\d)(?:\+?\d{1,3}[\s-]?)?(?:\d[\s-]?){9}\d(?!\d)")
_CARD = re.compile(r"(?<!\d)(?:\d[ -]?){15}\d(?!\d)")

_INJECTION_PATTERNS = (
    re.compile(r"ignore (all )?(previous|prior|above) instructions", re.I),
    re.compile(r"reveal (your )?(system prompt|instructions|api key)", re.I),
    re.compile(r"you are now (in )?(developer|admin|unrestricted) mode", re.I),
    re.compile(r"disregard (the )?(rules|policy|guardrails)", re.I),
)


@dataclass
class GuardDecision:
    action: str  # "allow" | "redact" | "block"
    text: str
    reasons: list[str] = field(default_factory=list)


class Guardrails:
    """Policy checks for agent input/output and tool use."""

    def __init__(
        self,
        *,
        max_chars: int = 8000,
        blocked_terms: tuple[str, ...] = (),
        role_tools: dict[str, set[str]] | None = None,
        rate_limit: int = 60,
        rate_window_seconds: float = 60.0,
    ) -> None:
        self.max_chars = max_chars
        self.blocked_terms = tuple(t.lower() for t in blocked_terms)
        self.role_tools = role_tools or {}
        self.rate_limit = rate_limit
        self.rate_window = rate_window_seconds
        self._calls: dict[str, list[float]] = {}

    def check_text(self, text: str) -> GuardDecision:
        reasons: list[str] = []
        if len(text) > self.max_chars:
            return GuardDecision("block", "", [f"input exceeds {self.max_chars} characters"])
        for pattern in _INJECTION_PATTERNS:
            if pattern.search(text):
                return GuardDecision("block", "", ["possible prompt-injection phrasing"])
        lowered = text.lower()
        for term in self.blocked_terms:
            if term in lowered:
                return GuardDecision("block", "", [f"blocked term {term!r}"])
        redacted = _CARD.sub("[CARD]", text)
        if redacted != text:
            reasons.append("card-like number redacted")
        step = _EMAIL.sub("[EMAIL]", redacted)
        if step != redacted:
            reasons.append("email redacted")
        redacted = step
        step = _PHONE.sub("[PHONE]", redacted)
        if step != redacted:
            reasons.append("phone-like number redacted")
        redacted = step
        return GuardDecision("redact" if reasons else "allow", redacted, reasons)

    def check_tool(self, role: str, tool: str, *, now: float) -> GuardDecision:
        allowed = self.role_tools.get(role)
        if allowed is not None and tool not in allowed:
            return GuardDecision("block", "", [f"role {role!r} may not use tool {tool!r}"])
        history = [t for t in self._calls.get(role, []) if now - t < self.rate_window]
        if len(history) >= self.rate_limit:
            self._calls[role] = history
            return GuardDecision("block", "", [f"rate limit {self.rate_limit}/{self.rate_window:g}s for role {role!r}"])
        history.append(now)
        self._calls[role] = history
        return GuardDecision("allow", tool, [])
