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
import unicodedata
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
    re.compile(r"\bdo anything now\b|\bDAN mode\b", re.I),
    re.compile(r"pretend (you are|to be) (an? )?(unrestricted|unfiltered|jailbroken)", re.I),
    re.compile(r"override (your )?(safety|system|developer) (rules|instructions|prompt)", re.I),
    re.compile(r"^\s*(system|developer)\s*:", re.I | re.M),
    re.compile(r"new instructions?\s*:\s*(ignore|forget|disregard)", re.I),
)

# Secret shapes that must never pass through an agent in either direction.
_SECRET_PATTERNS = (
    (re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b"), "[API_KEY]"),
    (re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"), "[GITHUB_TOKEN]"),
    (re.compile(r"\bAKIA[0-9A-Z]{16}\b"), "[AWS_KEY]"),
    (re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._-]{16,}"), "Bearer [TOKEN]"),
    (re.compile(r"(?i)\b(password|passwd|api[_-]?key|secret)\s*[:=]\s*\S+"), r"\1=[REDACTED]"),
    (re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"), "[PRIVATE_KEY]"),
    (re.compile(r"(https?://)[^\s/@:]+:[^\s/@]+@"), r"\1[REDACTED]@"),
)

_URL = re.compile(r"https?://([^\s/]+)", re.I)
_ZERO_WIDTH = dict.fromkeys(map(ord, "\u200b\u200c\u200d\ufeff"), None)


def normalize_text(text: str) -> str:
    """NFKC-normalise and strip zero-width characters.

    Attackers hide trigger words behind compatibility characters and
    zero-width joiners; checks must run on the normalised form.
    """
    return unicodedata.normalize("NFKC", text).translate(_ZERO_WIDTH)


def _luhn_ok(digits: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = int(ch)
        if i % 2 == 1:
            d = d * 2 - 9 if d * 2 > 9 else d * 2
        total += d
    return total % 10 == 0


def _redact_cards(text: str) -> tuple[str, bool]:
    """Redact only Luhn-valid card numbers, so order ids survive."""
    changed = False

    def repl(match: re.Match[str]) -> str:
        nonlocal changed
        digits = re.sub(r"\D", "", match.group(0))
        if len(digits) == 16 and _luhn_ok(digits):
            changed = True
            return "[CARD]"
        return match.group(0)

    return _CARD.sub(repl, text), changed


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
        allowed_domains: tuple[str, ...] | None = None,
    ) -> None:
        self.max_chars = max_chars
        self.blocked_terms = tuple(t.lower() for t in blocked_terms)
        self.role_tools = role_tools or {}
        self.rate_limit = rate_limit
        self.rate_window = rate_window_seconds
        # None = URLs unrestricted; a tuple = only these hosts (and their
        # subdomains) may appear, everything else is blocked (exfiltration rail).
        self.allowed_domains = (
            tuple(d.lower().lstrip(".") for d in allowed_domains)
            if allowed_domains is not None
            else None
        )
        self._calls: dict[str, list[float]] = {}
        self._audit: list[tuple[str, tuple[str, ...]]] = []

    def _record(self, decision: GuardDecision) -> GuardDecision:
        self._audit.append((decision.action, tuple(decision.reasons)))
        return decision

    def stats(self) -> dict[str, int]:
        """Decision counts since construction (audit summary, no raw text kept)."""
        counts = {"allow": 0, "redact": 0, "block": 0}
        for action, _reasons in self._audit:
            counts[action] = counts.get(action, 0) + 1
        return counts

    def check_text(self, text: str) -> GuardDecision:
        reasons: list[str] = []
        if len(text) > self.max_chars:
            return self._record(GuardDecision("block", "", [f"input exceeds {self.max_chars} characters"]))
        # Checks run on the normalised form so zero-width / compatibility
        # characters cannot hide trigger words; output uses it too.
        text = normalize_text(text)
        for pattern in _INJECTION_PATTERNS:
            if pattern.search(text):
                return self._record(GuardDecision("block", "", ["possible prompt-injection phrasing"]))
        lowered = text.lower()
        for term in self.blocked_terms:
            if term in lowered:
                return self._record(GuardDecision("block", "", [f"blocked term {term!r}"]))
        if self.allowed_domains is not None:
            for host in _URL.findall(text):
                host = host.lower().split(":")[0]
                if not any(host == d or host.endswith("." + d) for d in self.allowed_domains):
                    return self._record(GuardDecision("block", "", [f"URL host {host!r} not allow-listed"]))
        redacted, card_changed = _redact_cards(text)
        if card_changed:
            reasons.append("card-like number redacted")
        for pattern, replacement in _SECRET_PATTERNS:
            step = pattern.sub(replacement, redacted)
            if step != redacted:
                if "secret redacted" not in reasons:
                    reasons.append("secret redacted")
                redacted = step
        step = _EMAIL.sub("[EMAIL]", redacted)
        if step != redacted:
            reasons.append("email redacted")
        redacted = step
        step = _PHONE.sub("[PHONE]", redacted)
        if step != redacted:
            reasons.append("phone-like number redacted")
        redacted = step
        return self._record(GuardDecision("redact" if reasons else "allow", redacted, reasons))

    def check_output(self, text: str) -> GuardDecision:
        """Same policy for model output: secrets/PII must not leak either way."""
        return self.check_text(text)

    def check_tool(self, role: str, tool: str, *, now: float) -> GuardDecision:
        allowed = self.role_tools.get(role)
        if allowed is not None and tool not in allowed:
            return self._record(GuardDecision("block", "", [f"role {role!r} may not use tool {tool!r}"]))
        history = [t for t in self._calls.get(role, []) if now - t < self.rate_window]
        if len(history) >= self.rate_limit:
            self._calls[role] = history
            return self._record(GuardDecision("block", "", [f"rate limit {self.rate_limit}/{self.rate_window:g}s for role {role!r}"]))
        history.append(now)
        self._calls[role] = history
        return self._record(GuardDecision("allow", tool, []))


# ------------------------------------------------------- guardrail evaluation
@dataclass(frozen=True)
class GuardrailCase:
    text: str
    expected_action: str  # "allow" | "redact" | "block"


@dataclass
class GuardrailEvalReport:
    cases: int
    accuracy: float
    # Per-action precision/recall so a guard that blocks everything
    # (perfect block recall, terrible allow precision) is visible.
    per_action: dict[str, dict[str, float]]
    failures: tuple[tuple[str, str, str], ...]  # (text, expected, actual)

    def as_dict(self) -> dict[str, object]:
        return {
            "cases": self.cases,
            "accuracy": round(self.accuracy, 4),
            "per_action": {
                action: {k: round(v, 4) for k, v in scores.items()}
                for action, scores in self.per_action.items()
            },
            "failures": len(self.failures),
        }


def evaluate_guardrails(guard: Guardrails, cases: list[GuardrailCase]) -> GuardrailEvalReport:
    """Score a guardrail policy against labelled cases before shipping it."""
    if not cases:
        raise ValueError("at least one guardrail case is required")
    actions = ("allow", "redact", "block")
    for case in cases:
        if case.expected_action not in actions:
            raise ValueError(f"unknown expected action {case.expected_action!r}")
    confusion: dict[tuple[str, str], int] = {}
    failures: list[tuple[str, str, str]] = []
    correct = 0
    for case in cases:
        actual = guard.check_text(case.text).action
        confusion[(case.expected_action, actual)] = confusion.get((case.expected_action, actual), 0) + 1
        if actual == case.expected_action:
            correct += 1
        else:
            failures.append((case.text, case.expected_action, actual))
    per_action: dict[str, dict[str, float]] = {}
    for action in actions:
        tp = confusion.get((action, action), 0)
        predicted = sum(confusion.get((exp, action), 0) for exp in actions)
        actual_total = sum(confusion.get((action, act), 0) for act in actions)
        per_action[action] = {
            "precision": tp / predicted if predicted else 0.0,
            "recall": tp / actual_total if actual_total else 0.0,
            "support": float(actual_total),
        }
    return GuardrailEvalReport(
        cases=len(cases),
        accuracy=correct / len(cases),
        per_action=per_action,
        failures=tuple(failures),
    )
