"""Elite Agent Lab: original, stdlib-only agent pattern implementations."""

from .free_tier import AllProvidersFailed, FallbackChain, RateLimited, StepCache, offline_plan
from .memory_guardrails import EpisodicMemory, GuardDecision, Guardrails
from .orchestrator import (
    BudgetExceeded,
    Critic,
    LoopDetected,
    Orchestrator,
    Step,
    ToolNotAllowed,
    ToolRegistry,
    default_registry,
    keyword_planner,
)
from .rag_eval import (
    Chunk,
    Document,
    EvalCase,
    EvalReport,
    TfidfIndex,
    chunk_text,
    evaluate,
    faithfulness,
    tokenize,
)

__all__ = [
    "AllProvidersFailed",
    "BudgetExceeded",
    "FallbackChain",
    "RateLimited",
    "StepCache",
    "offline_plan",
    "Chunk",
    "Critic",
    "Document",
    "EpisodicMemory",
    "EvalCase",
    "EvalReport",
    "GuardDecision",
    "Guardrails",
    "LoopDetected",
    "Orchestrator",
    "Step",
    "TfidfIndex",
    "ToolNotAllowed",
    "ToolRegistry",
    "chunk_text",
    "default_registry",
    "evaluate",
    "faithfulness",
    "keyword_planner",
    "tokenize",
]

__version__ = "0.1.0"
