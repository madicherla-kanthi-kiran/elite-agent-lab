"""Deterministic synthetic benchmarks. Run: python3 benchmarks/run_benchmarks.py"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from elite_agent_lab import (  # noqa: E402
    Document,
    EpisodicMemory,
    EvalCase,
    Guardrails,
    Orchestrator,
    TfidfIndex,
    default_registry,
    evaluate,
)

TOPICS = ["quantum qubits", "retrieval documents", "agent planner tools", "biryani rice cooking", "database indexing"]


def bench(name: str, iterations: int, fn) -> dict:
    started = time.perf_counter()
    for _ in range(iterations):
        fn()
    elapsed = time.perf_counter() - started
    return {
        "benchmark": name,
        "iterations": iterations,
        "seconds": round(elapsed, 4),
        "ops_per_second": round(iterations / elapsed) if elapsed else None,
    }


def main() -> None:
    docs = [
        Document(f"doc-{i}", f"{TOPICS[i % len(TOPICS)]} " * 12 + f"unique{i} detail{i}")
        for i in range(500)
    ]
    index = TfidfIndex()
    started = time.perf_counter()
    chunks = index.add_documents(docs)
    index_seconds = time.perf_counter() - started

    # Each query names its target's unique token, so the labelled relevant
    # document is unambiguous even though topics repeat across documents.
    cases = [
        EvalCase(f"{TOPICS[i % len(TOPICS)]} unique{i}", frozenset({f"doc-{i}"}))
        for i in range(0, 500, 25)
    ]
    report = evaluate(index, cases, k=5)

    orchestrator = Orchestrator(default_registry())
    memory = EpisodicMemory(capacity=1000)
    for i in range(500):
        memory.remember(f"{TOPICS[i % len(TOPICS)]} memory number {i}", importance=(i % 10) / 10, now=float(i))
    guard = Guardrails()

    results = [
        {"benchmark": "rag_index_500_docs", "chunks": chunks, "seconds": round(index_seconds, 4)},
        bench("rag_search_k5", 1000, lambda: index.search("quantum qubits entanglement", k=5)),
        bench("orchestrator_run_2_steps", 2000, lambda: orchestrator.run("calculate total 4 5 6 and count words")),
        bench("memory_recall_500_items", 1000, lambda: memory.recall("agent planner tools", now=1000.0)),
        bench("guardrail_check_text", 5000, lambda: guard.check_text("Summarise these notes for me please")),
        {"benchmark": "rag_eval_quality_synthetic", **report.as_dict()},
    ]
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
