"""RAG retrieval + evaluation harness (TF-IDF, stdlib only).

Original implementation of standard information-retrieval ideas:
sliding-window chunking, TF-IDF cosine search, and the usual ranking
metrics (recall@k, precision@k, MRR, nDCG@k) plus a simple
answer-faithfulness check based on token support in retrieved context.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = frozenset("the a an and or of to in is are was were for on with as by at from it this that be".split())


def tokenize(text: str, *, drop_stopwords: bool = True) -> list[str]:
    tokens = _TOKEN.findall(text.lower())
    if drop_stopwords:
        tokens = [t for t in tokens if t not in _STOP]
    return tokens


@dataclass(frozen=True)
class Document:
    doc_id: str
    text: str


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    text: str


def chunk_text(doc: Document, *, size: int = 60, overlap: int = 15) -> list[Chunk]:
    """Split a document into overlapping word windows."""
    if size < 1 or overlap < 0 or overlap >= size:
        raise ValueError("need 0 <= overlap < size")
    words = doc.text.split()
    if not words:
        return []
    chunks: list[Chunk] = []
    step = size - overlap
    for start in range(0, len(words), step):
        window = words[start : start + size]
        chunks.append(Chunk(f"{doc.doc_id}#{len(chunks)}", doc.doc_id, " ".join(window)))
        if start + size >= len(words):
            break
    return chunks


class TfidfIndex:
    """Inverted TF-IDF index with cosine-similarity search."""

    def __init__(self) -> None:
        self._chunks: list[Chunk] = []
        self._idf: dict[str, float] = {}
        self._vectors: list[dict[str, float]] = []
        self._norms: list[float] = []

    def __len__(self) -> int:
        return len(self._chunks)

    def add_documents(self, docs: list[Document], *, size: int = 60, overlap: int = 15) -> int:
        for doc in docs:
            self._chunks.extend(chunk_text(doc, size=size, overlap=overlap))
        self._rebuild()
        return len(self._chunks)

    def _rebuild(self) -> None:
        n = len(self._chunks)
        doc_freq: Counter[str] = Counter()
        term_freqs: list[Counter[str]] = []
        for chunk in self._chunks:
            counts = Counter(tokenize(chunk.text))
            term_freqs.append(counts)
            doc_freq.update(counts.keys())
        self._idf = {term: math.log((n + 1) / (df + 1)) + 1.0 for term, df in doc_freq.items()}
        self._vectors = []
        self._norms = []
        for counts in term_freqs:
            total = sum(counts.values()) or 1
            vector = {term: (count / total) * self._idf[term] for term, count in counts.items()}
            self._vectors.append(vector)
            self._norms.append(math.sqrt(sum(v * v for v in vector.values())) or 1.0)

    def search(self, query: str, *, k: int = 5) -> list[tuple[Chunk, float]]:
        if k < 1:
            raise ValueError("k must be >= 1")
        q_counts = Counter(tokenize(query))
        if not q_counts or not self._chunks:
            return []
        total = sum(q_counts.values())
        q_vector = {t: (c / total) * self._idf.get(t, 0.0) for t, c in q_counts.items() if t in self._idf}
        if not q_vector:
            return []
        q_norm = math.sqrt(sum(v * v for v in q_vector.values())) or 1.0
        scored: list[tuple[Chunk, float]] = []
        for chunk, vector, norm in zip(self._chunks, self._vectors, self._norms):
            dot = sum(weight * vector.get(term, 0.0) for term, weight in q_vector.items())
            if dot > 0:
                scored.append((chunk, dot / (q_norm * norm)))
        scored.sort(key=lambda item: (-item[1], item[0].chunk_id))
        return scored[:k]


@dataclass(frozen=True)
class EvalCase:
    query: str
    relevant_doc_ids: frozenset[str]


@dataclass
class EvalReport:
    cases: int
    k: int
    recall_at_k: float
    precision_at_k: float
    mrr: float
    ndcg_at_k: float

    def as_dict(self) -> dict[str, float | int]:
        return {
            "cases": self.cases,
            "k": self.k,
            "recall_at_k": round(self.recall_at_k, 4),
            "precision_at_k": round(self.precision_at_k, 4),
            "mrr": round(self.mrr, 4),
            "ndcg_at_k": round(self.ndcg_at_k, 4),
        }


def evaluate(index: TfidfIndex, cases: list[EvalCase], *, k: int = 5) -> EvalReport:
    """Score retrieval against labelled relevant document ids.

    Rankings are de-duplicated by document id before scoring, so several
    chunks from one document cannot inflate the metrics.
    """
    if not cases:
        raise ValueError("at least one evaluation case is required")
    recall_sum = precision_sum = rr_sum = ndcg_sum = 0.0
    for case in cases:
        if not case.relevant_doc_ids:
            raise ValueError(f"case {case.query!r} has no relevant documents")
        ranked: list[str] = []
        for chunk, _score in index.search(case.query, k=max(k * 4, k)):
            if chunk.doc_id not in ranked:
                ranked.append(chunk.doc_id)
            if len(ranked) >= k:
                break
        hits = [1 if doc_id in case.relevant_doc_ids else 0 for doc_id in ranked]
        recall_sum += sum(hits) / len(case.relevant_doc_ids)
        precision_sum += sum(hits) / k
        for rank, hit in enumerate(hits, start=1):
            if hit:
                rr_sum += 1.0 / rank
                break
        dcg = sum(hit / math.log2(rank + 1) for rank, hit in enumerate(hits, start=1))
        ideal = sum(1.0 / math.log2(rank + 1) for rank in range(1, min(len(case.relevant_doc_ids), k) + 1))
        ndcg_sum += dcg / ideal if ideal else 0.0
    n = len(cases)
    return EvalReport(n, k, recall_sum / n, precision_sum / n, rr_sum / n, ndcg_sum / n)


def faithfulness(answer: str, contexts: list[str]) -> float:
    """Fraction of answer content tokens that appear in the context.

    A cheap, deterministic proxy for groundedness: 1.0 means every
    content word in the answer is supported by retrieved text.
    """
    answer_tokens = set(tokenize(answer))
    if not answer_tokens:
        return 1.0
    context_tokens: set[str] = set()
    for context in contexts:
        context_tokens.update(tokenize(context))
    return len(answer_tokens & context_tokens) / len(answer_tokens)


# ------------------------------------------------------- deeper evaluation
@dataclass(frozen=True)
class CaseResult:
    """Per-case breakdown so a weak aggregate can be debugged, not guessed at."""

    query: str
    ranked_doc_ids: tuple[str, ...]
    relevant_doc_ids: frozenset[str]
    hits: int
    recall_at_k: float
    precision_at_k: float
    reciprocal_rank: float
    ndcg_at_k: float
    missed_doc_ids: tuple[str, ...]  # relevant docs absent from top-k
    first_relevant_rank: int | None  # 1-based; None = no hit in top-k


def _ranked_doc_ids(index: TfidfIndex, query: str, k: int) -> list[str]:
    ranked: list[str] = []
    for chunk, _score in index.search(query, k=max(k * 4, k)):
        if chunk.doc_id not in ranked:
            ranked.append(chunk.doc_id)
        if len(ranked) >= k:
            break
    return ranked


def evaluate_detailed(
    index: TfidfIndex, cases: list[EvalCase], *, k: int = 5
) -> tuple[EvalReport, list[CaseResult]]:
    """Like :func:`evaluate`, plus a per-case failure breakdown."""
    if not cases:
        raise ValueError("at least one evaluation case is required")
    if k < 1:
        raise ValueError("k must be >= 1")
    results: list[CaseResult] = []
    for case in cases:
        if not case.relevant_doc_ids:
            raise ValueError(f"case {case.query!r} has no relevant documents")
        ranked = _ranked_doc_ids(index, case.query, k)
        hits_list = [1 if d in case.relevant_doc_ids else 0 for d in ranked]
        hits = sum(hits_list)
        first_rank = next((r for r, h in enumerate(hits_list, 1) if h), None)
        dcg = sum(h / math.log2(r + 1) for r, h in enumerate(hits_list, 1))
        ideal = sum(1.0 / math.log2(r + 1) for r in range(1, min(len(case.relevant_doc_ids), k) + 1))
        results.append(
            CaseResult(
                query=case.query,
                ranked_doc_ids=tuple(ranked),
                relevant_doc_ids=case.relevant_doc_ids,
                hits=hits,
                recall_at_k=hits / len(case.relevant_doc_ids),
                precision_at_k=hits / k,
                reciprocal_rank=1.0 / first_rank if first_rank else 0.0,
                ndcg_at_k=dcg / ideal if ideal else 0.0,
                missed_doc_ids=tuple(sorted(case.relevant_doc_ids - set(ranked))),
                first_relevant_rank=first_rank,
            )
        )
    n = len(results)
    report = EvalReport(
        n,
        k,
        sum(r.recall_at_k for r in results) / n,
        sum(r.precision_at_k for r in results) / n,
        sum(r.reciprocal_rank for r in results) / n,
        sum(r.ndcg_at_k for r in results) / n,
    )
    return report, results


@dataclass(frozen=True)
class GradedEvalCase:
    """Case with graded relevance: doc_id -> grade (0 = irrelevant, higher = better)."""

    query: str
    grades: tuple[tuple[str, int], ...]

    def grade_map(self) -> dict[str, int]:
        return dict(self.grades)


@dataclass
class GradedEvalReport:
    cases: int
    k: int
    map_at_k: float  # mean average precision (binary relevance = grade > 0)
    hit_rate_at_k: float  # fraction of cases with >= 1 relevant doc in top-k
    graded_ndcg_at_k: float  # nDCG with gain 2**grade - 1
    mean_first_relevant_rank: float | None  # over cases that had a hit

    def as_dict(self) -> dict[str, float | int | None]:
        return {
            "cases": self.cases,
            "k": self.k,
            "map_at_k": round(self.map_at_k, 4),
            "hit_rate_at_k": round(self.hit_rate_at_k, 4),
            "graded_ndcg_at_k": round(self.graded_ndcg_at_k, 4),
            "mean_first_relevant_rank": (
                round(self.mean_first_relevant_rank, 4)
                if self.mean_first_relevant_rank is not None
                else None
            ),
        }


def evaluate_graded(index: TfidfIndex, cases: list[GradedEvalCase], *, k: int = 5) -> GradedEvalReport:
    if not cases:
        raise ValueError("at least one evaluation case is required")
    if k < 1:
        raise ValueError("k must be >= 1")
    ap_sum = hit_sum = ndcg_sum = 0.0
    first_ranks: list[int] = []
    for case in cases:
        grades = case.grade_map()
        if any(g < 0 for g in grades.values()):
            raise ValueError(f"case {case.query!r} has a negative grade")
        total_relevant = sum(1 for g in grades.values() if g > 0)
        if total_relevant == 0:
            raise ValueError(f"case {case.query!r} has no relevant documents")
        ranked = _ranked_doc_ids(index, case.query, k)
        hits_so_far = 0
        precision_sum = 0.0
        dcg = 0.0
        for rank, doc_id in enumerate(ranked, 1):
            grade = grades.get(doc_id, 0)
            if grade > 0:
                hits_so_far += 1
                precision_sum += hits_so_far / rank
                if hits_so_far == 1:
                    first_ranks.append(rank)
            dcg += (2**grade - 1) / math.log2(rank + 1)
        ap_sum += precision_sum / total_relevant
        hit_sum += 1.0 if hits_so_far else 0.0
        ideal_grades = sorted((g for g in grades.values() if g > 0), reverse=True)[:k]
        ideal = sum((2**g - 1) / math.log2(r + 1) for r, g in enumerate(ideal_grades, 1))
        ndcg_sum += dcg / ideal if ideal else 0.0
    n = len(cases)
    return GradedEvalReport(
        n,
        k,
        ap_sum / n,
        hit_sum / n,
        ndcg_sum / n,
        sum(first_ranks) / len(first_ranks) if first_ranks else None,
    )


@dataclass(frozen=True)
class FaithfulnessReport:
    score: float
    supported_tokens: tuple[str, ...]
    unsupported_tokens: tuple[str, ...]  # answer tokens with no context support
    sentence_scores: tuple[float, ...]  # per-sentence token support, in order


def faithfulness_detailed(answer: str, contexts: list[str]) -> FaithfulnessReport:
    """Token-support faithfulness with the unsupported words named.

    Naming the unsupported tokens turns a score into a fix list: those
    are exactly the claims a reviewer should check first.
    """
    answer_tokens = set(tokenize(answer))
    context_tokens: set[str] = set()
    for context in contexts:
        context_tokens.update(tokenize(context))
    supported = tuple(sorted(answer_tokens & context_tokens))
    unsupported = tuple(sorted(answer_tokens - context_tokens))
    sentences = [s for s in re.split(r"[.!?]+", answer) if s.strip()]
    sentence_scores = tuple(faithfulness(s, contexts) for s in sentences)
    score = len(supported) / len(answer_tokens) if answer_tokens else 1.0
    return FaithfulnessReport(score, supported, unsupported, sentence_scores)


def context_precision_at_k(ranked_doc_ids: list[str], relevant_doc_ids: frozenset[str], *, k: int = 5) -> float:
    """Rank-weighted precision of the retrieved context (RAGAS-style, lexical).

    Relevant docs ranked earlier count more; 1.0 means every relevant doc
    in the top-k sits above every irrelevant one.
    """
    if k < 1:
        raise ValueError("k must be >= 1")
    top = ranked_doc_ids[:k]
    hits = 0
    weighted = 0.0
    for rank, doc_id in enumerate(top, 1):
        if doc_id in relevant_doc_ids:
            hits += 1
            weighted += hits / rank
    return weighted / hits if hits else 0.0


@dataclass(frozen=True)
class GateResult:
    passed: bool
    failures: tuple[str, ...]  # human-readable threshold breaches
    deltas: tuple[tuple[str, float], ...]  # metric -> current - baseline


def regression_gate(
    current: EvalReport,
    baseline: EvalReport,
    *,
    max_drop: float = 0.02,
    floors: dict[str, float] | None = None,
) -> GateResult:
    """CI gate: fail if any metric drops more than ``max_drop`` vs baseline
    or falls below an absolute floor. Prevents silent retrieval regressions
    when chunking/indexing changes land."""
    if max_drop < 0:
        raise ValueError("max_drop must be >= 0")
    metrics = ("recall_at_k", "precision_at_k", "mrr", "ndcg_at_k")
    failures: list[str] = []
    deltas: list[tuple[str, float]] = []
    for name in metrics:
        cur = getattr(current, name)
        base = getattr(baseline, name)
        deltas.append((name, round(cur - base, 4)))
        if base - cur > max_drop:
            failures.append(f"{name} dropped {base - cur:.4f} ({base:.4f} -> {cur:.4f}), allowed {max_drop}")
        floor = (floors or {}).get(name)
        if floor is not None and cur < floor:
            failures.append(f"{name} {cur:.4f} below floor {floor}")
    return GateResult(passed=not failures, failures=tuple(failures), deltas=tuple(deltas))
