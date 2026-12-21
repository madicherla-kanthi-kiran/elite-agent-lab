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
