"""Retrieval metrics computed against evidence spans.

Relevance is defined by *evidence spans*, not by chunk IDs: a retrieved chunk
counts as relevant for an evidence item when it comes from the labeled
document and contains the labeled span. Chunk IDs change whenever chunk_size
or chunk_overlap change; spans do not, so one golden set can compare many
chunking configurations.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import mean

_WHITESPACE = re.compile(r"\s+")


@dataclass(frozen=True, slots=True)
class Evidence:
    doc: str
    span: str


@dataclass(frozen=True, slots=True)
class RetrievedChunk:
    source: str
    chunk_index: int | None
    text: str


def normalize(text: str) -> str:
    return _WHITESPACE.sub(" ", text).strip().lower()


def supports(chunk: RetrievedChunk, evidence: Evidence) -> bool:
    return chunk.source == evidence.doc and normalize(evidence.span) in normalize(
        chunk.text
    )


def first_relevant_rank(
    retrieved: Sequence[RetrievedChunk],
    evidence: Sequence[Evidence],
) -> int | None:
    """1-based rank of the first chunk that supports any evidence item."""

    for rank, chunk in enumerate(retrieved, start=1):
        if any(supports(chunk, item) for item in evidence):
            return rank

    return None


def hit_at_k(
    retrieved: Sequence[RetrievedChunk],
    evidence: Sequence[Evidence],
    k: int,
) -> float:
    rank = first_relevant_rank(retrieved[:k], evidence)
    return 1.0 if rank is not None else 0.0


def recall_at_k(
    retrieved: Sequence[RetrievedChunk],
    evidence: Sequence[Evidence],
    k: int,
) -> float:
    """Fraction of evidence items covered by at least one of the top-k chunks."""

    if not evidence:
        raise ValueError("recall is undefined without evidence")

    top_k = retrieved[:k]
    covered = sum(
        1 for item in evidence if any(supports(chunk, item) for chunk in top_k)
    )

    return covered / len(evidence)


def reciprocal_rank(
    retrieved: Sequence[RetrievedChunk],
    evidence: Sequence[Evidence],
    k: int,
) -> float:
    """1/rank of the first relevant chunk within the top k, else 0 (MRR@k)."""

    rank = first_relevant_rank(retrieved[:k], evidence)
    return 0.0 if rank is None else 1.0 / rank


def score_question(
    retrieved: Sequence[RetrievedChunk],
    evidence: Sequence[Evidence],
    ks: Sequence[int],
) -> dict[str, float]:
    scores: dict[str, float] = {}

    for k in ks:
        scores[f"hit@{k}"] = hit_at_k(retrieved, evidence, k)
        scores[f"recall@{k}"] = recall_at_k(retrieved, evidence, k)

    scores[f"mrr@{max(ks)}"] = reciprocal_rank(retrieved, evidence, max(ks))
    return scores


def average(rows: Sequence[dict[str, float]]) -> dict[str, float]:
    if not rows:
        return {}

    return {key: mean(row[key] for row in rows) for key in rows[0]}
