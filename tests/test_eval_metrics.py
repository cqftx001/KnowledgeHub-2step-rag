import pytest

from evaluation.metrics import (
    Evidence,
    RetrievedChunk,
    hit_at_k,
    recall_at_k,
    reciprocal_rank,
    score_question,
    supports,
)

EVIDENCE = (
    Evidence(doc="a.md", span="alpha fact"),
    Evidence(doc="b.md", span="beta fact"),
)


def chunk(source: str, text: str) -> RetrievedChunk:
    return RetrievedChunk(source=source, chunk_index=0, text=text)


def test_supports_ignores_case_and_whitespace() -> None:
    assert supports(chunk("a.md", "x  ALPHA\nfact y"), EVIDENCE[0])


def test_supports_requires_labeled_document() -> None:
    assert not supports(chunk("other.md", "alpha fact"), EVIDENCE[0])


def test_hit_recall_and_rr_by_rank() -> None:
    retrieved = [
        chunk("c.md", "noise"),
        chunk("a.md", "the alpha fact"),
        chunk("d.md", "noise"),
        chunk("b.md", "the beta fact"),
    ]

    assert hit_at_k(retrieved, EVIDENCE, 1) == 0.0
    assert hit_at_k(retrieved, EVIDENCE, 2) == 1.0
    assert recall_at_k(retrieved, EVIDENCE, 2) == 0.5
    assert recall_at_k(retrieved, EVIDENCE, 4) == 1.0
    assert reciprocal_rank(retrieved, EVIDENCE, 10) == 0.5
    assert reciprocal_rank(retrieved, EVIDENCE, 1) == 0.0


def test_score_question_keys() -> None:
    scores = score_question([chunk("a.md", "alpha fact")], EVIDENCE, [1, 5])
    assert scores == {
        "hit@1": 1.0,
        "recall@1": 0.5,
        "hit@5": 1.0,
        "recall@5": 0.5,
        "mrr@5": 1.0,
    }


def test_recall_without_evidence_is_an_error() -> None:
    with pytest.raises(ValueError):
        recall_at_k([], (), 5)
