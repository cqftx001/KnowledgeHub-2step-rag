from collections import Counter

from app.core.config import Settings
from app.services.knowledge_base_service import KnowledgeBaseService
from evaluation.dataset import (
    DEFAULT_CORPUS_DIR,
    load_golden_set,
    unreachable_evidence,
    validate_golden_set,
)
from evaluation.retrievers import (
    HashingEmbeddings,
    InMemoryVectorStoreAdapter,
    to_chunk,
)
from evaluation.run_eval import chunk_corpus


def test_golden_set_is_valid() -> None:
    items = load_golden_set()
    assert validate_golden_set(items) == []


def test_golden_set_covers_every_type_and_document() -> None:
    items = load_golden_set()
    types = Counter(item.type for item in items)
    assert set(types) == {
        "factual",
        "paraphrase",
        "cross_lingual",
        "multi_evidence",
        "unanswerable",
    }

    labeled_docs = {e.doc for item in items for e in item.evidence}
    corpus_docs = {p.name for p in DEFAULT_CORPUS_DIR.iterdir()}
    assert labeled_docs == corpus_docs


def test_every_span_fits_in_one_chunk_with_default_chunking(tmp_path) -> None:
    settings = Settings(
        postgres_url="postgresql+psycopg://unused@localhost/unused",
        document_root=tmp_path,
        chunk_size=800,
        chunk_overlap=120,
    )
    service = KnowledgeBaseService(
        settings=settings,
        vector_store=InMemoryVectorStoreAdapter(HashingEmbeddings()),
    )
    chunks = chunk_corpus(service, DEFAULT_CORPUS_DIR, "eval")

    assert unreachable_evidence(load_golden_set(), [to_chunk(c) for c in chunks]) == []
