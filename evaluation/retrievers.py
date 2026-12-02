"""Retrievers compared by the harness: dense (the app's), BM25 and hybrid RRF.

Dense retrieval goes through the application's own VectorStoreService
interface, so evaluating "dense" measures what the Chat page actually does.
BM25 and hybrid exist only here, as candidates to compare against.
"""

import hashlib
import math
import re
from collections import Counter
from collections.abc import Sequence
from typing import Protocol
from uuid import uuid4

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import InMemoryVectorStore

from evaluation.metrics import RetrievedChunk


class Retriever(Protocol):
    name: str

    def retrieve(self, query: str, k: int) -> list[Document]: ...


class SearchBackend(Protocol):
    def search(self, query: str, knowledge_base_id: str, k: int) -> list[Document]: ...


def to_chunk(document: Document) -> RetrievedChunk:
    return RetrievedChunk(
        source=document.metadata.get("source", "unknown"),
        chunk_index=document.metadata.get("chunk_index"),
        text=document.page_content,
    )


def chunk_key(document: Document) -> tuple[str, int | None]:
    return (
        document.metadata.get("source", "unknown"),
        document.metadata.get("chunk_index"),
    )


# --------------------------------------------------------------------------
# Dense
# --------------------------------------------------------------------------


class InMemoryVectorStoreAdapter:
    """Implements the subset of VectorStoreService the services call.

    Lets the harness run the real KnowledgeBaseService ingestion and the real
    RagService without PostgreSQL.
    """

    def __init__(self, embedding_model: Embeddings) -> None:
        self._store = InMemoryVectorStore(embedding_model)

    def _metadatas(self) -> list[dict]:
        return [row["metadata"] for row in self._store.store.values()]

    def add_documents(self, documents: list[Document]) -> list[str]:
        ids = [str(uuid4()) for _ in documents]
        return self._store.add_documents(documents, ids=ids)

    def document_exists(self, knowledge_base_id: str, content_hash: str) -> bool:
        return any(
            m.get("knowledge_base_id") == knowledge_base_id
            and m.get("content_hash") == content_hash
            for m in self._metadatas()
        )

    def delete_document(self, *, knowledge_base_id: str, document_id: str) -> None:
        ids = [
            key
            for key, row in self._store.store.items()
            if row["metadata"].get("knowledge_base_id") == knowledge_base_id
            and row["metadata"].get("document_id") == document_id
        ]
        self._store.delete(ids)

    def search(self, query: str, knowledge_base_id: str, k: int) -> list[Document]:
        return self._store.similarity_search(
            query,
            k=k,
            filter=lambda doc: (
                doc.metadata.get("knowledge_base_id") == knowledge_base_id
            ),
        )


class DenseRetriever:
    name = "dense"

    def __init__(self, backend: SearchBackend, knowledge_base_id: str) -> None:
        self.backend = backend
        self.knowledge_base_id = knowledge_base_id

    def retrieve(self, query: str, k: int) -> list[Document]:
        return self.backend.search(
            query=query,
            knowledge_base_id=self.knowledge_base_id,
            k=k,
        )


class HashingEmbeddings(Embeddings):
    """Deterministic character n-gram hashing embeddings.

    For smoke tests and CI only: it needs no model server, but it is a lexical
    signal, so numbers produced with it say nothing about the real embedding
    model and must never be reported as results.
    """

    def __init__(self, dimensions: int = 512) -> None:
        self.dimensions = dimensions

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        compact = re.sub(r"\s+", " ", text.lower())

        for n in (2, 3):
            for i in range(len(compact) - n + 1):
                gram = compact[i : i + n]
                bucket = int.from_bytes(hashlib.md5(gram.encode()).digest()[:4], "big")
                vector[bucket % self.dimensions] += 1.0

        norm = math.sqrt(sum(v * v for v in vector)) or 1.0
        return [v / norm for v in vector]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


# --------------------------------------------------------------------------
# Sparse
# --------------------------------------------------------------------------

_LATIN = re.compile(r"[a-z0-9_]+")
_CJK_RUN = re.compile(r"[一-鿿]+")


def tokenize(text: str) -> list[str]:
    """Latin words plus CJK character bigrams (no segmenter dependency)."""

    lowered = text.lower()
    tokens = _LATIN.findall(lowered)

    for run in _CJK_RUN.findall(lowered):
        if len(run) == 1:
            tokens.append(run)
        else:
            tokens.extend(run[i : i + 2] for i in range(len(run) - 1))

    return tokens


class BM25Retriever:
    name = "bm25"

    def __init__(
        self,
        chunks: Sequence[Document],
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.chunks = list(chunks)
        self.k1 = k1
        self.b = b
        self.term_freqs = [Counter(tokenize(c.page_content)) for c in self.chunks]
        self.lengths = [sum(tf.values()) for tf in self.term_freqs]
        self.avg_length = sum(self.lengths) / max(len(self.lengths), 1)

        doc_freq: Counter[str] = Counter()
        for tf in self.term_freqs:
            doc_freq.update(tf.keys())

        n = len(self.chunks)
        self.idf = {
            term: math.log(1 + (n - df + 0.5) / (df + 0.5))
            for term, df in doc_freq.items()
        }

    def score(self, query: str) -> list[float]:
        terms = tokenize(query)
        scores: list[float] = []

        for tf, length in zip(self.term_freqs, self.lengths, strict=True):
            total = 0.0
            for term in terms:
                freq = tf.get(term)
                if not freq:
                    continue
                denom = freq + self.k1 * (
                    1 - self.b + self.b * length / self.avg_length
                )
                total += self.idf[term] * freq * (self.k1 + 1) / denom
            scores.append(total)

        return scores

    def retrieve(self, query: str, k: int) -> list[Document]:
        scores = self.score(query)
        ranked = sorted(range(len(self.chunks)), key=lambda i: scores[i], reverse=True)
        return [self.chunks[i] for i in ranked[:k] if scores[i] > 0]


# --------------------------------------------------------------------------
# Hybrid
# --------------------------------------------------------------------------


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[Document]],
    k: int = 60,
) -> list[Document]:
    scores: dict[tuple[str, int | None], float] = {}
    documents: dict[tuple[str, int | None], Document] = {}

    for ranked in ranked_lists:
        for rank, document in enumerate(ranked, start=1):
            key = chunk_key(document)
            documents.setdefault(key, document)
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)

    ordered = sorted(scores, key=lambda key: scores[key], reverse=True)
    return [documents[key] for key in ordered]


class HybridRetriever:
    name = "hybrid"

    def __init__(
        self,
        retrievers: Sequence[Retriever],
        candidate_depth: int = 20,
        rrf_k: int = 60,
    ) -> None:
        self.retrievers = list(retrievers)
        self.candidate_depth = candidate_depth
        self.rrf_k = rrf_k

    def retrieve(self, query: str, k: int) -> list[Document]:
        depth = max(k, self.candidate_depth)
        lists = [r.retrieve(query, depth) for r in self.retrievers]
        return reciprocal_rank_fusion(lists, k=self.rrf_k)[:k]


class RetrieverSearchBackend:
    """Expose any Retriever through VectorStoreService.search for RagService."""

    def __init__(self, retriever: Retriever) -> None:
        self.retriever = retriever

    def search(self, query: str, knowledge_base_id: str, k: int) -> list[Document]:
        return self.retriever.retrieve(query, k)
