"""Reproducible evaluation of KnowledgeHub retrieval (and optionally generation).

Examples (run from the repository root):

    # Retrieval only, real Ollama embeddings, in-memory index (no PostgreSQL)
    python -m evaluation.run_eval

    # Same, against pgvector through the app's VectorStoreService
    python -m evaluation.run_eval --backend pgvector

    # Compare chunk sizes
    python -m evaluation.run_eval --chunk-size 400 --chunk-overlap 60

    # Also generate answers and grade them with an LLM judge
    python -m evaluation.run_eval --retrievers dense --generate

    # Offline smoke run (no Ollama); numbers are meaningless, pipeline check only
    python -m evaluation.run_eval --embeddings hashing
"""

import argparse
import hashlib
import json
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from app.core.config import Settings
from app.services.knowledge_base_service import KnowledgeBaseService
from evaluation.dataset import (
    DEFAULT_CORPUS_DIR,
    DEFAULT_GOLDEN_SET,
    EVAL_DIR,
    GoldenItem,
    fingerprint,
    load_golden_set,
    unreachable_evidence,
    validate_golden_set,
)
from evaluation.metrics import average, score_question
from evaluation.retrievers import (
    BM25Retriever,
    DenseRetriever,
    HashingEmbeddings,
    HybridRetriever,
    InMemoryVectorStoreAdapter,
    Retriever,
    RetrieverSearchBackend,
    to_chunk,
)

DEFAULT_KS = (1, 3, 5, 10)
SUMMARY_COLUMNS = ("hit@1", "hit@3", "hit@5", "recall@5", "recall@10", "mrr@10")


# --------------------------------------------------------------------------
# Setup
# --------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--backend", choices=["memory", "pgvector"], default="memory")
    parser.add_argument(
        "--embeddings",
        choices=["ollama", "hashing"],
        default="ollama",
        help="'hashing' is a deterministic offline stand-in for smoke tests only.",
    )
    parser.add_argument(
        "--retrievers",
        default="dense,bm25,hybrid",
        help="Comma-separated subset of dense,bm25,hybrid.",
    )
    parser.add_argument("--ks", default=",".join(map(str, DEFAULT_KS)))
    parser.add_argument("--chunk-size", type=int)
    parser.add_argument("--chunk-overlap", type=int)
    parser.add_argument("--top-k", type=int, help="Context size for --generate.")
    parser.add_argument("--embedding-model")
    parser.add_argument("--chat-model")
    parser.add_argument("--generate", action="store_true")
    parser.add_argument(
        "--judge-model",
        help="Defaults to the chat model; a different (stronger) model is better.",
    )
    parser.add_argument(
        "--judge-allow-thinking",
        action="store_true",
        help="Do not send think=false to the judge (for models that reject it).",
    )
    parser.add_argument("--limit", type=int, help="Only the first N questions.")
    parser.add_argument("--golden-set", type=Path, default=DEFAULT_GOLDEN_SET)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS_DIR)
    parser.add_argument("--output-dir", type=Path, default=EVAL_DIR / "results")
    parser.add_argument(
        "--reset-index",
        action="store_true",
        help="pgvector only: delete this run's eval knowledge base before indexing.",
    )
    return parser.parse_args(argv)


def build_settings(args: argparse.Namespace, document_root: Path) -> Settings:
    overrides: dict[str, object] = {"document_root": document_root}

    if args.chunk_size is not None:
        overrides["chunk_size"] = args.chunk_size
    if args.chunk_overlap is not None:
        overrides["chunk_overlap"] = args.chunk_overlap
    if args.top_k is not None:
        overrides["retrieval_top_k"] = args.top_k
    if args.embedding_model:
        overrides["ollama_embedding_model"] = args.embedding_model
    if args.chat_model:
        overrides["ollama_chat_model"] = args.chat_model

    try:
        return Settings(**overrides)
    except Exception:
        if args.backend == "pgvector":
            raise
        # The in-memory backend never connects, so a missing database URL is fine.
        overrides["postgres_url"] = "postgresql+psycopg://unused@localhost/unused"
        return Settings(**overrides)


def build_embeddings(args: argparse.Namespace, settings: Settings) -> Embeddings:
    if args.embeddings == "hashing":
        return HashingEmbeddings()

    from app.providers.ollama.embedding_model import create_embedding_model

    return create_embedding_model(settings)


def knowledge_base_id(args: argparse.Namespace, settings: Settings) -> str:
    if args.backend == "memory":
        return "eval"

    # A persistent index must be keyed by everything that changes its content.
    # Otherwise SHA-256 dedup would silently keep chunks from an old chunk size
    # or embedding model, and the run would measure the wrong index.
    key = "|".join(
        [
            fingerprint(args.corpus.iterdir()),
            str(settings.chunk_size),
            str(settings.chunk_overlap),
            settings.ollama_embedding_model if args.embeddings == "ollama" else "hash",
        ]
    )
    return "eval-" + hashlib.sha256(key.encode()).hexdigest()[:16]


def corpus_files(corpus_dir: Path) -> list[Path]:
    return sorted(p for p in corpus_dir.iterdir() if p.is_file())


def chunk_corpus(
    service: KnowledgeBaseService,
    corpus_dir: Path,
    kb_id: str,
) -> list[Document]:
    """Chunk with the exact parser, splitter and metadata used by ingestion."""

    chunks: list[Document] = []

    for path in corpus_files(corpus_dir):
        documents = service.parser.parse(path, source_name=path.name)
        doc_chunks = service._split_documents(documents)
        service._add_metadata(
            chunks=doc_chunks,
            knowledge_base_id=kb_id,
            document_id=hashlib.sha256(path.read_bytes()).hexdigest(),
        )
        chunks.extend(doc_chunks)

    return chunks


def ingest_corpus(
    service: KnowledgeBaseService,
    corpus_dir: Path,
    kb_id: str,
    reset: bool,
) -> dict[str, int]:
    counts: dict[str, int] = defaultdict(int)

    for path in corpus_files(corpus_dir):
        content = path.read_bytes()

        if reset:
            service.vector_store.delete_document(
                knowledge_base_id=kb_id,
                document_id=hashlib.sha256(content).hexdigest(),
            )

        result = service.ingest_upload(
            filename=path.name,
            content=content,
            knowledge_base_id=kb_id,
        )
        counts[str(result.status)] += 1

    return dict(counts)


def git_commit() -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            cwd=EVAL_DIR,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


# --------------------------------------------------------------------------
# Retrieval evaluation
# --------------------------------------------------------------------------


def percentile(values: Sequence[float], pct: float) -> float:
    ordered = sorted(values)
    index = min(len(ordered) - 1, round(pct / 100 * (len(ordered) - 1)))
    return ordered[index]


def evaluate_retrieval(
    retriever: Retriever,
    items: Sequence[GoldenItem],
    ks: Sequence[int],
) -> dict:
    per_question = []
    latencies_ms = []
    k_max = max(ks)

    for item in items:
        if not item.answerable:
            continue

        started = time.perf_counter()
        documents = retriever.retrieve(item.question, k_max)
        latencies_ms.append((time.perf_counter() - started) * 1000)

        chunks = [to_chunk(d) for d in documents]
        scores = score_question(chunks, item.evidence, ks)
        per_question.append(
            {
                "id": item.id,
                "type": item.type,
                "lang": item.lang,
                "question": item.question,
                "scores": scores,
                "retrieved": [f"{c.source}#{c.chunk_index}" for c in chunks],
            }
        )

    by_type: dict[str, list[dict[str, float]]] = defaultdict(list)
    for row in per_question:
        by_type[row["type"]].append(row["scores"])

    return {
        "summary": average([row["scores"] for row in per_question]),
        "by_type": {
            t: {"n": len(rows), **average(rows)} for t, rows in sorted(by_type.items())
        },
        "latency_ms": {
            "p50": statistics.median(latencies_ms) if latencies_ms else None,
            "p95": percentile(latencies_ms, 95) if latencies_ms else None,
        },
        "questions": per_question,
    }


# --------------------------------------------------------------------------
# Generation evaluation
# --------------------------------------------------------------------------


def evaluate_generation(
    args: argparse.Namespace,
    settings: Settings,
    retriever: Retriever,
    kb_id: str,
    items: Sequence[GoldenItem],
) -> dict:
    from langchain_ollama import ChatOllama

    from app.providers.ollama.chat_model import create_chat_model
    from app.services.rag_service import RagService
    from evaluation.judge import AnswerJudge, strip_thinking

    rag = RagService(
        settings=settings,
        vector_store=RetrieverSearchBackend(retriever),
        chat_model=create_chat_model(settings),
    )

    judge_kwargs: dict[str, object] = {
        "model": args.judge_model or settings.ollama_chat_model,
        "base_url": settings.ollama_base_url,
        "temperature": 0,
        "format": "json",
    }
    if not args.judge_allow_thinking:
        judge_kwargs["reasoning"] = False
    judge = AnswerJudge(ChatOllama(**judge_kwargs))

    rows = []
    for item in items:
        stream, documents = rag.ask(item.question, knowledge_base_id=kb_id)
        answer = strip_thinking("".join(stream))
        verdict = judge.judge(
            question=item.question,
            context=RagService._build_context(documents),
            answer=answer,
            reference=item.reference_answer,
            answerable=item.answerable,
        )
        rows.append(
            {
                "id": item.id,
                "type": item.type,
                "question": item.question,
                "answer": answer,
                "faithfulness": verdict.faithfulness,
                "claims": verdict.claims_total,
                "correctness": verdict.correctness,
                "refused": verdict.refused,
                "judge_parse_failures": verdict.parse_failures,
            }
        )
        print(f"  generated {item.id}", file=sys.stderr)

    def mean_of(values: list) -> float | None:
        present = [v for v in values if v is not None]
        return statistics.mean(present) if present else None

    answerable = [r for r in rows if r["type"] != "unanswerable"]
    unanswerable = [r for r in rows if r["type"] == "unanswerable"]

    return {
        "judge_model": judge_kwargs["model"],
        "summary": {
            "faithfulness": mean_of([r["faithfulness"] for r in rows]),
            "correctness": mean_of([r["correctness"] for r in answerable]),
            "refusal_rate_unanswerable": mean_of(
                [
                    None if r["refused"] is None else float(r["refused"])
                    for r in unanswerable
                ]
            ),
            "false_refusal_rate_answerable": mean_of(
                [
                    None if r["refused"] is None else float(r["refused"])
                    for r in answerable
                ]
            ),
            "judge_parse_failures": sum(r["judge_parse_failures"] for r in rows),
            "n_answerable": len(answerable),
            "n_unanswerable": len(unanswerable),
        },
        "questions": rows,
    }


# --------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------


def fmt(value: float | None, digits: int = 3) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def render_markdown(report: dict) -> str:
    cfg = report["config"]
    lines = [
        "# KnowledgeHub evaluation report",
        "",
        f"- Run at: {report['run_at']}  ·  commit: `{cfg['git_commit']}`",
        f"- Backend: {cfg['backend']}  ·  embeddings: {cfg['embeddings']} "
        f"(`{cfg['embedding_model']}`)",
        f"- Chunking: size {cfg['chunk_size']} / overlap {cfg['chunk_overlap']} "
        f"→ {cfg['chunk_count']} chunks from {cfg['document_count']} documents",
        f"- Golden set: {cfg['questions_answerable']} answerable + "
        f"{cfg['questions_unanswerable']} unanswerable questions "
        f"(sha256 `{cfg['golden_set_sha256'][:12]}`, corpus "
        f"`{cfg['corpus_sha256'][:12]}`)",
    ]

    if cfg["embeddings"] == "hashing":
        lines += [
            "",
            "> ⚠️ Hashing embeddings: offline smoke run. These numbers do not "
            "describe the real system.",
        ]

    if report["unreachable_evidence"]:
        lines += [
            "",
            f"> ⚠️ {len(report['unreachable_evidence'])} evidence span(s) are cut "
            "by a chunk boundary under this chunking and cannot be retrieved "
            "by any retriever: "
            + ", ".join(e["id"] for e in report["unreachable_evidence"]),
        ]

    lines += [
        "",
        "## Retrieval",
        "",
        "| retriever | " + " | ".join(SUMMARY_COLUMNS) + " | p50 ms | p95 ms |",
        "|---" * (len(SUMMARY_COLUMNS) + 3) + "|",
    ]
    for name, result in report["retrieval"].items():
        summary = result["summary"]
        lines.append(
            f"| {name} | "
            + " | ".join(fmt(summary.get(col)) for col in SUMMARY_COLUMNS)
            + f" | {fmt(result['latency_ms']['p50'], 1)}"
            + f" | {fmt(result['latency_ms']['p95'], 1)} |"
        )

    lines += ["", "### Hit@5 by question type", ""]
    types = sorted({t for r in report["retrieval"].values() for t in r["by_type"]})
    lines.append("| retriever | " + " | ".join(types) + " |")
    lines.append("|---" * (len(types) + 1) + "|")
    for name, result in report["retrieval"].items():
        cells = []
        for t in types:
            row = result["by_type"].get(t)
            cells.append(f"{fmt(row.get('hit@5'), 2)} (n={row['n']})" if row else "-")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")

    lines += ["", "### Misses at k=5 (for error analysis)", ""]
    for name, result in report["retrieval"].items():
        misses = [q for q in result["questions"] if q["scores"].get("hit@5") == 0]
        lines.append(
            f"- **{name}**: "
            + (", ".join(f"{q['id']} ({q['type']})" for q in misses) or "none")
        )

    generation = report.get("generation")
    if generation:
        s = generation["summary"]
        lines += [
            "",
            f"## Generation (retriever: {generation['retriever']}, "
            f"top_k {cfg['retrieval_top_k']}, chat `{cfg['chat_model']}`, "
            f"judge `{generation['judge_model']}`)",
            "",
            "| metric | value |",
            "|---|---|",
            f"| faithfulness (supported claims / claims) | {fmt(s['faithfulness'])} |",
            f"| correctness vs reference (0-1) | {fmt(s['correctness'])} |",
            f"| refusal rate on unanswerable (higher is better) | "
            f"{fmt(s['refusal_rate_unanswerable'])} |",
            f"| false refusal rate on answerable (lower is better) | "
            f"{fmt(s['false_refusal_rate_answerable'])} |",
            f"| judge JSON parse failures | {s['judge_parse_failures']} |",
        ]

    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> dict:
    args = parse_args(argv)
    ks = sorted({int(k) for k in args.ks.split(",")})
    names = [n.strip() for n in args.retrievers.split(",") if n.strip()]
    unknown = set(names) - {"dense", "bm25", "hybrid"}
    if unknown:
        raise SystemExit(f"Unknown retrievers: {sorted(unknown)}")

    items = load_golden_set(args.golden_set)
    problems = validate_golden_set(items, args.corpus)
    if problems:
        raise SystemExit("Golden set is invalid:\n" + "\n".join(problems))
    if args.limit:
        items = items[: args.limit]

    with tempfile.TemporaryDirectory(prefix="knowledgehub-eval-") as tmp:
        settings = build_settings(args, Path(tmp))
        embeddings = build_embeddings(args, settings)

        if args.backend == "memory":
            backend = InMemoryVectorStoreAdapter(embeddings)
        else:
            from app.database.vector_store import VectorStoreService

            backend = VectorStoreService(settings=settings, embedding_model=embeddings)

        kb_id = knowledge_base_id(args, settings)
        service = KnowledgeBaseService(settings=settings, vector_store=backend)
        chunks = chunk_corpus(service, args.corpus, kb_id)
        unreachable = unreachable_evidence(items, [to_chunk(c) for c in chunks])

        dense = DenseRetriever(backend, kb_id)
        bm25 = BM25Retriever(chunks)
        available: dict[str, Retriever] = {
            "dense": dense,
            "bm25": bm25,
            "hybrid": HybridRetriever([dense, bm25]),
        }

        if "dense" in names or "hybrid" in names or args.generate:
            print(
                f"Indexing corpus into '{kb_id}' ({args.backend})...", file=sys.stderr
            )
            ingest_counts = ingest_corpus(
                service, args.corpus, kb_id, reset=args.reset_index
            )
        else:
            ingest_counts = {}

        retrieval = {}
        for name in names:
            print(f"Evaluating retrieval: {name}", file=sys.stderr)
            retrieval[name] = evaluate_retrieval(available[name], items, ks)

        report: dict = {
            "run_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "config": {
                "git_commit": git_commit(),
                "python": platform.python_version(),
                "backend": args.backend,
                "embeddings": args.embeddings,
                "embedding_model": (
                    settings.ollama_embedding_model
                    if args.embeddings == "ollama"
                    else "hashing-ngram-512"
                ),
                "chat_model": settings.ollama_chat_model,
                "chunk_size": settings.chunk_size,
                "chunk_overlap": settings.chunk_overlap,
                "retrieval_top_k": settings.retrieval_top_k,
                "ks": ks,
                "knowledge_base_id": kb_id,
                "ingest": ingest_counts,
                "chunk_count": len(chunks),
                "document_count": len(corpus_files(args.corpus)),
                "questions_answerable": sum(1 for i in items if i.answerable),
                "questions_unanswerable": sum(1 for i in items if not i.answerable),
                "golden_set_sha256": fingerprint([args.golden_set]),
                "corpus_sha256": fingerprint(corpus_files(args.corpus)),
            },
            "unreachable_evidence": [
                {"id": qid, "doc": e.doc, "span": e.span} for qid, e in unreachable
            ],
            "retrieval": retrieval,
        }

        if args.generate:
            gen_name = names[0]
            print(f"Generating answers with retriever: {gen_name}", file=sys.stderr)
            generation = evaluate_generation(
                args, settings, available[gen_name], kb_id, items
            )
            generation["retriever"] = gen_name
            report["generation"] = generation

    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out_dir = args.output_dir / stamp
    out_dir.mkdir(parents=True, exist_ok=True)
    markdown = render_markdown(report)
    (out_dir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "report.md").write_text(markdown, encoding="utf-8")

    print(markdown)
    print(f"Saved to {out_dir}", file=sys.stderr)
    return report


if __name__ == "__main__":
    main()
