"""Golden set loading and validation."""

import hashlib
import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from evaluation.metrics import Evidence, RetrievedChunk, normalize

EVAL_DIR = Path(__file__).resolve().parent
DEFAULT_CORPUS_DIR = EVAL_DIR / "corpus"
DEFAULT_GOLDEN_SET = EVAL_DIR / "golden_set.jsonl"

QUESTION_TYPES = {
    "factual",
    "paraphrase",
    "cross_lingual",
    "multi_evidence",
    "unanswerable",
}


@dataclass(frozen=True, slots=True)
class GoldenItem:
    id: str
    question: str
    type: str
    lang: str
    evidence: tuple[Evidence, ...]
    reference_answer: str

    @property
    def answerable(self) -> bool:
        return self.type != "unanswerable"


def load_golden_set(path: Path = DEFAULT_GOLDEN_SET) -> list[GoldenItem]:
    items: list[GoldenItem] = []

    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            raw = json.loads(line)

            try:
                items.append(
                    GoldenItem(
                        id=raw["id"],
                        question=raw["question"],
                        type=raw["type"],
                        lang=raw["lang"],
                        evidence=tuple(
                            Evidence(doc=e["doc"], span=e["span"])
                            for e in raw["evidence"]
                        ),
                        reference_answer=raw["reference_answer"],
                    )
                )
            except KeyError as exc:
                raise ValueError(
                    f"{path}:{line_number} is missing field {exc}"
                ) from exc

    return items


def validate_golden_set(
    items: Sequence[GoldenItem],
    corpus_dir: Path = DEFAULT_CORPUS_DIR,
) -> list[str]:
    """Return human-readable problems; an empty list means the set is valid."""

    problems: list[str] = []
    seen_ids: set[str] = set()
    corpus = {
        path.name: normalize(path.read_text(encoding="utf-8"))
        for path in corpus_dir.iterdir()
        if path.is_file()
    }

    for item in items:
        if item.id in seen_ids:
            problems.append(f"{item.id}: duplicate id")
        seen_ids.add(item.id)

        if item.type not in QUESTION_TYPES:
            problems.append(f"{item.id}: unknown type {item.type!r}")

        if item.answerable and not item.evidence:
            problems.append(f"{item.id}: answerable question without evidence")

        if not item.answerable and item.evidence:
            problems.append(f"{item.id}: unanswerable question with evidence")

        for evidence in item.evidence:
            text = corpus.get(evidence.doc)

            if text is None:
                problems.append(f"{item.id}: unknown doc {evidence.doc}")
            elif normalize(evidence.span) not in text:
                problems.append(
                    f"{item.id}: span not found in {evidence.doc}: {evidence.span!r}"
                )

    return problems


def unreachable_evidence(
    items: Iterable[GoldenItem],
    chunks: Sequence[RetrievedChunk],
) -> list[tuple[str, Evidence]]:
    """Evidence spans that no single chunk contains under this chunking.

    Such spans were cut by a chunk boundary, so no retriever can score them;
    report them instead of silently counting them as retrieval misses.
    """

    missing: list[tuple[str, Evidence]] = []

    for item in items:
        for evidence in item.evidence:
            if not any(
                chunk.source == evidence.doc
                and normalize(evidence.span) in normalize(chunk.text)
                for chunk in chunks
            ):
                missing.append((item.id, evidence))

    return missing


def fingerprint(paths: Iterable[Path]) -> str:
    digest = hashlib.sha256()

    for path in sorted(paths):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())

    return digest.hexdigest()
