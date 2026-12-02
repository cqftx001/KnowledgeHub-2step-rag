# KnowledgeHub evaluation

A small, versioned benchmark for the RAG pipeline, plus a script that
reproduces every number from a clean checkout.

It answers two separate questions:

1. **Retrieval:** does the right chunk reach the model? (Hit@k, Recall@k, MRR)
2. **Generation (optional):** given what was retrieved, is the answer grounded,
   correct, and does the model admit when the knowledge base has no answer?

They are measured separately on purpose. When an answer is wrong, the first
question is whether retrieval missed the evidence or the model ignored it.

## What is in here

```text
evaluation/
  corpus/            10 fixed interview-prep notes (5 Chinese, 5 English)
  golden_set.jsonl   49 labeled questions
  metrics.py         Hit@k / Recall@k / MRR against evidence spans
  dataset.py         loading, validation, chunk-boundary check
  retrievers.py      dense (the app's), BM25, hybrid (RRF)
  judge.py           LLM-as-judge prompts for generation metrics
  run_eval.py        the CLI
```

### Golden set

Each line is one question:

```json
{"id": "q003", "question": "一个热点key突然过期，瞬间大量请求打到数据库，这种情况怎么处理？",
 "type": "paraphrase", "lang": "zh",
 "evidence": [{"doc": "redis_cache_problems.md", "span": "解决方案一是互斥锁"},
              {"doc": "redis_cache_problems.md", "span": "解决方案二是逻辑过期"}],
 "reference_answer": "这是缓存击穿。可以用互斥锁……"}
```

| type | count | what it tests |
|---|---|---|
| factual | 19 | the question reuses the document's wording |
| paraphrase | 7 | same meaning, different words (where keyword search struggles) |
| cross_lingual | 13 | English question over a Chinese note, or the reverse |
| multi_evidence | 4 | needs two facts, sometimes from two documents |
| unanswerable | 6 | near-miss topics the corpus does not cover (e.g. Redis Cluster hash slots) |

**Labels are evidence spans, not chunk IDs.** A retrieved chunk is relevant when it
comes from the labeled document and contains the span (case and whitespace
insensitive). Chunk IDs change every time `chunk_size` or `chunk_overlap` changes;
spans do not, so the same golden set can compare chunking configurations.

The flip side: a span can be cut in half by a chunk boundary, and then no
retriever can find it. The script reports such spans as `unreachable_evidence`
instead of silently counting them as misses. With the default 800/120 chunking
there are none (enforced by `tests/test_golden_set.py`).

Unanswerable questions are excluded from retrieval metrics (there is nothing to
retrieve) and used only by the generation refusal metric.

## Metrics

For each answerable question, with the ranked list of retrieved chunks:

- **Hit@k**: 1 if any of the top k chunks supports any evidence span, else 0.
- **Recall@k**: share of the question's evidence spans covered by the top k.
  Equals Hit@k for single-evidence questions; differs on multi-evidence ones.
- **MRR@10**: 1 / rank of the first relevant chunk (0 if none in the top 10).
  Hit@k ignores *where* in the list the evidence is; MRR rewards ranking it first.
- **Latency p50 / p95** of the retrieval call (includes query embedding for dense).

All are averaged over questions, and also broken down by question type.

Generation metrics (`--generate`), judged by a local LLM with JSON output:

- **Faithfulness**: the judge splits the answer into claims and checks each against
  the retrieved context; score = supported / total.
- **Correctness**: 0 / 1 / 2 against the reference answer, scaled to 0-1.
- **Refusal rate on unanswerable** (want high) and **false refusal rate on
  answerable** (want low).

## Running

From the repository root, with the project installed (`pip install -e ".[dev]"`)
and Ollama running with the models from `.env`:

```bash
# Retrieval: dense vs BM25 vs hybrid, in-memory index (no PostgreSQL needed)
python -m evaluation.run_eval

# The app's real storage path: pgvector through VectorStoreService
python -m evaluation.run_eval --backend pgvector

# Chunking experiments
python -m evaluation.run_eval --chunk-size 400 --chunk-overlap 60
python -m evaluation.run_eval --chunk-size 1200 --chunk-overlap 150

# Generation + LLM judge (slow: ~4 model calls per question)
python -m evaluation.run_eval --retrievers dense --generate --judge-model qwen3:14b

# Offline smoke run (no Ollama). Numbers are meaningless; it only checks the plumbing.
python -m evaluation.run_eval --embeddings hashing
```

Each run writes `evaluation/results/<UTC timestamp>/report.md` and `report.json`
(git-ignored). The report header records the commit, models, chunking, chunk
count and SHA-256 of the corpus and golden set, so any number can be traced to
exactly what produced it.

Notes:

- `--backend pgvector` indexes into a knowledge base named `eval-<hash>`, where the
  hash covers the corpus, chunk size, overlap and embedding model. Without that,
  the app's SHA-256 document dedup would skip re-indexing after a chunking change
  and you would measure the old index. Use `--reset-index` to force a rebuild.
- `--generate` uses the first retriever in `--retrievers` and the app's own
  `RagService` (same prompt, same context format, `retrieval_top_k` from settings).
- The judge sends `think=false` by default. If your judge model rejects it, add
  `--judge-allow-thinking`.

## Honest limitations

- **Small corpus.** 10 documents, ~32 chunks at the default chunking. With so few
  chunks, Hit@5 is easier than it would be on a real knowledge base; treat the
  numbers as a regression baseline and for *relative* comparisons, not as an
  absolute quality claim.
- **49 questions.** One question is ~2.3 points of Hit@k. Differences of a few
  points between configurations are noise.
- **Written by the same author as the corpus.** Questions tend to echo the
  document's wording, which favors keyword search. The paraphrase and
  cross-lingual types exist to counter that.
- **LLM judge bias.** Using the chat model as its own judge inflates scores;
  pass a different, stronger `--judge-model`, and spot-check `report.json` by hand.
- **BM25 tokenization** uses Chinese character bigrams instead of a word
  segmenter such as jieba, to avoid a dependency.

## Extending

Add questions to `golden_set.jsonl` (copy a span verbatim from the corpus),
then run `pytest tests/test_golden_set.py`; it fails on a typo in a span, an
unknown document, or a span that the default chunking splits. To evaluate your
own notes, point `--corpus` and `--golden-set` at your own files.
