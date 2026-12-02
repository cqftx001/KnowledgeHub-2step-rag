# KnowledgeHub

A local RAG-powered knowledge management and technical interview
preparation system built with Streamlit, LangChain, Ollama,
PostgreSQL, and pgvector.

## Demo

### Document Upload & Indexing

![Document Upload Demo](./knowledge-base.gif)

### RAG Question Answering

![RAG Chat Demo](./rag-chat.gif)

## Features

- TXT, Markdown, and PDF document ingestion
- Recursive document chunking
- Ollama embeddings and chat generation
- PostgreSQL and pgvector semantic search
- SHA-256 document deduplication
- Source-aware RAG answers
- Q&A, summary, and concept explanation modes
- AI-generated technical interview questions
- Knowledge-grounded answer evaluation
- Retrieval and answer-quality evaluation harness (golden set, Hit@k, MRR, LLM judge)
- Structured error handling and safe UI messages

## How It Works

KnowledgeHub is a classic **two-step RAG** pipeline, which is where the
repository name comes from:

1. **Retrieve** — the question is embedded with Ollama and the top-k most
   similar chunks (default 5) are fetched from PostgreSQL / pgvector.
2. **Generate** — the retrieved chunks are placed into the prompt as context,
   and the Ollama chat model streams an answer grounded in them, with the
   source documents shown alongside.

Documents are ingested once beforehand: parsed, split into overlapping chunks
(800 characters, 120 overlap by default), embedded, and stored with a SHA-256
document ID so the same file is never embedded twice.

## Architecture

```text
Streamlit UI (Knowledge Base · Chat · Interview pages)
    |
Application Services (knowledge base · RAG · interview)
    |
Document Parser / Ollama (chat + embeddings) / PGVector store
    |
PostgreSQL + pgvector
```

## Tech Stack

- Python 3.12, Streamlit
- LangChain (`langchain-core`, `langchain-ollama`, `langchain-postgres`)
- Ollama (default chat model `qwen3:8b`, embedding model `qwen3-embedding:8b`)
- PostgreSQL + pgvector
- pypdf, pydantic-settings, SQLAlchemy / psycopg 3
- pytest, ruff

## Project Structure

```text
app/
  main.py            # Streamlit entry point
  pages/             # Knowledge Base, Chat, Interview pages
  services/          # knowledge base ingestion, RAG, interview logic
  parser/            # TXT / Markdown / PDF parsing
  providers/ollama/  # chat and embedding model providers
  database/          # pgvector store
  prompts/           # RAG and interview prompts
  core/              # settings, logging, validation, exceptions
evaluation/          # golden set, corpus, metrics and the eval CLI
tests/
```

## Getting Started

### Prerequisites

- Python 3.12+
- [Ollama](https://ollama.com) running locally
- PostgreSQL with the pgvector extension

### 1. Pull the Ollama models

```bash
ollama pull qwen3:8b
ollama pull qwen3-embedding:8b
```

### 2. Start PostgreSQL with pgvector

```bash
docker run -d --name knowledgehub-db \
  -e POSTGRES_PASSWORD=postgres -e POSTGRES_DB=knowledgehub \
  -p 5432:5432 pgvector/pgvector:pg16
```

### 3. Configure and run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env   # adjust models, database URL, chunking, top-k
streamlit run app/main.py
```

All settings use the `KNOWLEDGEHUB_` prefix; see `.env.example` for the full list.

### Run tests

```bash
pytest
```

### Evaluate retrieval and answers

A labeled golden set (49 questions over a fixed 10-document corpus) and a
reproducible script measure Hit@k, Recall@k and MRR for dense, BM25 and hybrid
retrieval, and optionally answer faithfulness with an LLM judge:

```bash
python -m evaluation.run_eval
```

See [evaluation/README.md](./evaluation/README.md) for the metrics, the
labeling scheme and the limitations.
