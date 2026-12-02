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
- Structured error handling and safe UI messages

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
