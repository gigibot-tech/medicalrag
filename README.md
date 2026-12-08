# medical-rag

Local medical RAG with **LlamaIndex + Chroma + Ollama**. Modular, trigger-driven ingest over MedQuAD (NIH Q&A) and optional files in `data/incoming/`.

**Not clinical advice.** Answers are grounded in retrieved corpus passages only.

## Prerequisites

- [Ollama](https://ollama.com) running locally with:
  - `qwen-hf` (or set `LLM_MODEL`)
  - `nomic-embed-text` (or set `EMBED_MODEL`)

```bash
ollama pull qwen-hf
ollama pull nomic-embed-text
```

## Setup

```bash
cd medical-rag
uv sync --group dev
uv sync --extra openrag-blocks   # optional: Docling + BM25 backends
cp .env.example .env   # optional overrides
```

## CLI

```bash
# Bootstrap index (MedQuAD, answer-bearing rows only)
uv run medical-rag ingest --limit 50

# Backends: llamaindex (default) | openrag_blocks | hybrid
uv run medical-rag ingest --backend hybrid --limit 50
uv run medical-rag ask --backend openrag_blocks "What is type 2 diabetes?"

# REPL
uv run medical-rag chat

# Watch data/incoming/ for new files + keep index warm
uv run medical-rag watch

# Simple browser UI (reuses AskQuestion)
uv sync --extra ui
uv run medical-rag ui
# → http://127.0.0.1:8130/ui

# One-shot: sample PDF → Docling ingest → ask → UI with page citations
uv sync --extra openrag-blocks --extra ui
uv run medical-rag demo --backend hybrid
# or: uv run python scripts/one_go_pdf_ui.py

# Baseline / three-way backend eval → features/local-medical-rag.md
DATA_DIR=./data/eval uv run medical-rag eval --ingest-limit 80
DATA_DIR=./data/eval uv run medical-rag eval --backends llamaindex openrag_blocks hybrid
```

## Architecture

- **Domain** — documents, events, ports (`Parser` / `Chunker` / `Retriever`)
- **Application** — ingest pipeline, query use case, event bus
- **Infrastructure** — MedQuAD/incoming sources, Chroma, Ollama, `backends/`
- **Presentation** — thin CLI

Ingest fires on: empty index, fingerprint change, incoming file watch, or manual CLI. See [features/local-medical-rag.md](features/local-medical-rag.md).

## Config

| Env var | Default |
|---------|---------|
| `OLLAMA_HOST` | `http://127.0.0.1:11434` |
| `LLM_MODEL` | `qwen-hf` |
| `EMBED_MODEL` | `nomic-embed-text` |
| `TOP_K` | `5` |
| `DATA_DIR` | `./data` |
| `PIPELINE_BACKEND` | `llamaindex` |
