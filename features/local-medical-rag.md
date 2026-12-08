# Local medical RAG

Modular local RAG over NIH MedQuAD Q&A with trigger-driven ingest and swappable pipeline backends (`llamaindex` | `openrag_blocks` | `hybrid`).

Architecture follows the **UQLab PrefSum** pattern (composition root + typed DI contracts + jobs + UI factory) without depending on the uqlab package.

| PrefSum (uqlab) | Medical-rag |
|-----------------|-------------|
| `streamlit_app_prefsum.build_contracts` | `medical_rag.bootstrap.build_contracts` |
| `PrefSumContracts` (data / training / evaluation) | `MedicalRagContracts` (ingest / query / evaluation) |
| `annotated_*` domain modules as ports | `jobs.adapters` (`IngestAdapter`, `QueryAdapter`, `EvalAdapter`) |
| Training / eval jobs + `current_jobs` | `jobs.JobHandler` (`ingest`, `ask`, `demo`, `eval`, …) |
| `PrefSumPage(contracts).render()` | `presentation.ui.create_ui(contracts)` → FastAPI |
| Domain under `uqlab.summarization` | Domain under `application/` + `infrastructure/backends/` |

```bash
uv sync --extra openrag-blocks --extra ui   # Docling + BM25 + UI
DATA_DIR=./data/eval uv run medical-rag eval --backends llamaindex openrag_blocks hybrid
uv run medical-rag ask --backend hybrid "What are the treatments for coloboma?"

# One-shot PDF citation demo (ingest sample PDF → ask → UI with page highlights)
uv run medical-rag demo --backend hybrid
# or: uv run python scripts/one_go_pdf_ui.py
# If the default LLM lacks chat (e.g. tev1), set: LLM_MODEL=granite4.2:8b
```

## PDF / exact citations

On `openrag_blocks` / `hybrid`, PDFs under `data/incoming/` are parsed with **Docling HybridChunker**. Each chunk stores `page`, `bbox_json`, and optional `char_start`/`char_end`. Ask responses and the UI show excerpt + link to `/viewer` (PDF.js page + bbox overlay). Rebuild ingest after upgrading (`--rebuild`). MedQuAD rows stay text-only (no page cites).

## Triggers

| Trigger | When |
|---------|------|
| EmptyIndex | `ask` / `chat` / `watch` start and Chroma count is 0 |
| Fingerprint | Manifest fingerprint differs from current source config |
| IncomingWatch | New/changed file under `data/incoming/` |
| Manual | `medical-rag ingest` |

All publish `IngestRequested` → `IngestPipeline` → `IngestCompleted`.

## Query stages (`QueryPipeline`)

`AskResult` is built only in **`QueryPipeline.run`**. UI/CLI/handler just call `contracts.query.ask` → that.

```
question → ensure → rewrite → retrieve → gate → (refuse | generate) → cite → AskResult
```

| Step | Role |
|------|------|
| `ensure` | Warm index |
| `rewrite` | Search query (short `?` questions often unchanged) |
| `retrieve` | Dense ± BM25 RRF |
| `answerability` | Refuse off-topic; allow partial on-topic |
| `generate` | Grounded answer (skipped on refuse) |
| `cite` | Page/path provenance for UI |

`AskResult.trace` + `rewritten_query` are returned by CLI and `POST /api/ask` so you can see whether retrieve or the gate failed (e.g. “fibromyalgia” with no corpus match).

### Conversation log

Each ask appends to `data/conversations/YYYY-MM-DD.jsonl` (disable with `LOG_CONVERSATIONS=false`). Includes question, answer, citations, retrieved ids, and pipeline trace.

### Generation length

`GENERATE_MAX_TOKENS` defaults to **1024** (not 256). If the answer looks cut off mid-sentence, `QueryPipeline` auto-continues up to `GENERATE_CONTINUE_MAX` (default 2) times. Context headers use title/page — not empty `type=` / `focus=`.

## Corpus

- **MedQuAD** ([lavita/MedQuAD](https://huggingface.co/datasets/lavita/MedQuAD)) — rows with non-empty answers only
- **Incoming** — `data/incoming/*.{md,txt,pdf,docx,html}` (Docling on `openrag_blocks` / `hybrid`)

## Jobs + DI

Composition root wires infra → ports → contracts → jobs:

```
bootstrap.build_contracts()
  └─ MedicalRagContracts.create(root, ingest, query, evaluation, context)
bootstrap.build_handler()  → JobHandler(contracts)
presentation.ui.create_ui(contracts)  → FastAPI
presentation.cli  → argparse → JobHandler.{ingest,ask,demo,eval,…}
```

| Job | Port(s) | CLI |
|-----|---------|-----|
| ingest | `contracts.ingest.run` | `medical-rag ingest` |
| ask / chat | `contracts.query.ask` | `medical-rag ask` / `chat` |
| demo | ingest + query + UI | `medical-rag demo` |
| eval | `contracts.evaluation.run_holdout` | `medical-rag eval` |
| watch | `ingest.ensure_ready` / `watch_once` | `medical-rag watch` |
| ui | `create_ui(contracts)` | `medical-rag ui` |

## Simple UI

Same FastAPI + `/ui` pattern as textreg-loop AG-UI, thinner: one HTML page + `POST /api/ask`. Wired through `MedicalRagContracts` (asks via `contracts.query`).

```bash
uv sync --extra ui
uv run medical-rag ui
```

- **UI:** http://127.0.0.1:8130/ui
- **Health:** http://127.0.0.1:8130/health

## Notebooks

- [`notebooks/llamaindex_vs_openrag.ipynb`](../notebooks/llamaindex_vs_openrag.ipynb) — backend ports + eval metrics
- [`notebooks/chunk_to_source_provenance.ipynb`](../notebooks/chunk_to_source_provenance.ipynb) — chunk → original source offsets / highlight
- [`notebooks/book_recommender_vs_medical_rag.ipynb`](../notebooks/book_recommender_vs_medical_rag.ipynb) — chunking & retrieval vs BiancaGL2104/rag-book-recommender

## Disclaimer

Educational / informational only. Not a substitute for professional medical advice.

<!-- baseline-eval:start -->
## Baseline eval (MedQuAD holdout)

Protocol:

- Backend: `llamaindex`
- Index first `80` MedQuAD rows (answer-bearing kept).
- **In-corpus:** 20 questions sampled from indexed rows (seed `42`).
- **Out-of-corpus:** 5 questions from rows past the ingest limit (answers not in the index).
- Retrieval: query = original MedQuAD question, `top_k=5`. Hit if gold `medquad:{row}` (or a chunk `medquad:{row}#n`) is in the top 5.
- Answerability: gate should be YES on in-corpus, NO on out-of-corpus.
- Support: LLM judge on up to 10 generated in-corpus answers (claims appear in retrieved passages).

| Metric | Score | N |
|--------|-------|---|
| **hit@5** (in-corpus) | **100.00%** | 20 |
| **answerability accuracy** | **100.00%** | 25 |
| in-corpus YES rate | 100.00% | 20 |
| out-of-corpus NO rate | 100.00% | 5 |
| **support rate** (generated answers grounded) | **100.00%** | 10 |

Indexed chunks: 80. Evaluated at `2026-10-23T09:03:27.762477+00:00`.

Raw JSON: `data/eval/baseline_llamaindex.json`.

Re-run:

```bash
DATA_DIR=./data/eval uv run medical-rag eval --backend llamaindex --ingest-limit 80
```
<!-- baseline-eval:end -->

<!-- backend-compare:start -->
## Backend comparison (same MedQuAD holdout)

| Backend | hit@5 | answerability | support | chunks |
|---------|-------|---------------|---------|--------|
| `llamaindex` | 100.00% | 100.00% | 96.00% (n=25) | 300 |
| `openrag_blocks` | 100.00% | 100.00% | 100.00% (n=25) | 441 |
| `hybrid` | 100.00% | 98.46% | 92.00% (n=25) | 300 |

Backends: `llamaindex` (SentenceSplitter + dense), `openrag_blocks` (Docling parse + dense/BM25 hybrid), `hybrid` (Docling + LlamaIndex chunk/retrieve).

<!-- backend-compare:end -->
