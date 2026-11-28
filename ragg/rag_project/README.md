# Hybrid Retrieval-Augmented Generation with Citation Verification

Production-style RAG for the real Kaggle **Single-Topic RAG Evaluation Dataset**. The pipeline combines BGE dense retrieval, Okapi BM25, exact-keyword boosting, weighted and reciprocal-rank fusion, BGE cross-encoder reranking, grounded Groq/Ollama generation, claim-level evidence checking, citations, abstention, evaluation, and SQLite audit logging.

## Verified dataset

| File | Rows | Role |
|---|---:|---|
| `documents.csv` | 20 | Corpus (`index`, `source_url`, `text`) |
| `single_passage_answer_questions.csv` | 40 | Answerable questions |
| `multi_passage_answer_questions.csv` | 40 | Answerable questions |
| `no_answer_questions.csv` | 40 | Unanswerable questions |

`document_index` maps to `documents.csv:index`. No synthetic documents, outputs, or scores are created.
With the checked-in defaults, preprocessing produces **281** source-traceable chunks and the local persistent Chroma collection contains **281** BGE embeddings.

## Quick start

Python 3.11 or 3.12 is recommended for ML-package compatibility.

```powershell
cd rag_project
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
# Add GROQ_API_KEY to .env, or choose LLM_PROVIDER=ollama.
python scripts/inspect_dataset.py data/raw
python scripts/preprocess.py
python scripts/build_index.py
python -m uvicorn app.main:app --reload
```

In another terminal, start the React dashboard:

```powershell
cd frontend
npm install
npm run dev
```

API docs: `http://localhost:8000/docs`. React dashboard: `http://localhost:5173` during local development, or `http://localhost:8501` with Docker Compose. The Vite and Docker Nginx proxies route `/api` requests to FastAPI.

## Commands

```powershell
python scripts/run_pipeline.py "What do keybullet kin drop?"
python scripts/evaluate.py
python -m pytest
```

Evaluation writes real per-question output to `data/evaluation/retrieval_results.csv` and `.json`, with aggregates in `summary.json`. Missing credentials or unavailable metrics are reported, never fabricated.

## API

- `GET /health`
- `GET /stats`
- `POST /upload` (CSV or ZIP)
- `POST /upload/pdf` (extracts and indexes one PDF; returns a `pdf_id`)
- `GET /pdfs` (lists previously indexed PDFs)
- `POST /retrieve`
- `POST /query`
- `POST /evaluate`
- `GET /experiments`

## Architecture

```text
Dataset -> normalize -> chunk -> BGE embeddings -> ChromaDB
                              \-> BM25 -----------/
Query -> semantic + BM25 -> keyword boost -> weighted/RRF fusion
      -> candidate pool -> BGE reranker -> evidence threshold
      -> Groq/Ollama -> claims -> evidence verification -> citations/audit
```

All chunks preserve document, passage, source, and character-position traceability. Queries, retrieval stages, answers, claims, citations, scores, and latency are logged in SQLite.

### Ask questions about a PDF

In the React dashboard, select **Uploaded PDF**, upload a PDF, then select it as the active document and ask a question. Uploaded PDFs are stored in isolated Chroma collections and do not alter the Kaggle evaluation corpus. Text-based PDFs are supported directly; scanned/image-only PDFs require OCR.

API clients can upload a PDF and pass the returned ID to `/query`:

```powershell
$upload = Invoke-RestMethod -Method Post -Uri http://localhost:8000/upload/pdf -Form @{ file = Get-Item .\document.pdf }
$body = @{ query = "What is the main conclusion?"; pdf_id = $upload.pdf_id } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://localhost:8000/query -ContentType application/json -Body $body
```

All paths, models, provider choices, retrieval parameters, and thresholds are environment-driven; see `.env.example`. `experiment_config.json` records the reproducible baseline and ablation matrix.

## Docker

Copy `.env.example` to `.env`, provide credentials, build the index in the mounted `data` directory, then run:

```powershell
docker compose up --build
```
