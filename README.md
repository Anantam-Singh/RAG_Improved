# RAG_Improved: PrecisionRAG

**Ask your documents. Get answers you can check.**

PrecisionRAG is a retrieval-augmented question-answering app. You upload PDFs, Word files, web pages or notes, then ask
questions. Answers cite the passages they come from. When nothing in your documents answers the question, the app says
so and does not make an answer up.

Under the hood it does hybrid search in **Qdrant** (dense vectors plus BM25), fuses the two result lists, re-ranks with
a cross-encoder, and has a tuned "no relevant passage" check. Every design choice was measured on **MS MARCO** before it
was kept.

> **Rule for this project: no component is assumed to help, it is measured.** Every number below comes from a file in
> `results/`. Settings are chosen on 1,000 tuning questions and reported once on a separate set of 1,000 test questions.

## What you can do with it

- **Ask:** a question box with cited answers. Click a citation to jump to its source. The sources first appear in
  first-pass order, then visibly move into the order the re-ranker chose. You can search your own documents or
  everything.
- **Library:** drag in PDF, DOCX, TXT, Markdown or HTML files. Each one is parsed, split into overlapping parts of
  about 180 words, embedded and indexed in the background. Uploading the same file name again creates a new version:
  older parts are replaced and never returned again. You can browse what was indexed, see the version history, and
  delete documents.
- **Search lab:** compare dense, BM25, hybrid and hybrid + re-ranker side by side, with filters (topic, source type,
  corpus, question type, website) and timings for each stage.
- **Live updates:** edit a document and watch the answer change, with a word-level diff and version history.
- **Benchmarks:** every measurement behind the design (quality, latency, scale, ablations, failure analysis), read
  live from `results/`.

The web app has a light and a dark glass theme. It is plain HTML, CSS and JS with no build step, works on phones, and
respects reduced-motion settings.

## Results

Two deployments share one codebase: **100k passages on a CPU** and **500k passages on a laptop GPU** (RTX 3050 6 GB).
"Phase 2" means hybrid search followed by the cross-encoder re-ranker, which is what the app serves.

| Measure (1,000 held-out test questions unless noted) | 100k · CPU | 500k · GPU |
|---|---|---|
| Re-ranker | MiniLM-L-6, top 10 | **bge-reranker-base, top 30** |
| MRR@10, dense baseline → Phase 2 | 0.533 → **0.581** | 0.452 → **0.539** |
| Gain over dense (paired bootstrap, 95% CI) | +0.048 (+0.027 … +0.069) | **+0.087 (+0.066 … +0.108)** |
| p95 latency, 100 consecutive queries | 140 ms | 137 ms |
| Unanswerable questions caught ("not found") | 44.4% of 142 | 43.0% of 142 |
| Answerable questions wrongly refused | 4.2% of 1,000 | 4.8% of 1,000 |
| RAGAS context precision / recall (50 questions)* | 0.809 / 0.900 | 0.820 / 0.857 |

\*RAGAS at 500k was measured with the earlier MiniLM re-ranker (MRR 0.513). The re-ranker upgrade is measured with the
label metrics above.

**What changed in version 1.0, and what was rejected (all decided on tuning questions):**

| Change | Result | Kept? |
|---|---|---|
| bge-reranker-base on the GPU, reading the top 30 | 500k MRR@10 0.513 → 0.539 on test; p95 stays under 300 ms | ✅ |
| bge-reranker-base on the CPU | ~680 ms for 10 passages, over the latency budget | ❌ (CPU keeps MiniLM) |
| Larger re-rankers (bge-v2-m3, gte-modernbert, MiniLM-L-12, mxbai-xsmall) | no better than bge-base, or slower | ❌ |
| Blending re-ranker and first-pass scores | at most +0.001 | ❌ |
| Topic boost instead of a topic filter | never helped | ❌ |
| "No relevant passage" threshold on the re-ranker score | catches 43–44% of unanswerable questions, refuses ≤5% of answerable ones | ✅ |
| int8 scalar quantisation (500k) | Qdrant memory 2,038 → 1,438 MB (−29%); Phase 2 MRR 0.539 → 0.537, CI includes 0 | ✅ (optional, `qdrant.quantization`) |

## Run it

### With Docker (any OS)

```bash
cp .env.example .env        # set PRECISIONRAG_API_KEY, and GROQ_API_KEY for AI answers
docker compose up -d --build
# open http://localhost:8765, go to Library, drop in your documents
```

This starts Qdrant and the app. Models (about 300 MB) are downloaded on the first start and cached in a volume. A fresh
install starts with an empty library. To try it straight away, click **add 5 sample company policies**.

### Without Docker (Windows, as used for every measurement)

```bash
uv venv .venv --python 3.13
uv pip install --python .venv\Scripts\python.exe -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match
copy .env.example .env
set QDRANT_BIN=C:\path\to\qdrant.exe & start_qdrant.bat      # Qdrant v1.19.1 binary
.venv\Scripts\python -m uvicorn api.main:app --host 127.0.0.1 --port 8765
```

To rebuild the MS MARCO benchmark indexes: `python -m scripts.make_eval_sets`, then
`python -m scripts.build_index --size 100000` (and `--size 500000 --collection msmarco_500k`).

> **Windows tip:** use `http://127.0.0.1`, not `localhost`. On Windows `localhost` tries IPv6 first, which added about
> 2 seconds to every database call.

### Running it for other people

Every setting is optional and read from the environment (see `.env.example`):

| Variable | Effect |
|---|---|
| `PRECISIONRAG_API_KEY` | uploads, edits and deletes need the `X-API-Key` header (the Library page has an unlock box) |
| `PRECISIONRAG_READ_KEY=1` | search and answers need the key too |
| `ANSWER_RATE_PER_MIN`, `UPLOAD_RATE_PER_MIN` | per-client limits (defaults 30 and 20); over the limit returns 429 with `Retry-After` |
| `MAX_UPLOAD_MB` | largest accepted file (default 25) |
| `CORS_ORIGINS` | allow other websites to call the API from a browser |
| `QDRANT_URL`, `DEVICE`, `QDRANT_COLLECTION` | where Qdrant runs, CPU or GPU, which collection to serve |

Put a TLS reverse proxy (Caddy, nginx, a cloud load balancer) in front of port 8765 when it is exposed to the internet.
The app keeps search state in Qdrant and a small change log in `data/`. Rate limits are per process, so use a shared
store if you run several app replicas.

## API

| Endpoint | Purpose |
|---|---|
| `GET /answer?q=…&corpus=internal` | cited answer from the top 5 passages, or `abstained: true` when nothing relevant is found |
| `GET /search?q=…&mode=hybrid_rerank` | ranked passages with scores, first-pass ranks and stage timings |
| `POST /documents` (multipart `files`) | upload one or more files; returns a background job per file |
| `GET /jobs/{id}` | progress of an upload: queued, running, done (with part count) or error |
| `GET /documents`, `GET /documents/{id}`, `DELETE /documents/{id}` | your library, one document with its parts and history, delete |
| `POST /passages`, `GET /changes` | short passages and the change log |
| `GET /health`, `GET /config`, `GET /dashboard` | status, what the web app needs, every measured number |

Interactive docs are at `/docs`.

## Architecture

```
UPLOAD   file → text (pypdf / python-docx / HTML parser) → sentence-aware chunks (~180 words, 40-word overlap)
         → bge-small-en-v1.5 (dense, 384-d) + BM25 (sparse) → Qdrant point per chunk, ID = UUID5(doc_id#chunk)
         → topic + source tags → change log; a new version overwrites its chunks and deletes leftover ones

QUERY    question → dense + BM25 encodings → ONE Qdrant call: dense top-50 ∥ BM25 top-50, same pre-filter in both
         → weighted reciprocal rank fusion → cross-encoder re-ranks the top 10 (CPU) / 30 (GPU)
         → best score below threshold? → "not found", the LLM is not called
         → otherwise top 5 → LLM answer that may only use those passages, citing them as [n]
```

## Reproduce every number

| What | Command | Output |
|---|---|---|
| Label-based ablation (1,000 test questions) | `python -m scripts.eval_ir --modes dense bm25 hybrid dense_rerank hybrid_rerank --split test` | `results/ir/` |
| Re-ranker comparison and score blending | `python -m scripts.exp_rank_signals cache/score/sweep` | `results/experiments/rank_signals_*` |
| "Not found" threshold | `python -m scripts.eval_abstain` | `results/abstain/` |
| int8 quantisation | `python -m scripts.quantize apply`, `ram`, then `eval_ir --tag int8` | `results/scale/`, `results/ir/*int8*` |
| RAGAS (Phase 1 vs Phase 2) | `python -m scripts.eval_ragas --modes dense hybrid_rerank --judge official` | `results/ragas/` |
| Latency, 100 consecutive queries | start the API, then `python -m scripts.bench_latency --filtered` | `results/latency/` |
| Live upsert / delete demo | start the API, then `python -m scripts.demo_updates` | `results/updates_demo.json` |
| Fusion tuning, failure analysis, topics | `scripts.tune_fusion`, `scripts.analyze_failures`, `scripts.eval_topics` | `results/tuning/`, `analysis/`, `tags/` |
| Benchmark report | `python -m scripts.make_report` | Markdown report with charts |
| Tests | `python -m pytest -q` (also run by CI on every push) | — |

Every result file is stamped with the time, git commit, config fingerprint, profile and hardware.

## Project layout

```
precisionrag/   config · data · documents (parse + chunk) · encoders · store (Qdrant) · fusion · rerank
                retriever (all modes, timed, "not found" check) · updates (versions, multi-chunk documents)
                changelog · tags · cache · metrics · answer (Groq, key rotation) · dashboard
api/            main (FastAPI) · security (API key, rate limits) · jobs (background ingestion)
web/            index.html · style.css · app.js (search lab, benchmarks, live updates) · product.js (Ask, Library)
scripts/        index building, every evaluation and experiment above
tests/          offline tests: API, uploads, auth, rate limits, chunking, fusion, metrics, updates
eval/           frozen question sets (tuning, test, RAGAS, latency, unanswerable)
results/        every measurement (CSV / JSON, stamped)
```

## Tech stack (free and open source)

Python 3.13 · Qdrant 1.19 · `BAAI/bge-small-en-v1.5` · BM25 (FastEmbed) · `cross-encoder/ms-marco-MiniLM-L-6-v2` and
`BAAI/bge-reranker-base` · FastAPI · pypdf · python-docx · RAGAS with Groq-hosted judges · Docker · GitHub Actions.

## Team

Prakhar Agnihotri · Ayush Soni · Anantam Singh · Mohit Sharma
