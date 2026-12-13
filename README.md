# RAG_Improved: PrecisionRAG

**Ask your documents. Get answers you can check.**

PrecisionRAG is a retrieval-augmented question-answering service for companies. Each company creates its own
**workspace**, adds its data (files, pasted text or public web pages), and its team asks questions in plain language.
Answers cite the passages they come from. When nothing in the workspace answers the question, it says so and does not
make an answer up.

Under the hood it does hybrid search in **Qdrant** (dense vectors plus BM25), fuses the two result lists, re-ranks with
a cross-encoder, and has a tuned "no relevant passage" check. Every design choice was measured on **MS MARCO** before it
was kept.

> **Rule for this project: no component is assumed to help, it is measured.** Every number below comes from a file in
> `results/`. Settings are chosen on 1,000 tuning questions and reported once on a separate set of 1,000 test questions.

## What a company gets

- **Its own workspace.** Create one from the start page with just a name; you get a key (`prag_…`) that opens it in
  any browser and works with the API. The server stores only a SHA-256 fingerprint of the key. A new key can be issued
  at any time, and the old one stops working at once.
- **Isolation.** All workspaces share one Qdrant collection, and every point carries a `workspace` field indexed as a
  Qdrant *tenant* key. Every search, listing, update and delete is filtered by the caller's workspace on the server,
  so one company can never see, find or change another's documents (tested in `tests/test_workspaces.py`).
- **Three ways to add data.** Upload PDF, DOCX, TXT, Markdown or HTML files (drag and drop, several at once); paste
  text; or import a public web page, text file or PDF by its address. Each document is split into overlapping parts of
  about 180 words and indexed in the background. Adding a document with the same name (or the same address) again
  replaces the old version, so outdated text is never quoted.
- **Ask.** A chat with cited answers. Click a citation to open the exact passage. Only the passages the answer cites
  are listed; the others searched are one click away. If nothing is relevant enough, the answer is "not in your
  documents" and the language model is not called at all.
- **Library and Settings.** Browse every document and the parts that were indexed, see its version history, delete
  it; rename the workspace, rotate its key, copy ready-made API calls, or delete the whole workspace.

The web app is light and airy, with glass panels, light that follows the cursor and an iridescent lens on the start
page; there is a dark theme too. It is plain HTML, CSS and JS with no build step, works on phones, and respects
reduced-motion settings. The benchmark results live in this README and `results/`, not in the product UI.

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
# open http://localhost:8765, click "Create workspace", then add documents in the Library
```

This starts Qdrant and the app. Models (about 300 MB) are downloaded on the first start and cached in a volume. A fresh
install has no workspaces. Create one, then click **try 5 sample company policies** in its empty Library to try it
straight away.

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
| `SIGNUP` | who can create workspaces: `open` (default), `token` (needs `SIGNUP_TOKEN` in the `X-Signup-Token` header, the start page asks for it), or `closed` |
| `SIGNUP_RATE_PER_HOUR` | new workspaces per client IP per hour (default 5) |
| `ANSWER_RATE_PER_MIN`, `UPLOAD_RATE_PER_MIN` | per-client limits (defaults 30 and 20); over the limit returns 429 with `Retry-After` |
| `MAX_UPLOAD_MB` | largest accepted file (default 25) |
| `WORKSPACES_DB`, `WORKSPACE_COLLECTION` | where workspaces and keys are stored (SQLite, default `data/workspaces.sqlite`), and the Qdrant collection for their documents |
| `IMPORT_USER_AGENT` | how the web-page importer identifies itself; some sites (Wikipedia) want contact details here |
| `CORS_ORIGINS` | allow other websites to call the API from a browser |
| `QDRANT_URL`, `DEVICE` | where Qdrant runs, CPU or GPU |
| `PRECISIONRAG_API_KEY`, `PRECISIONRAG_READ_KEY` | protect the MS MARCO benchmark endpoints |

The web-page importer only fetches public addresses: http(s) on ports 80/443, every resolved IP must be public, each
redirect is checked again, and pages are capped at 8 MB. So a workspace cannot use the server to reach internal
systems such as Qdrant or a cloud metadata service.

Put a TLS reverse proxy (Caddy, nginx, a cloud load balancer) in front of port 8765 when it is exposed to the internet.
Documents live in Qdrant; workspaces, key fingerprints and the change log live in `data/` (a Docker volume). Rate
limits are per process, so use a shared store if you run several app replicas.

## API

Create a workspace, then send its key in the `X-API-Key` header:

```bash
curl -X POST http://127.0.0.1:8765/v1/workspaces -H "Content-Type: application/json" -d '{"name": "Northwind Travel"}'
# → {"workspace": {...}, "api_key": "prag_..."}   (shown once)
curl -X POST http://127.0.0.1:8765/v1/documents -H "X-API-Key: $KEY" -F "files=@handbook.pdf"
curl -X POST http://127.0.0.1:8765/v1/ask -H "X-API-Key: $KEY" -H "Content-Type: application/json" \
     -d '{"question": "How long do refunds take?"}'
# → {"found": true, "answer": "Refunds are processed within 5 business days [1].", "sources": [...]}
```

| Endpoint | Purpose |
|---|---|
| `POST /v1/workspaces` | create a workspace; returns its key once |
| `GET` / `PATCH` / `DELETE /v1/workspace` | details and counts, rename, delete with all its documents |
| `POST /v1/workspace/key` | issue a new key; the old one stops working |
| `POST /v1/documents` (multipart `files`) | upload files; one background job per file |
| `POST /v1/documents/text`, `POST /v1/documents/url` | add pasted text, import a public web page or PDF |
| `GET /v1/jobs/{id}` | progress: queued, running, done (with part count) or error |
| `GET /v1/documents`, `GET` / `DELETE /v1/documents/{id}` | the library, one document with its parts and history, delete |
| `POST /v1/ask` | cited answer from the workspace, or `found: false` without calling the LLM |
| `GET /v1/search?q=…` | the ranked passages only |
| `GET /health`, `GET /config` | status, and what the web app needs |

The MS MARCO benchmark endpoints (`/search`, `/answer`, `/passages`, `/dashboard`) stay available for the evaluation
scripts when those indexes are built. Interactive docs are at `/docs`.

## Architecture

```
UPLOAD   file → text (pypdf / python-docx / HTML parser) → sentence-aware chunks (~180 words, 40-word overlap)
         → bge-small-en-v1.5 (dense, 384-d) + BM25 (sparse) → Qdrant point per chunk, ID = UUID5(doc_id#chunk)
         → payload: workspace (tenant index), title, part, topic → change log
         → a new version overwrites its chunks and deletes leftover ones

QUERY    question → dense + BM25 encodings → ONE Qdrant call: dense top-50 ∥ BM25 top-50, both pre-filtered to the
         caller's workspace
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
                workspaces (registry, hashed keys, per-workspace documents) · fetch (safe web-page import)
api/            main (start-up, benchmark endpoints) · v1 (the workspace API) · security (signup, rate limits) · jobs
web/            index.html · style.css · app.js (start page, sign-up, Ask, Library, Settings)
scripts/        index building, every evaluation and experiment above
tests/          offline tests: workspaces and isolation, URL safety, API, rate limits, chunking, fusion, metrics
eval/           frozen question sets (tuning, test, RAGAS, latency, unanswerable)
results/        every measurement (CSV / JSON, stamped)
```

## Tech stack (free and open source)

Python 3.13 · Qdrant 1.19 · `BAAI/bge-small-en-v1.5` · BM25 (FastEmbed) · `cross-encoder/ms-marco-MiniLM-L-6-v2` and
`BAAI/bge-reranker-base` · FastAPI · pypdf · python-docx · RAGAS with Groq-hosted judges · Docker · GitHub Actions.

## Team

Prakhar Agnihotri · Ayush Soni · Anantam Singh · Mohit Sharma
