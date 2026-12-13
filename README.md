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

- **Accounts and teams.** People sign up with an email and a password and create a workspace for their company, or
  join one through an invitation link. Each member has a role: *viewer* (reads and asks), *editor* (also adds and
  deletes documents) or *admin* (also manages members, invitations and the workspace). One person can belong to
  several workspaces and switch between them. Passwords are hashed with scrypt; sign-in tokens and invitation links
  are stored only as SHA-256 fingerprints.
- **Isolation.** All workspaces share one Qdrant collection, and every point carries a `workspace` field indexed as a
  Qdrant *tenant* key. Every search, listing, update and delete is filtered by the caller's workspace on the server,
  so one company can never see, find or change another's documents (tested in `tests/test_workspaces.py`).
- **Many kinds of data.** Upload PDF, Word, PowerPoint, Excel, CSV, TXT, Markdown or HTML files; paste text; or
  import a public web page or PDF by its address. Tables in Word and PowerPoint files and every spreadsheet row keep
  their column names ("Plan: Pro; Price: 49"), so a part of a table still says what each number means. Scanned PDFs
  are read page by page by a vision model.
- **Photos.** Upload photos (receipts, whiteboards, damaged parcels, labels). A vision model describes each one and
  writes down any text in it, and that description is indexed. When a photo is a source, the model sees the photo
  itself while answering. You can also attach a photo to a question ("is this damage covered by our warranty?").
- **Ask, in a conversation.** Answers stream in as they are written and cite their passages; click a citation to open
  it. Follow-up questions ("and for managers?") are rewritten with the conversation before searching, and each answer
  ends with up to three suggested next questions the documents can answer. If nothing is relevant enough, the answer
  is "not in your documents", and the language model is not asked to make one up.
- **Insights for admins.** How many questions were asked, how often the documents had the answer, the questions they
  could not answer (most asked first, with a button to add an answer), and the answers people marked as not helpful.
- **Ask in any language.** A question that isn't in English is translated for the search (one short model call;
  English questions skip it), its own wording is searched too, and the answer comes back in the asker's language,
  still citing the English documents. On the sample workspace, Hindi, French, Spanish and German questions went from
  0 of 4 found to 4 of 4 (`results/workspace/multilingual.json`).
- **A chat box for the company's website.** One line to paste:
  `<script src="https://your-server/ui/widget.js" data-key="prag_…" async></script>`. Visitors get the same cited,
  streamed answers and suggested questions. The key in that line is visible to anyone, so website keys can only ask
  (viewer role) and only work from the sites listed when the key was created; everything else is refused.
- **API keys per tool.** Besides the main admin key, admins create named keys limited to a role (a help-desk bot gets
  an ask-only key), see when each was last used, and revoke them one by one.
- **Library and Settings.** Browse every document and its indexed parts, see its version history, refresh an imported
  web page, delete it; manage members, invitation links and keys; delete the workspace.

The web app is light and airy, with glass panels, light that follows the cursor and an iridescent lens on the start
page; there is a dark theme too. It is plain HTML, CSS and JS with no build step, works on phones, and respects
reduced-motion settings. The benchmark results live in this README and `results/`, not in the product UI.

### How answers are made better

| Step | What it does |
|---|---|
| Contextual parts | each part is indexed together with its document's title, and the re-ranker sees the title too, so a part that never names its subject is still found by it |
| Follow-up rewriting | short or referring questions are rewritten into a standalone search using the last turns |
| Neighbouring parts | the model reads each matching part together with the parts just before and after it, so an answer that runs across a part boundary is not cut off |
| Citation check | citations that point at no source are removed; the model's own "not in the passages" reply counts as not found |
| Answer cache | the same first question in a workspace whose documents have not changed is answered instantly; any document change clears it |
| Feedback loop | thumbs up/down and "not answered" questions show admins which documents to add |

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
# open http://localhost:8765, click "Get started", create your account and workspace, then add documents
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

### Monitoring

- `GET /health/live`: the process answers. Use it for container and load-balancer checks; it touches nothing else.
- `GET /health/ready`: Qdrant can be reached. Returns 503 when it can't, so a balancer sends traffic elsewhere.
- `GET /metrics`: Prometheus text. It covers requests and durations per route (route templates such as
  `/v1/documents/{doc_id}`, never real ids), language-model calls per purpose with outcome, duration and tokens, key
  rotations after rate limits, answer-cache hits and misses, and answered vs not-found questions. No workspace or
  user data appears in labels. Each worker process reports its own numbers, labelled with `pid`.

### Running it for other people

Every setting is optional and read from the environment (see `.env.example` for the full list):

| Variable | Effect |
|---|---|
| `SIGNUP` | who can create workspaces: `open` (default), `token` (needs `SIGNUP_TOKEN`, the sign-up page asks for it), or `closed` (people join only by invitation) |
| `SIGNUP_RATE_PER_HOUR`, `LOGIN_RATE_PER_MIN` | new workspaces per client IP per hour (5), sign-in attempts per minute (10) |
| `ANSWER_RATE_PER_MIN`, `UPLOAD_RATE_PER_MIN` | per-client limits (defaults 30 and 20); over the limit returns 429 with `Retry-After` |
| `WORKSPACE_ANSWERS_PER_MIN`, `MAX_DOCUMENTS_PER_WORKSPACE` | per-tenant fairness: answers per workspace per minute (120) whoever asks, and documents per workspace (5000) |
| `METRICS_TOKEN` | if set, `GET /metrics` needs `Authorization: Bearer <token>` |
| `MAX_UPLOAD_MB` | largest accepted file (default 25) |
| `IMAGE_DESCRIPTIONS` | `off` keeps photos and scanned PDFs away from the vision model |
| `ANSWER_CACHE`, `QUESTION_LOG`, `QUESTION_LOG_DAYS` | answer cache on/off; keep questions for insights (default 90 days) or not at all |
| `WEB_CONCURRENCY`, `RATE_LIMIT_DB`, `TRUST_PROXY` | API worker processes; share rate limits between them; use the real client address behind a proxy |
| `WORKSPACES_DB`, `WORKSPACE_COLLECTION`, `FILES_DIR` | where accounts, workspaces, jobs and questions (SQLite), documents (Qdrant) and photos are stored |
| `IMPORT_USER_AGENT` | how the web-page importer identifies itself; some sites (Wikipedia) want contact details here |
| `CORS_ORIGINS` | allow other websites to call the API from a browser |
| `QDRANT_URL`, `DEVICE` | where Qdrant runs, CPU or GPU |

The web-page importer only fetches public addresses: http(s) on ports 80/443, every resolved IP must be public, each
redirect is checked again, and pages are capped at 8 MB. So a workspace cannot use the server to reach internal
systems such as Qdrant or a cloud metadata service.

Put a TLS reverse proxy (Caddy, nginx, a cloud load balancer) in front of port 8765 when it is exposed to the internet.

**Scaling on one machine.** Run several API processes (`WEB_CONCURRENCY=4`, about 1 GB of RAM each). They share
everything that matters: SQLite runs in WAL mode with busy timeouts, upload job status is stored in the database (any
process can report on any job, and a job a stopped process left unfinished is reported as interrupted), rate limits
are shared through `RATE_LIMIT_DB`, and several processes starting at once never recreate the Qdrant collection.
Each process keeps its own answer cache. Beyond one machine, run Qdrant as a cluster and move the SQLite data to a
server database.

## API

People use the web app; other tools use the API with a workspace key in the `X-API-Key` header (an admin creates it
in Settings). Signed-in web sessions send `Authorization: Bearer <token>` and `X-Workspace: <id>` instead.

```bash
curl -X POST http://127.0.0.1:8765/v1/documents -H "X-API-Key: $KEY" -F "files=@handbook.pdf" -F "files=@prices.xlsx"
curl -X POST http://127.0.0.1:8765/v1/ask -H "X-API-Key: $KEY" -H "Content-Type: application/json" \
     -d '{"question": "How long do refunds take?"}'
# → {"found": true, "answer": "Refunds are processed within 5 business days [1].", "sources": [...],
#    "follow_ups": ["What is the return window?", ...], "id": "q_..."}
curl -N -X POST http://127.0.0.1:8765/v1/ask/stream -H "X-API-Key: $KEY" -H "Content-Type: application/json" \
     -d '{"question": "and for express orders?", "history": [{"q": "How long do refunds take?", "a": "5 business days [1]."}]}'
# → event: sources … event: token … event: done … event: follow_ups
```

| Endpoint | Purpose |
|---|---|
| `POST /v1/auth/signup`, `/v1/auth/login`, `/v1/auth/logout` | accounts: sign up (with a new workspace, an invitation, or an existing key), sign in, sign out |
| `GET` / `PATCH` / `DELETE /v1/me` | your profile and workspaces, change name or password, delete your account |
| `GET /v1/workspace/members`, `PATCH` / `DELETE /v1/workspace/members/{id}` | members and roles |
| `GET` / `POST` / `DELETE /v1/workspace/invites`, `GET /v1/invites/{token}`, `POST /v1/invites/{token}/accept` | invitation links |
| `POST /v1/workspaces`, `GET` / `PATCH` / `DELETE /v1/workspace`, `POST /v1/workspace/key` | create, view, rename, delete a workspace; issue its API key |
| `POST /v1/documents` (multipart `files`), `/v1/documents/text`, `/v1/documents/url` | add files and photos, pasted text, a public web page or PDF; one background job each |
| `GET /v1/jobs/{id}` | progress: queued, running, done (with part count) or error |
| `GET /v1/documents`, `GET` / `DELETE /v1/documents/{id}`, `GET /v1/documents/{id}/image` | the library, one document with its parts and history, a stored photo, delete |
| `POST /v1/ask`, `POST /v1/ask/stream` | cited answer (optionally with `history` and an attached `image`), as JSON or server-sent events |
| `GET` / `POST /v1/workspace/keys`, `DELETE /v1/workspace/keys/{id}` | named API keys with a role (and, for the website widget, the allowed sites) |
| `POST /v1/documents/{id}/refresh` | fetch an imported web page again; unchanged pages are not re-indexed |
| `GET /v1/widget` | what the website chat widget shows in its header |
| `POST /v1/answers/{id}/feedback` | mark an answer helpful or not, with an optional comment |
| `GET /v1/insights?days=30` | admins: questions, answer rate, unanswered questions, unhelpful answers |
| `GET /v1/search?q=…` | the ranked passages only |
| `GET /health`, `GET /config` | status, and what the web app needs |

The MS MARCO benchmark endpoints (`/search`, `/answer`, `/passages`, `/dashboard`) stay available for the evaluation
scripts when those indexes are built. Interactive docs are at `/docs`.

## Architecture

```
UPLOAD   file → text (pypdf, python-docx, python-pptx, openpyxl, HTML parser; scans and photos → vision model)
         → sentence-aware chunks (~180 words, 40-word overlap), each encoded with its document title
         → bge-small-en-v1.5 (dense, 384-d) + BM25 (sparse) → Qdrant point per chunk, ID = UUID5(doc_id#chunk)
         → payload: workspace (tenant index), title, part, topic → change log
         → a new version overwrites its chunks and deletes leftover ones; cached answers for the workspace expire

QUERY    question (+ last turns → standalone question; + attached photo → its description)
         → answer cache hit? → done
         → dense + BM25 encodings → ONE Qdrant call: dense top-50 ∥ BM25 top-50, both pre-filtered to the workspace
         → weighted reciprocal rank fusion → cross-encoder (title + part) re-ranks the top 10 (CPU) / 30 (GPU)
         → best score below threshold? → "not found", the LLM is not called
         → otherwise top 5, each with its neighbouring parts (and photos) → LLM answer streamed back, citing [n]
         → citations checked → up to 3 suggested follow-up questions → question logged for insights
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
                changelog · tags · cache · metrics · dashboard · db (SQLite, WAL)
                llm (Groq: text, photos, streaming, key rotation) · answer (grounded answers, follow-ups)
                images (photos, scanned PDFs) · insights (question log, feedback)
                accounts (people, sessions, roles, invitations) · workspaces (registry, keys, documents)
                fetch (safe web-page import)
api/            main (start-up, benchmark endpoints) · v1 (the workspace API) · people (accounts and teams)
                security (signup, shared rate limits) · jobs (background uploads, status in SQLite)
web/            index.html · style.css · app.js (start page, accounts, Ask, Library, Insights, Settings, Account)
                widget.js (the website chat box: one script tag, shadow DOM, no dependencies)
scripts/        index building, every evaluation and experiment above
tests/          offline tests: accounts, workspaces and isolation, photos, file formats, conversation and streaming,
                insights, scaling, URL safety, API, rate limits, chunking, fusion, metrics
eval/           frozen question sets (tuning, test, RAGAS, latency, unanswerable)
results/        every measurement (CSV / JSON, stamped)
```

## Tech stack (free and open source)

Python 3.13 · Qdrant 1.19 · `BAAI/bge-small-en-v1.5` · BM25 (FastEmbed) · `cross-encoder/ms-marco-MiniLM-L-6-v2` and
`BAAI/bge-reranker-base` · FastAPI · pypdf · python-docx · RAGAS with Groq-hosted judges · Docker · GitHub Actions.

## Team

Prakhar Agnihotri · Ayush Soni · Anantam Singh · Mohit Sharma
