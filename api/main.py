"""PrecisionRAG HTTP API. Models load once at start-up.

    python -m uvicorn api.main:app --host 127.0.0.1 --port 8765
    web app: http://127.0.0.1:8765/   ·   API docs: http://127.0.0.1:8765/docs

Two parts:
  * /v1/…  the product: company workspaces, their documents and cited answers (api/v1.py)
  * /search, /answer, /passages, /dashboard … the MS MARCO benchmark indexes, used by the evaluation scripts
Production settings (all optional) are read from the environment — see api/security.py and .env.example.
"""
from __future__ import annotations

import hmac
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from api import people, v1
from api.jobs import Jobs
from api.security import answer_limit, require_read_key, require_write_key, signup_mode
from precisionrag import changelog, telemetry
from precisionrag.cache import ResultCache
from precisionrag.config import get_settings
from precisionrag.documents import ALLOWED
from precisionrag.rerank import reranker_name
from precisionrag.retriever import MODES, Retriever
from precisionrag.store import Store
from precisionrag.updates import Updater, index_version
from precisionrag.images import IMAGE_EXT, ImageStore, descriptions_enabled
from precisionrag.workspaces import Registry, WorkspaceDocs

state: dict = {}
INDEXES = {"100k": None, "500k": "msmarco_500k"}   # None = the main collection from config.yaml / QDRANT_COLLECTION
VERSION = "1.0.0"

# Fictional company documents for the live-update demo ("Acme Retail" is made up). Clearly tagged corpus=internal.
DEMO_DOCS = [
    ("acme-refund-policy", "Acme Retail refund policy: customers can return any item within 30 days of delivery for "
     "a full refund to the original payment method. Refunds are processed within 5 business days after the "
     "returned item arrives at our warehouse."),
    ("acme-shipping-policy", "Acme Retail shipping policy: standard shipping takes 3 to 5 business days and is free "
     "on orders over $50. Express shipping takes 1 to 2 business days and costs $15."),
    ("acme-warranty-policy", "Acme Retail warranty: all electronics come with a 1-year limited warranty that covers "
     "manufacturing defects. Accidental damage and water damage are not covered."),
    ("acme-remote-work-policy", "Acme Retail HR policy: employees may work remotely 2 days per week with manager "
     "approval. Remote days must be logged in the HR portal one week in advance."),
    ("acme-leave-policy", "Acme Retail HR policy: full-time employees receive 20 days of paid annual leave per year. "
     "Unused leave of up to 5 days can be carried over to the next year."),
]
DEMO_SOURCE = "acme-policies.internal"


class PassageIn(BaseModel):
    text: str = Field(..., min_length=1)
    doc_id: str | None = Field(None, description="same doc_id = new version of that document")
    source: str = "manual"
    category: str = "description"
    corpus: str = Field("internal", description="'internal' for company documents, 'web' for public pages")


@asynccontextmanager
async def lifespan(app: FastAPI):
    s = get_settings()
    devices = (s.raw.get("serving") or {}).get("devices", {})
    dev = lambda k: devices.get(k) if devices.get(k) in ("cpu", "cuda") and (devices.get(k) == "cpu" or s.device == "cuda") else None
    # company workspaces: one shared collection, created empty on the first start
    docs_store = Store(os.getenv("WORKSPACE_COLLECTION") or s["qdrant"].get("workspace_collection", "workspace_docs"))
    if docs_store.ensure():
        print(f"created collection '{docs_store.collection}' for workspaces")
    else:
        from precisionrag.store import ensure_payload_indexes
        ensure_payload_indexes(docs_store.client, docs_store.collection)
    docs_retriever = Retriever(docs_store, device=dev("docs"))
    docs_retriever.warmup()
    registry = Registry()
    jobs = Jobs(path=os.getenv("JOBS_DB") or registry.path)      # job status shared by every API process
    from precisionrag.insights import QuestionLog
    v1.STATE.update(registry=registry, docs=WorkspaceDocs(docs_store), retriever=docs_retriever, jobs=jobs,
                    images=ImageStore(), questions=QuestionLog(os.getenv("QUESTIONS_DB") or registry.path))
    # MS MARCO benchmark indexes, only if they have been built (scripts/build_index.py)
    state["retrievers"] = {}
    for name, coll in INDEXES.items():
        st = Store(coll)
        if st.exists() and st.count() > 0:
            state["retrievers"][name] = Retriever(st, device=dev(name))
            state["retrievers"][name].warmup()
    if "100k" in state["retrievers"]:
        state["updater"] = Updater(state["retrievers"]["100k"].store)
    state["cache"] = ResultCache()
    state["jobs"] = jobs
    if state["retrievers"]:
        from precisionrag.dashboard import dashboard
        dashboard()   # pre-compute before serving, so it never competes with a request for the CPU
    yield
    state.clear()
    v1.STATE.clear()


app = FastAPI(title="PrecisionRAG", version=VERSION, lifespan=lifespan,
              description="Answers from your company's own documents, with citations. Create a workspace with "
                          "POST /v1/workspaces, then send its key in the X-API-Key header.")
# compress JSON, HTML, CSS and JS (streamed answers, text/event-stream, are never buffered for compression)
app.add_middleware(GZipMiddleware, minimum_size=1024, compresslevel=5)
app.include_router(v1.router)
app.include_router(people.router)

if origins := [o.strip() for o in os.getenv("CORS_ORIGINS", "").split(",") if o.strip()]:
    app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["*"], allow_headers=["*"])


def retriever(index: str = "100k") -> Retriever:
    r = state.get("retrievers", {}).get(index)
    if r is None:
        raise HTTPException(400, f"benchmark index '{index}' is not available (built: {sorted(state.get('retrievers', {}))})")
    return r


def updater() -> Updater:
    if "updater" not in state:
        raise HTTPException(400, "the 100k benchmark index is not built")
    return state["updater"]


WEB = Path(__file__).resolve().parents[1] / "web"
app.mount("/ui", StaticFiles(directory=WEB, html=True), name="ui")


# The website chat widget (web/widget.js) runs on customers' own sites and calls only these paths, with a viewer
# key limited to those sites (checked in api/v1.caller). No cookies are used, so echoing the origin is safe.
WIDGET_PATHS = ("/v1/ask", "/v1/answers/", "/v1/widget")


@app.middleware("http")
async def widget_cors(request, call_next):
    origin = request.headers.get("origin")
    if not origin or not request.url.path.startswith(WIDGET_PATHS):
        return await call_next(request)
    cors = {"Access-Control-Allow-Origin": origin, "Vary": "Origin", "Access-Control-Max-Age": "600",
            "Access-Control-Allow-Headers": "Content-Type, X-API-Key", "Access-Control-Allow-Methods": "GET, POST"}
    if request.method == "OPTIONS":
        from fastapi.responses import Response as Plain
        return Plain(status_code=204, headers=cors)
    response = await call_next(request)
    for k, v in cors.items():
        response.headers.setdefault(k, v)
    return response


@app.middleware("http")
async def measure(request, call_next):
    """Request counts and durations per route template (e.g. /v1/documents/{doc_id}), for GET /metrics."""
    t = time.perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        route = request.scope.get("route")
        path = getattr(route, "path", None) or ("/ui" if request.url.path.startswith("/ui") else "other")
        telemetry.inc("prag_http_requests_total", route=path, method=request.method, status=f"{status // 100}xx")
        telemetry.observe("prag_http_request_seconds", time.perf_counter() - t, route=path)


@app.middleware("http")
async def headers(request, call_next):
    response = await call_next(request)
    if request.url.path.startswith("/ui"):
        response.headers["Cache-Control"] = "no-cache"   # browsers re-check, so an edited page is never stale
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("Referrer-Policy", "same-origin")
    return response


@app.get("/", include_in_schema=False)
def home():
    return RedirectResponse("/ui/")


@app.get("/dashboard")
def dashboard_data():
    """Every measured number for the web dashboard, read from results/."""
    from precisionrag.dashboard import dashboard
    return dashboard()


@app.get("/health/live", include_in_schema=False)
def live():
    """Liveness for load balancers and orchestrators: the process answers. No database or Qdrant call."""
    return {"status": "ok"}


@app.get("/health/ready", include_in_schema=False)
def ready():
    """Readiness: Qdrant reachable and the workspace store loaded. 503 otherwise, so traffic goes elsewhere."""
    from fastapi.responses import JSONResponse
    docs = v1.STATE.get("docs")
    try:
        docs.store.client.get_collections()
        return {"status": "ready"}
    except Exception as e:
        return JSONResponse({"status": "not ready", "reason": type(e).__name__}, status_code=503)


@app.get("/metrics", include_in_schema=False)
def metrics(authorization: str | None = Header(None)):
    """Prometheus metrics. If METRICS_TOKEN is set, send it as `Authorization: Bearer <token>`."""
    from fastapi.responses import PlainTextResponse
    token = os.getenv("METRICS_TOKEN")
    if token and not hmac.compare_digest((authorization or "").encode(), f"Bearer {token}".encode()):
        raise HTTPException(401, "metrics need the METRICS_TOKEN")
    return PlainTextResponse(telemetry.render(), media_type="text/plain; version=0.0.4")


@app.get("/health")
def health():
    s = get_settings()
    docs = v1.STATE.get("docs")
    return {"status": "ok", "version": VERSION, "workspaces": v1.STATE["registry"].count() if v1.STATE else None,
            "workspace_collection": docs.store.collection if docs else None,
            "benchmark_indexes": {k: v.store.count() for k, v in state.get("retrievers", {}).items()},
            "serving": {k: {"device": v.device, "profile": v.profile_name, "rerank_depth": v.profile["rerank_depth"],
                            "reranker": reranker_name(v.device), "abstain_below": v.profile.get("abstain_below")}
                        for k, v in state.get("retrievers", {}).items()},
            "profile": s.profile_name, "device": s.device, "config_fingerprint": s.fingerprint,
            "index_version": index_version(), "cache": state["cache"].stats() if "cache" in state else None}


@app.get("/config")
def public_config():
    """What the web app needs to know before the first request."""
    from precisionrag.answer import available_keys
    return {"version": VERSION, "signup": signup_mode(), "answers": bool(available_keys()),
            "max_upload_mb": round(v1.max_upload_bytes() / 2**20, 1), "allowed_types": sorted(v1.ACCEPTED),
            "document_types": sorted(ALLOWED), "photo_types": sorted(IMAGE_EXT), "password_reset": __import__("precisionrag.mail", fromlist=["enabled"]).enabled(),
            "photo_descriptions": descriptions_enabled() and bool(available_keys())}


@app.get("/meta", dependencies=[Depends(require_read_key)])
def meta(index: str = "100k"):
    """Filter values for the UI (from Qdrant's facet counts on indexed metadata)."""
    store = retriever(index).store
    out = {}
    for key, limit in (("category", 20), ("source", 30), ("topic", 30), ("source_type", 20), ("corpus", 5)):
        try:
            f = store.client.facet(store.collection, key=key, limit=limit)
            out[key] = [{"value": h.value, "count": h.count} for h in f.hits]
        except Exception:     # a collection without that tag yet
            out[key] = []
    return out


def _topics(topic: str | None):
    if not topic:
        return None
    parts = [t.strip() for t in topic.split(",") if t.strip()]
    return parts if len(parts) > 1 else parts[0]


@app.get("/search", dependencies=[Depends(require_read_key)])
def search(q: str = Query(..., min_length=1, max_length=2000), mode: str = "hybrid_rerank",
           k: int = Query(5, ge=1, le=50), category: str | None = None, source: str | None = None,
           topic: str | None = Query(None, description="one topic, or several separated by commas (= any of them)"),
           source_type: str | None = None, corpus: str | None = None,
           auto_topic: int = Query(0, ge=0, le=3, description="search only the question's N most likely topics"),
           index: str = "100k", no_cache: bool = False):
    if mode not in MODES:
        raise HTTPException(400, f"mode must be one of {MODES}")
    r = retriever(index)
    cache: ResultCache = state["cache"]
    key = cache.key(q, mode, k, category or None, source or None, index_version(), topic or None, source_type or None,
                    corpus or None, auto_topic, index)
    if not no_cache and (hit := cache.get(key)) is not None:
        return {**hit, "cached": True}
    res = r.search(q, mode=mode, k=k, category=category or None, source=source or None, topic=_topics(topic),
                   source_type=source_type or None, corpus=corpus or None, auto_topic=auto_topic).to_dict()
    res["index"] = index
    if not no_cache:
        cache.put(key, res)
    return {**res, "cached": False}


@app.get("/answer", dependencies=[Depends(require_read_key), Depends(answer_limit)])
def answer(q: str = Query(..., min_length=1, max_length=2000), mode: str = "hybrid_rerank",
           category: str | None = None, source: str | None = None, topic: str | None = None,
           source_type: str | None = None, corpus: str | None = None, auto_topic: int = 0, index: str = "100k"):
    """Search, then let an LLM answer ONLY from the top-5 passages, with [n] citations.

    If Phase 2 finds no relevant passage (best reranker score below the tuned threshold), the LLM is not called:
    the answer says so, instead of being written from passages that do not contain it."""
    from precisionrag.answer import NO_PASSAGE, grounded_answer
    res = search(q=q, mode=mode, k=5, category=category, source=source, topic=topic, source_type=source_type,
                 corpus=corpus, auto_topic=auto_topic, index=index, no_cache=True)
    if (res.get("params") or {}).get("answerable") is False:
        return {"answer": NO_PASSAGE, "abstained": True, "search": res}
    return {**grounded_answer(q, [h["text"] for h in res["hits"]]), "abstained": False, "search": res}


# ---------------------------------------------------------------------------------------------- single passages
@app.post("/passages", dependencies=[Depends(require_write_key)])
def upsert_passage(p: PassageIn):
    """Insert a new document, or a new version of an existing doc_id. No index rebuild."""
    try:
        return updater().upsert(p.text, doc_id=p.doc_id, source=p.source, category=p.category, corpus=p.corpus)
    except ValueError as e:          # empty text after cleaning
        raise HTTPException(400, str(e))


@app.get("/passages/{doc_id}", dependencies=[Depends(require_read_key)])
def get_passage(doc_id: str):
    doc = updater().get(doc_id)
    if not doc:
        raise HTTPException(404, f"{doc_id} not found")
    return doc


@app.get("/passages/{doc_id}/history", dependencies=[Depends(require_read_key)])
def passage_history(doc_id: str):
    """Every version of a document (Qdrant itself only keeps the latest)."""
    return {"doc_id": doc_id, "versions": changelog.history(retriever().store.collection, doc_id)}


@app.get("/changes", dependencies=[Depends(require_read_key)])
def changes(limit: int = Query(30, ge=1, le=200)):
    """The most recent inserts / updates / deletes."""
    return {"changes": changelog.recent(retriever().store.collection, limit)}


@app.delete("/passages/{doc_id}", dependencies=[Depends(require_write_key)])
def delete_passage(doc_id: str):
    res = updater().delete(doc_id)
    if res["status"] == "not_found":
        raise HTTPException(404, f"{doc_id} not found")
    return res


@app.post("/demo/company-docs", dependencies=[Depends(require_write_key)])
def load_demo_docs():
    """Loads 5 fictional 'Acme Retail' policy documents (corpus=internal) for the live-update demo."""
    up = updater()
    return {"loaded": [up.upsert(text, doc_id=d, source=DEMO_SOURCE, category="description", corpus="internal")
                       for d, text in DEMO_DOCS]}


@app.delete("/demo/company-docs", dependencies=[Depends(require_write_key)])
def remove_demo_docs():
    """Removes the demo documents again (run this before re-running any evaluation)."""
    up = updater()
    return {"removed": [up.delete(d) for d, _ in DEMO_DOCS]}
