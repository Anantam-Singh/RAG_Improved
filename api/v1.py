"""The product API: company workspaces, their documents, and questions answered from them.

Every endpoint except creating a workspace needs the workspace's key in the X-API-Key header and only ever touches
that workspace's documents.
"""
from __future__ import annotations

import os
import re
import time
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import APIRouter, Depends, File, Form, Header, HTTPException, Query, Request, Response, UploadFile
from pydantic import BaseModel, Field

from api.security import answer_limit, require_signup_allowed, signup_limit, upload_limit, workspace_answer_limit
from precisionrag.accounts import RANK
from precisionrag import changelog
from precisionrag import images as img
from precisionrag.documents import ALLOWED, extract_text, slugify

ACCEPTED = ALLOWED | img.IMAGE_EXT

router = APIRouter(prefix="/v1", tags=["workspaces"])
STATE: dict = {}          # filled by api.main at start-up: registry, docs, retriever, jobs, images


def max_upload_bytes() -> int:
    return int(float(os.getenv("MAX_UPLOAD_MB", "25")) * 2**20)


def bearer(authorization: str | None) -> str | None:
    if authorization and authorization[:7].lower() == "bearer ":
        return authorization[7:].strip()
    return None


def caller(request: Request, authorization: str | None = Header(None, description="Bearer <sign-in token>"),
           x_workspace: str | None = Header(None, description="workspace id, with a sign-in token"),
           x_api_key: str | None = Header(None, description="workspace API key (integrations)")) -> dict:
    """Who is calling, for which workspace, with which role. The workspace's main API key acts as an admin; other
    keys act with the role they were created with; a signed-in person acts with their role in the workspace named
    by X-Workspace."""
    reg = STATE["registry"]
    if x_api_key:
        found = reg.resolve_key(x_api_key)
        if found is None:
            raise HTTPException(401, "That workspace key is not valid.")
        ws, role, key = found
        origin = (request.headers.get("origin") or "").rstrip("/").lower()
        if key and key["origins"] and origin and origin not in key["origins"]:
            raise HTTPException(403, "This key can't be used from this website.")
        return {**ws, "role": role, "user": None, "key": key}
    token = bearer(authorization)
    if token:
        user = reg.accounts.session_user(token)
        if user is None:
            raise HTTPException(401, "Your sign-in has expired. Please sign in again.")
        if not x_workspace:
            raise HTTPException(400, "Choose a workspace (header X-Workspace).")
        role, ws = reg.accounts.role(x_workspace, user["id"]), reg.get(x_workspace)
        if role is None or ws is None:
            raise HTTPException(404, "Workspace not found, or you are not a member of it.")
        return {**ws, "role": role, "user": user}
    raise HTTPException(401, "Please sign in (or send a workspace key in the X-API-Key header).")


def at_least(role: str):
    def check(ws: dict = Depends(caller)) -> dict:
        if RANK[ws["role"]] < RANK[role]:
            raise HTTPException(403, f"Your role ({ws['role']}) can't do this; it needs {role} rights. "
                                     "Ask an admin of this workspace.")
        return ws
    return check


workspace, editor, admin = at_least("viewer"), at_least("editor"), at_least("admin")


def asker(ws: dict = Depends(workspace)) -> dict:
    """A viewer, counted against the workspace's answers-per-minute (all its users and its website widget together)."""
    workspace_answer_limit.hit("ws:" + ws["id"])
    return ws


class NewWorkspace(BaseModel):
    name: str = Field(..., min_length=2, max_length=80, examples=["Northwind Travel"])


class Rename(BaseModel):
    name: str = Field(..., min_length=2, max_length=80)


class TextDoc(BaseModel):
    title: str = Field(..., min_length=1, max_length=200)
    text: str = Field(..., min_length=1, max_length=2_000_000)
    id: str | None = Field(None, description="same id = a new version of that document")


class UrlDoc(BaseModel):
    url: str = Field(..., min_length=8, max_length=2000)
    title: str | None = Field(None, max_length=200)


class Turn(BaseModel):
    q: str = Field(..., max_length=2000)
    a: str | None = Field(None, max_length=6000)


class Question(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    history: list[Turn] = Field(default_factory=list, max_length=10,
                                description="earlier turns of this conversation, oldest first: [{q, a}]")
    follow_ups: bool = Field(True, description="also suggest up to 3 next questions the documents can answer")
    image: str | None = Field(None, max_length=12_000_000,
                              description="optional photo to ask about, as a data URL (data:image/jpeg;base64,…)")


# ---------------------------------------------------------------------------------------------- workspace
@router.post("/workspaces", status_code=201, dependencies=[Depends(signup_limit)])
def create_workspace(body: NewWorkspace, authorization: str | None = Header(None),
                     x_signup_token: str | None = Header(None)):
    """Creates a workspace. Signed in: you become its admin. Without signing in (integrations): the workspace's API key
    is returned ONCE; store it safely."""
    reg = STATE["registry"]
    token = bearer(authorization)
    user = reg.accounts.session_user(token) if token else None
    if token and user is None:
        raise HTTPException(401, "Your sign-in has expired. Please sign in again.")
    require_signup_allowed(x_signup_token)
    try:
        ws, key = reg.create(body.name)
    except ValueError as e:
        raise HTTPException(400, str(e))
    if user:
        reg.accounts.add_member(ws["id"], user["id"], "admin")
        return {"workspace": {**ws, "role": "admin"}}
    return {"workspace": ws, "api_key": key}


@router.get("/workspace")
def get_workspace(ws: dict = Depends(workspace)):
    out = {"id": ws["id"], "name": ws["name"], "created_at": ws["created_at"], "role": ws["role"],
           **STATE["docs"].stats(ws["id"])}
    return {**out, "key_hint": ws["key_hint"]} if ws["role"] == "admin" else out


@router.patch("/workspace")
def rename_workspace(body: Rename, ws: dict = Depends(admin)):
    try:
        return STATE["registry"].rename(ws["id"], body.name)
    except ValueError as e:
        raise HTTPException(400, str(e))


class NewKey(BaseModel):
    name: str = Field(..., min_length=1, max_length=60)
    role: str = Field("viewer", description="viewer (ask and read), editor (also change documents) or admin")
    origins: list[str] = Field(default_factory=list, max_length=20,
                               description="websites allowed to use the key from a browser, e.g. https://www.example.com")


@router.get("/widget")
def widget_info(ws: dict = Depends(workspace)):
    """What the website chat widget shows in its header."""
    return {"name": ws["name"], "documents": STATE["docs"].stats(ws["id"]).get("documents", 0)}


@router.get("/workspace/keys")
def list_keys(ws: dict = Depends(admin)):
    return {"keys": STATE["registry"].keys(ws["id"]), "main_key_hint": ws.get("key_hint")}


@router.post("/workspace/keys", status_code=201)
def create_key(body: NewKey, ws: dict = Depends(admin)):
    """A named API key limited to a role. The key itself is returned only now; only a fingerprint is stored."""
    if ws.get("key") and RANK[body.role] > RANK[ws["role"]]:
        raise HTTPException(403, "A key can't create a key with more rights than its own.")
    try:
        info, key = STATE["registry"].create_key(ws["id"], body.name, body.role, body.origins)
    except ValueError as e:
        raise HTTPException(400, str(e))
    return {"key": info, "api_key": key}


@router.delete("/workspace/keys/{kid}")
def revoke_key(kid: str, ws: dict = Depends(admin)):
    if not STATE["registry"].revoke_key(ws["id"], kid):
        raise HTTPException(404, "unknown key")
    return {"status": "revoked"}


@router.post("/workspace/key")
def rotate_key(ws: dict = Depends(admin)):
    """Issues a new API key for integrations. The current key stops working immediately."""
    return {"api_key": STATE["registry"].rotate_key(ws["id"])}


@router.delete("/workspace")
def delete_workspace(ws: dict = Depends(admin)):
    """Deletes the workspace, every document and photo in it, its members, invitations and key."""
    STATE["docs"].delete_all(ws["id"])
    STATE["images"].delete_all(ws["id"])
    if STATE.get("questions"):
        STATE["questions"].forget_workspace(ws["id"])
    STATE["registry"].delete(ws["id"])
    return {"status": "deleted", "id": ws["id"]}


# ---------------------------------------------------------------------------------------------- documents
def _submit(ws: dict, kind: str, info: dict, work) -> dict:
    return STATE["jobs"].submit(kind, {**info, "workspace": ws["id"]}, work)


def _add_text(wid: str, slug: str, text: str, title: str, **kw) -> dict:
    STATE["images"].delete(wid, slug)          # a photo replaced by a text document of the same name
    r = STATE["docs"].add(wid, slug, text, title, **kw)
    STATE["registry"].bump(wid)
    return r


def _add_photo(wid: str, slug: str, data: bytes, title: str, filename: str) -> dict:
    """Photo -> safe JPEG on disk + a description the search engine can rank (see precisionrag/images.py)."""
    p = img.prepare(data)
    desc = img.describe(p["model"], title) if img.descriptions_enabled() else None
    STATE["images"].save(wid, slug, p["store"])
    text = img.index_text(title, desc, p["taken"], p["width"], p["height"])
    r = STATE["docs"].add(wid, slug, text, title, filename=filename, source="photo")
    STATE["registry"].bump(wid)
    return {**r, "photo": True}


def _room_for(ws: dict, slugs: list[str]) -> None:
    """Refuses new documents past MAX_DOCUMENTS_PER_WORKSPACE (new versions of existing documents are always fine)."""
    try:
        cap = int(os.getenv("MAX_DOCUMENTS_PER_WORKSPACE", "5000"))
    except ValueError:
        cap = 5000
    if cap <= 0:
        return
    have = STATE["docs"].stats(ws["id"]).get("documents", 0)
    if have + len(slugs) <= cap:
        return
    new = [s for s in dict.fromkeys(slugs) if not STATE["docs"].get(ws["id"], s)]
    if have + len(new) > cap:
        raise HTTPException(403, f"This workspace is full: it holds {have} of {cap} documents. Delete some, or ask "
                                 "the server's operator to raise MAX_DOCUMENTS_PER_WORKSPACE.")


@router.post("/documents", status_code=202, dependencies=[Depends(upload_limit)])
async def upload(files: list[UploadFile] = File(...), title: str | None = Form(None), id: str | None = Form(None),
                 ws: dict = Depends(editor)):
    """Upload files (PDF, DOCX, PPTX, XLSX, CSV, TXT, MD, HTML) or photos (JPEG, PNG, WebP, HEIC…). Scanned PDFs are
    read page by page by the vision model. Each becomes a document: text is
    split into overlapping parts; a photo is described by a vision model (what it shows and any text in it) and that
    description is indexed. The same id (default: from the file name) is a new version. One background job per file."""
    if (title or id) and len(files) != 1:
        raise HTTPException(400, "title and id can only be set when uploading a single file")
    limit, jobs = max_upload_bytes(), []
    _room_for(ws, [slugify(id or f.filename or "document.txt") for f in files])
    for f in files:
        name = f.filename or "document.txt"
        if Path(name).suffix.lower() not in ACCEPTED:
            raise HTTPException(415, f"{name}: unsupported type (allowed: {', '.join(sorted(ACCEPTED))})")
        data = await f.read(limit + 1)
        if len(data) > limit:
            raise HTTPException(413, f"{name}: larger than {limit // 2**20} MB")
        slug, doc_title = slugify(id or name), (title or Path(name).stem).strip()[:200]

        photo = img.is_image(name)

        def work(data=data, name=name, slug=slug, doc_title=doc_title, wid=ws["id"], photo=photo):
            if photo:
                return _add_photo(wid, slug, data, doc_title, name)
            text = extract_text(name, data)
            if name.lower().endswith(".pdf") and len(text) < 40:       # a scan: pages are pictures, not text
                if not img.descriptions_enabled():
                    raise ValueError("this PDF is a scan with no text layer. Reading scans needs the vision model "
                                     "(IMAGE_DESCRIPTIONS is off on this server).")
                text = img.scanned_pdf_text(data)
            return _add_text(wid, slug, text, doc_title, filename=name)

        jobs.append(_submit(ws, "photo" if photo else "file", {"name": name, "doc": slug, "bytes": len(data)}, work))
    return {"jobs": jobs}


@router.post("/documents/text", status_code=202, dependencies=[Depends(upload_limit)])
def add_text(body: TextDoc, ws: dict = Depends(editor)):
    """Paste text (a policy, an FAQ, meeting notes…) as a document."""
    slug, title = slugify(body.id or body.title), body.title.strip()
    _room_for(ws, [slug])
    work = lambda: _add_text(ws["id"], slug, body.text, title, source="text")   # noqa: E731
    return {"jobs": [_submit(ws, "text", {"name": title, "doc": slug, "bytes": len(body.text)}, work)]}


@router.post("/documents/url", status_code=202, dependencies=[Depends(upload_limit)])
def add_url(body: UrlDoc, ws: dict = Depends(editor)):
    """Import a public web page, text file or PDF by its address. Importing the same address again updates it."""
    from precisionrag.fetch import FetchError, check_url, fetch, page_title
    try:
        check_url(body.url)
    except FetchError as e:
        raise HTTPException(400, str(e))
    host = urlsplit(body.url).hostname or "page"
    slug = slugify(body.url.split("://", 1)[-1])
    _room_for(ws, [slug])

    def work(wid=ws["id"]):
        final, data, ext = fetch(body.url)
        title = body.title or (page_title(data, host) if ext == ".html" else Path(urlsplit(final).path).name or host)
        return _add_text(wid, slug, extract_text("page" + ext, data), title, source=host, url=final)

    return {"jobs": [_submit(ws, "url", {"name": body.url, "doc": slug}, work)]}


@router.post("/documents/{doc_id}/refresh", status_code=202, dependencies=[Depends(upload_limit)])
def refresh_document(doc_id: str, ws: dict = Depends(editor)):
    """Fetches an imported web page or PDF again from its address. If its text is unchanged nothing is re-indexed
    (the job reports "unchanged"); otherwise it becomes a new version."""
    from precisionrag.fetch import fetch
    parts = STATE["docs"].get(ws["id"], doc_id)
    if not parts:
        raise HTTPException(404, "document not found")
    first = parts[0]
    if not first.get("url"):
        raise HTTPException(400, "only documents imported from a web address can be refreshed")
    url, title = first["url"], first.get("title") or doc_id

    def work(wid=ws["id"]):
        final, data, ext = fetch(url)
        host = urlsplit(final).hostname or "page"
        return _add_text(wid, doc_id, extract_text("page" + ext, data), title, source=host, url=final)

    return {"jobs": [_submit(ws, "url", {"name": url, "doc": doc_id}, work)]}


@router.get("/documents")
def list_documents(ws: dict = Depends(workspace)):
    docs = [{**d, "photo": d.get("source") == "photo"} for d in STATE["docs"].list(ws["id"])]
    return {"documents": docs, "count": len(docs), "parts": sum(d["parts"] or 1 for d in docs)}


@router.get("/documents/{doc_id}")
def get_document(doc_id: str, ws: dict = Depends(workspace)):
    chunks = STATE["docs"].get(ws["id"], doc_id)
    if not chunks:
        raise HTTPException(404, "document not found")
    head = chunks[0]
    key = STATE["docs"].key(ws["id"], doc_id)
    history = [{k: h[k] for k in ("at", "action", "version")} for h in changelog.history(STATE["docs"].store.collection, key)]
    return {"id": doc_id, "title": head.get("title") or doc_id, "filename": head.get("filename"), "url": head.get("url"),
            "source": head.get("source"), "version": head.get("version"), "updated_at": head.get("updated_at"),
            "photo": STATE["images"].path(ws["id"], doc_id) is not None,
            "parts": [{"part": c.get("chunk", 0) + 1, "text": c.get("text")} for c in chunks], "history": history}


@router.get("/documents/{doc_id}/image", responses={200: {"content": {"image/jpeg": {}}}})
def document_image(doc_id: str, ws: dict = Depends(workspace)):
    """The stored photo of a photo document (JPEG, metadata removed)."""
    data = STATE["images"].get(ws["id"], doc_id)
    if data is None:
        raise HTTPException(404, "this document has no photo")
    return Response(data, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=3600"})


@router.delete("/documents/{doc_id}")
def delete_document(doc_id: str, ws: dict = Depends(editor)):
    STATE["images"].delete(ws["id"], doc_id)
    r = STATE["docs"].delete(ws["id"], doc_id)
    if r["status"] == "not_found":
        raise HTTPException(404, "document not found")
    STATE["registry"].bump(ws["id"])
    return r


@router.get("/jobs/{job_id}")
def job(job_id: str, ws: dict = Depends(workspace)):
    j = STATE["jobs"].get(job_id)
    if not j or j.get("workspace") != ws["id"]:
        raise HTTPException(404, "unknown job")
    return j


# ---------------------------------------------------------------------------------------------- questions
TRAILING_REFS = re.compile(r"(\s*\n\s*(\[\d+\][\s,;]*)+)+\s*$")


def clean_answer(text: str | None) -> str | None:
    """Drops a bare reference list ("[1] [2]") some models append after the answer; inline citations stay."""
    return TRAILING_REFS.sub("", text).strip() if text else text


def _source(h: dict) -> dict:
    return {"n": h["rank"], "document": h["doc_id"].split("/", 1)[-1], "title": h.get("title") or h["doc_id"],
            "part": (h.get("chunk") or 0) + 1, "parts": h.get("n_chunks") or 1, "text": h["text"],
            "score": round(h["score"], 3), "photo": h.get("source") == "photo"}


@router.get("/search")
def search(q: str = Query(..., min_length=1, max_length=2000), k: int = Query(5, ge=1, le=20),
           ws: dict = Depends(workspace)):
    res = STATE["retriever"].search(q, mode="hybrid_rerank", k=k, workspace=ws["id"]).to_dict()
    return {"results": [_source(h) for h in res["hits"]], "found": (res["params"] or {}).get("answerable", True),
            "ms": round(res["timings_ms"].get("total", 0))}


@router.post("/ask", dependencies=[Depends(answer_limit)])
def ask(body: Question, ws: dict = Depends(asker)):
    """Answers from this workspace's documents only, citing them as [n]. Photos among the sources are shown to the
    model too. You may attach a photo of your own (`image`), e.g. "what does our warranty say about this damage?".
    Send the earlier turns as `history` and follow-up questions ("and for managers?") are understood in context.
    If nothing relevant is found, `found` is false and, without an attached photo, the language model is not called."""
    t0 = time.perf_counter()
    ms = lambda: round((time.perf_counter() - t0) * 1000)   # noqa: E731
    key = _cache_key(body, ws)
    if key and (hit := _cache_get(key)):
        return {**hit, "cached": True, "id": _log(ws, body, hit, ms(), cached=True), "total_ms": ms()}
    p = _prepare(body, ws)
    if p["messages"] is None:
        out = {**p["out"], "answer": None, "follow_ups": []}
        _cache_put(key, out)
        return {**out, "id": _log(ws, body, out, ms()), "total_ms": ms()}
    from precisionrag.llm import complete
    r = complete(p["messages"], max_tokens=700, kind="vision" if p["vision"] else "answer")
    out = _finish(p, r.get("text"))
    out["follow_ups"] = _follow_ups(body, p, out) if body.follow_ups else []
    if not r.get("error"):
        _cache_put(key, out)
    return {**out, "error": r.get("error"), "id": _log(ws, body, out, ms()), "total_ms": ms()}


@router.post("/ask/stream", dependencies=[Depends(answer_limit)])
def ask_stream(body: Question, ws: dict = Depends(asker)):
    """Same as /v1/ask, streamed as server-sent events so the answer appears while it is written:
    `sources` (search done) → `token` pieces of text → `done` (the final answer, cleaned and with checked citations,
    plus the sources it cites). On failure: an `error` event."""
    import json
    from fastapi.responses import StreamingResponse
    from precisionrag.answer import strip_partial_stream
    from precisionrag.llm import LLMUnavailable, stream

    def ev(name: str, data) -> str:
        return f"event: {name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"

    def run():
        t0 = time.perf_counter()
        key = _cache_key(body, ws)
        if key and (hit := _cache_get(key)):          # asked before, documents unchanged: no search, no model call
            yield ev("sources", {k: v for k, v in hit.items() if k not in ("answer", "cited", "follow_ups")})
            if hit.get("answer"):
                yield ev("token", hit["answer"])
            t = round((time.perf_counter() - t0) * 1000)
            yield ev("done", {**hit, "cached": True, "id": _log(ws, body, hit, t, cached=True), "total_ms": t})
            if body.follow_ups:
                yield ev("follow_ups", hit.get("follow_ups") or [])
            return
        try:
            p = _prepare(body, ws)
        except HTTPException as e:
            yield ev("error", {"detail": e.detail}); return
        yield ev("sources", {k: v for k, v in p["out"].items()})
        if p["messages"] is None:
            _cache_put(key, {**p["out"], "answer": None, "follow_ups": []})
            t = round((time.perf_counter() - t0) * 1000)
            yield ev("done", {**p["out"], "answer": None, "id": _log(ws, body, p["out"], t), "total_ms": t}); return
        parts: list[str] = []          # exactly what the model wrote (the [partial] tag included)
        broken = False

        def written():
            for piece in stream(p["messages"], max_tokens=700, kind="vision" if p["vision"] else "answer"):
                parts.append(piece)
                yield piece

        try:
            for piece in strip_partial_stream(written()):
                yield ev("token", piece)
        except LLMUnavailable as e:
            yield ev("error", {"detail": f"The answer could not be written ({e})."}); return
        except Exception as e:   # the stream broke half-way: keep what was written
            if not parts:
                yield ev("error", {"detail": f"The answer could not be written ({type(e).__name__})."}); return
            broken = True
        out = _finish(p, "".join(parts))
        t = round((time.perf_counter() - t0) * 1000)
        yield ev("done", {**out, "id": _log(ws, body, out, t), "total_ms": t})
        out["follow_ups"] = _follow_ups(body, p, out) if body.follow_ups else []
        if body.follow_ups:   # after the answer, so it never delays it
            yield ev("follow_ups", out["follow_ups"])
        if not broken:
            _cache_put(key, out)

    return StreamingResponse(run(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})


def _log(ws: dict, body: Question, out: dict, ms: int, cached: bool = False) -> str | None:
    """Records the question for the workspace's insights; returns its id (used to give feedback)."""
    from precisionrag import telemetry
    found = bool(out.get("found")) and not out.get("partial")
    telemetry.inc("prag_answers_total", outcome="cached" if cached else "partial" if out.get("partial")
                  else "answered" if found else "not_found")
    log = STATE.get("questions")
    if not log:
        return None
    try:
        user = ws.get("user") or {}
        return log.record(ws["id"], user.get("id") if isinstance(user, dict) else None, body.question,
                          found, len(out.get("cited") or []), ms, cached)
    except Exception:      # insights must never break answering
        return None


class Feedback(BaseModel):
    helpful: bool
    comment: str | None = Field(None, max_length=1000)


@router.post("/answers/{qid}/feedback")
def feedback(qid: str, body: Feedback, ws: dict = Depends(workspace)):
    """Mark an answer as helpful or not (with an optional comment). Admins see this in /v1/insights."""
    log = STATE.get("questions")
    if not log or not log.feedback(ws["id"], qid, body.helpful, body.comment):
        raise HTTPException(404, "unknown answer")
    return {"status": "saved"}


@router.get("/insights")
def insights(days: int = Query(30, ge=1, le=365), ws: dict = Depends(admin)):
    """For admins: questions asked, how often the documents answered, unanswered questions (what to document
    next), and answers marked as not helpful."""
    log = STATE.get("questions")
    if not log:
        raise HTTPException(503, "insights are turned off on this server")
    return log.summary(ws["id"], days)


# ---- answer cache: the same question in a workspace whose documents have not changed gets the same answer
def _cache_key(body: Question, ws: dict) -> tuple | None:
    """Only first questions without a photo are cached (a follow-up depends on the conversation)."""
    if body.history or body.image or os.getenv("ANSWER_CACHE", "on").lower() in ("off", "0", "false", "no"):
        return None
    q = " ".join(re.sub(r"[^\w\s]", " ", body.question.lower()).split())
    return (ws["id"], STATE["registry"].content_version(ws["id"]), q, body.follow_ups)


def _answers():
    if "answers" not in STATE:
        from precisionrag.cache import ResultCache
        STATE["answers"] = ResultCache(int(os.getenv("ANSWER_CACHE_ITEMS", "5000")))
    return STATE["answers"]


def _cache_get(key: tuple) -> dict | None:
    from precisionrag import telemetry
    hit = _answers().get(key)
    if hit and time.time() - hit[0] < float(os.getenv("ANSWER_CACHE_TTL_HOURS", "24")) * 3600:
        telemetry.inc("prag_answer_cache_total", result="hit")
        return hit[1]
    telemetry.inc("prag_answer_cache_total", result="miss")
    return None


def _cache_put(key: tuple | None, out: dict) -> None:
    if key:
        _answers().put(key, (time.time(), out))


def _prepare(body: Question, ws: dict) -> dict:
    """Search (with the follow-up rewritten, the user's photo described) and build the model's messages.
    messages=None means there is nothing to answer from."""
    from precisionrag.answer import answer_messages, looks_english, rewrite_query
    history = [h.model_dump() for h in body.history][-3:]
    user_photo, query = None, rewrite_query(body.question, history)
    searched = query
    if body.image:
        try:
            user_photo = img.prepare(img.from_data_url(body.image))["model"]
        except img.ImageError as e:
            raise HTTPException(400, str(e))
        query = f"{query} {img.brief(user_photo)}".strip()     # what the photo shows becomes search words
    res = STATE["retriever"].search(query, mode="hybrid_rerank", k=5, workspace=ws["id"]).to_dict()
    alts = []
    if user_photo is not None and query != searched:   # the question alone may match better than question + photo
        alts.append(searched)
    if searched != body.question and not looks_english(body.question):   # translated: documents may be in its language
        alts.append(body.question)
    for q in alts:
        alt = STATE["retriever"].search(q, mode="hybrid_rerank", k=5, workspace=ws["id"]).to_dict()
        if alt["hits"] and (not res["hits"] or alt["hits"][0]["score"] > res["hits"][0]["score"]):
            res = alt
    sources = [_source(h) for h in res["hits"]]
    found = bool(sources) and (res["params"] or {}).get("answerable", True) is not False
    maybe = not found and bool(sources) and bool((res["params"] or {}).get("maybe"))
    out = {"question": body.question, "found": found, "sources": sources if found else sources[:3],
           "search_ms": round(res["timings_ms"].get("total", 0)), "with_photo": user_photo is not None,
           **({"searched_for": searched} if searched != body.question else {})}
    if not found and user_photo is None and not maybe:
        return {"out": out, "messages": None}
    # unsure (a score in the gray zone), or the user's own photo: the closest passages go to the model even below the
    # threshold; it decides whether they answer, and its "not in the passages" reply is shown as not found
    used = sources if found else sources[:3]
    passages = [_context(ws["id"], s) for s in used]
    photos = {s["n"]: img.shrink(b) for s in used if s["photo"] and (b := STATE["images"].get(ws["id"], s["document"]))}
    if photos or user_photo:
        messages, vision = img.answer_messages(body.question, passages, photos, user_photo, history), True
    else:
        messages, vision = answer_messages(body.question, passages, history), False
    return {"out": out, "messages": messages, "vision": vision, "used": used, "found": found, "passages": passages}


def _follow_ups(body: Question, p: dict, out: dict) -> list[str]:
    from precisionrag.answer import suggest_follow_ups
    if not (out.get("found") or out.get("declined")) or not p.get("passages"):
        return []
    try:
        return suggest_follow_ups(body.question, out["answer"], p["passages"])
    except Exception:
        return []


def _context(wid: str, s: dict) -> str:
    """The passage the model reads: the matching part plus its neighbours, so an answer that continues across a
    part boundary is not cut off. Falls back to the part alone."""
    if s["photo"] or s["parts"] <= 1 or not hasattr(STATE["docs"], "window"):
        return s["text"]
    try:
        return STATE["docs"].window(wid, s["document"], s["part"] - 1)[:6000] or s["text"]
    except Exception:
        return s["text"]


CITE = re.compile(r"\[(\d+)\]")


def check_citations(answer: str | None, n_sources: int) -> tuple[str | None, list[int]]:
    """Removes citations that point at no source ([7] with 5 sources) and returns the ones that remain."""
    if not answer:
        return answer, []
    fixed = CITE.sub(lambda m: m.group(0) if 1 <= int(m.group(1)) <= n_sources else "", answer)
    fixed = re.sub(r"[ \t]+([.,;:])", r"\1", fixed)
    return fixed, sorted({int(n) for n in CITE.findall(fixed)})


def _finish(p: dict, text: str | None) -> dict:
    from precisionrag.answer import is_refusal, split_partial
    out, used = dict(p["out"]), p["used"]
    partial, text = split_partial(text)
    answer, cited = check_citations(clean_answer(text), len(used))
    if partial and answer and not is_refusal(answer):
        out["partial"] = True     # shown, but counted as a gap in the workspace's insights
    if is_refusal(answer):   # the model read the passages and found no answer: same as "not found"
        return {**out, "found": False, "sources": used[:3], "answer": None, "cited": [], "declined": True}
    if not p["found"] and used and cited:   # with the user's photo: the model did use a passage
        out.update(found=True, sources=used)
    return {**out, "answer": answer, "cited": cited}
