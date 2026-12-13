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

from fastapi import APIRouter, Depends, File, Form, Header, HTTPException, Query, Response, UploadFile
from pydantic import BaseModel, Field

from api.security import answer_limit, require_signup_allowed, signup_limit, upload_limit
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


def caller(authorization: str | None = Header(None, description="Bearer <sign-in token>"),
           x_workspace: str | None = Header(None, description="workspace id, with a sign-in token"),
           x_api_key: str | None = Header(None, description="workspace API key (integrations)")) -> dict:
    """Who is calling, for which workspace, with which role. A workspace API key acts as an admin of its workspace;
    a signed-in person acts with their role in the workspace named by X-Workspace."""
    reg = STATE["registry"]
    if x_api_key:
        ws = reg.resolve(x_api_key)
        if ws is None:
            raise HTTPException(401, "That workspace key is not valid.")
        return {**ws, "role": "admin", "user": None}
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


class Question(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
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


@router.post("/workspace/key")
def rotate_key(ws: dict = Depends(admin)):
    """Issues a new API key for integrations. The current key stops working immediately."""
    return {"api_key": STATE["registry"].rotate_key(ws["id"])}


@router.delete("/workspace")
def delete_workspace(ws: dict = Depends(admin)):
    """Deletes the workspace, every document and photo in it, its members, invitations and key."""
    STATE["docs"].delete_all(ws["id"])
    STATE["images"].delete_all(ws["id"])
    STATE["registry"].delete(ws["id"])
    return {"status": "deleted", "id": ws["id"]}


# ---------------------------------------------------------------------------------------------- documents
def _submit(ws: dict, kind: str, info: dict, work) -> dict:
    return STATE["jobs"].submit(kind, {**info, "workspace": ws["id"]}, work)


def _add_text(wid: str, slug: str, text: str, title: str, **kw) -> dict:
    STATE["images"].delete(wid, slug)          # a photo replaced by a text document of the same name
    return STATE["docs"].add(wid, slug, text, title, **kw)


def _add_photo(wid: str, slug: str, data: bytes, title: str, filename: str) -> dict:
    """Photo -> safe JPEG on disk + a description the search engine can rank (see precisionrag/images.py)."""
    p = img.prepare(data)
    desc = img.describe(p["model"], title) if img.descriptions_enabled() else None
    STATE["images"].save(wid, slug, p["store"])
    text = img.index_text(title, desc, p["taken"], p["width"], p["height"])
    return {**STATE["docs"].add(wid, slug, text, title, filename=filename, source="photo"), "photo": True}


@router.post("/documents", status_code=202, dependencies=[Depends(upload_limit)])
async def upload(files: list[UploadFile] = File(...), title: str | None = Form(None), id: str | None = Form(None),
                 ws: dict = Depends(editor)):
    """Upload files (PDF, DOCX, TXT, MD, HTML) or photos (JPEG, PNG, WebP, HEIC…). Each becomes a document: text is
    split into overlapping parts; a photo is described by a vision model (what it shows and any text in it) and that
    description is indexed. The same id (default: from the file name) is a new version. One background job per file."""
    if (title or id) and len(files) != 1:
        raise HTTPException(400, "title and id can only be set when uploading a single file")
    limit, jobs = max_upload_bytes(), []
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
            return _add_text(wid, slug, extract_text(name, data), doc_title, filename=name)

        jobs.append(_submit(ws, "photo" if photo else "file", {"name": name, "doc": slug, "bytes": len(data)}, work))
    return {"jobs": jobs}


@router.post("/documents/text", status_code=202, dependencies=[Depends(upload_limit)])
def add_text(body: TextDoc, ws: dict = Depends(editor)):
    """Paste text (a policy, an FAQ, meeting notes…) as a document."""
    slug, title = slugify(body.id or body.title), body.title.strip()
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

    def work(wid=ws["id"]):
        final, data, ext = fetch(body.url)
        title = body.title or (page_title(data, host) if ext == ".html" else Path(urlsplit(final).path).name or host)
        return _add_text(wid, slug, extract_text("page" + ext, data), title, source=host, url=final)

    return {"jobs": [_submit(ws, "url", {"name": body.url, "doc": slug}, work)]}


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
def ask(body: Question, ws: dict = Depends(workspace)):
    """Answers from this workspace's documents only, citing them as [n]. Photos among the sources are shown to the
    model too. You may attach a photo of your own (`image`), e.g. "what does our warranty say about this damage?".
    If nothing relevant is found, `found` is false and, without an attached photo, the language model is not called."""
    from precisionrag.answer import grounded_answer
    t0 = time.perf_counter()
    user_photo, query = None, body.question
    if body.image:
        try:
            user_photo = img.prepare(img.from_data_url(body.image))["model"]
        except img.ImageError as e:
            raise HTTPException(400, str(e))
        query = f"{body.question} {img.brief(user_photo)}".strip()     # what the photo shows becomes search words
    res = STATE["retriever"].search(query, mode="hybrid_rerank", k=5, workspace=ws["id"]).to_dict()
    if user_photo is not None and query != body.question:   # the question alone may match better than question + photo
        alt = STATE["retriever"].search(body.question, mode="hybrid_rerank", k=5, workspace=ws["id"]).to_dict()
        if alt["hits"] and (not res["hits"] or alt["hits"][0]["score"] > res["hits"][0]["score"]):
            res = alt
    sources = [_source(h) for h in res["hits"]]
    found = bool(sources) and (res["params"] or {}).get("answerable", True) is not False
    out = {"question": body.question, "found": found, "sources": sources if found else sources[:3],
           "search_ms": round(res["timings_ms"].get("total", 0)), "with_photo": user_photo is not None}
    if not found and user_photo is None:
        return {**out, "answer": None, "total_ms": round((time.perf_counter() - t0) * 1000)}
    # with the user's own photo, the closest passages go to the model even below the threshold: it decides from
    # what it sees whether they apply, and must still say when they don't
    used = sources if found else (sources[:3] if user_photo is not None else [])
    photos = {s["n"]: img.shrink(b) for s in used if s["photo"] and (b := STATE["images"].get(ws["id"], s["document"]))}
    if photos or user_photo:
        a = img.answer_with_images(body.question, [s["text"] for s in used], photos, user_photo)
    else:
        a = grounded_answer(body.question, [s["text"] for s in used])
    answer = clean_answer(a.get("answer"))
    if not found and used and answer and re.search(r"\[\d+\]", answer):   # the model did use a passage
        out.update(found=True, sources=used)
    return {**out, "answer": answer, "error": a.get("error"), "total_ms": round((time.perf_counter() - t0) * 1000)}
