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

from fastapi import APIRouter, Depends, File, Form, Header, HTTPException, Query, UploadFile
from pydantic import BaseModel, Field

from api.security import answer_limit, require_signup_allowed, signup_limit, upload_limit
from precisionrag import changelog
from precisionrag.documents import ALLOWED, extract_text, slugify

router = APIRouter(prefix="/v1", tags=["workspaces"])
STATE: dict = {}          # filled by api.main at start-up: registry, docs, retriever, jobs


def max_upload_bytes() -> int:
    return int(float(os.getenv("MAX_UPLOAD_MB", "25")) * 2**20)


def workspace(x_api_key: str | None = Header(None, description="your workspace key")) -> dict:
    ws = STATE["registry"].resolve(x_api_key)
    if ws is None:
        raise HTTPException(401, "A valid workspace key is needed (header X-API-Key).")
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


class Question(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)


# ---------------------------------------------------------------------------------------------- workspace
@router.post("/workspaces", status_code=201, dependencies=[Depends(require_signup_allowed), Depends(signup_limit)])
def create_workspace(body: NewWorkspace):
    """Creates a workspace. The API key is returned ONCE; store it safely."""
    try:
        ws, key = STATE["registry"].create(body.name)
    except ValueError as e:
        raise HTTPException(400, str(e))
    return {"workspace": ws, "api_key": key}


@router.get("/workspace")
def get_workspace(ws: dict = Depends(workspace)):
    return {**ws, **STATE["docs"].stats(ws["id"])}


@router.patch("/workspace")
def rename_workspace(body: Rename, ws: dict = Depends(workspace)):
    try:
        return STATE["registry"].rename(ws["id"], body.name)
    except ValueError as e:
        raise HTTPException(400, str(e))


@router.post("/workspace/key")
def rotate_key(ws: dict = Depends(workspace)):
    """Issues a new key. The current key stops working immediately."""
    return {"api_key": STATE["registry"].rotate_key(ws["id"])}


@router.delete("/workspace")
def delete_workspace(ws: dict = Depends(workspace)):
    """Deletes the workspace, every document in it, and its key."""
    STATE["docs"].delete_all(ws["id"])
    STATE["registry"].delete(ws["id"])
    return {"status": "deleted", "id": ws["id"]}


# ---------------------------------------------------------------------------------------------- documents
def _submit(ws: dict, kind: str, info: dict, work) -> dict:
    return STATE["jobs"].submit(kind, {**info, "workspace": ws["id"]}, work)


@router.post("/documents", status_code=202, dependencies=[Depends(upload_limit)])
async def upload(files: list[UploadFile] = File(...), title: str | None = Form(None), id: str | None = Form(None),
                 ws: dict = Depends(workspace)):
    """Upload files (PDF, DOCX, TXT, MD, HTML). Each becomes a document, split into overlapping parts. The same id
    (default: from the file name) is a new version. Returns one background job per file."""
    if (title or id) and len(files) != 1:
        raise HTTPException(400, "title and id can only be set when uploading a single file")
    limit, jobs = max_upload_bytes(), []
    for f in files:
        name = f.filename or "document.txt"
        if Path(name).suffix.lower() not in ALLOWED:
            raise HTTPException(415, f"{name}: unsupported type (allowed: {', '.join(sorted(ALLOWED))})")
        data = await f.read(limit + 1)
        if len(data) > limit:
            raise HTTPException(413, f"{name}: larger than {limit // 2**20} MB")
        slug, doc_title = slugify(id or name), (title or Path(name).stem).strip()[:200]

        def work(data=data, name=name, slug=slug, doc_title=doc_title, wid=ws["id"]):
            return STATE["docs"].add(wid, slug, extract_text(name, data), doc_title, filename=name)

        jobs.append(_submit(ws, "file", {"name": name, "doc": slug, "bytes": len(data)}, work))
    return {"jobs": jobs}


@router.post("/documents/text", status_code=202, dependencies=[Depends(upload_limit)])
def add_text(body: TextDoc, ws: dict = Depends(workspace)):
    """Paste text (a policy, an FAQ, meeting notes…) as a document."""
    slug, title = slugify(body.id or body.title), body.title.strip()
    work = lambda: STATE["docs"].add(ws["id"], slug, body.text, title, source="text")   # noqa: E731
    return {"jobs": [_submit(ws, "text", {"name": title, "doc": slug, "bytes": len(body.text)}, work)]}


@router.post("/documents/url", status_code=202, dependencies=[Depends(upload_limit)])
def add_url(body: UrlDoc, ws: dict = Depends(workspace)):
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
        return STATE["docs"].add(wid, slug, extract_text("page" + ext, data), title, source=host, url=final)

    return {"jobs": [_submit(ws, "url", {"name": body.url, "doc": slug}, work)]}


@router.get("/documents")
def list_documents(ws: dict = Depends(workspace)):
    docs = STATE["docs"].list(ws["id"])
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
            "parts": [{"part": c.get("chunk", 0) + 1, "text": c.get("text")} for c in chunks], "history": history}


@router.delete("/documents/{doc_id}")
def delete_document(doc_id: str, ws: dict = Depends(workspace)):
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
            "score": round(h["score"], 3)}


@router.get("/search")
def search(q: str = Query(..., min_length=1, max_length=2000), k: int = Query(5, ge=1, le=20),
           ws: dict = Depends(workspace)):
    res = STATE["retriever"].search(q, mode="hybrid_rerank", k=k, workspace=ws["id"]).to_dict()
    return {"results": [_source(h) for h in res["hits"]], "found": (res["params"] or {}).get("answerable", True),
            "ms": round(res["timings_ms"].get("total", 0))}


@router.post("/ask", dependencies=[Depends(answer_limit)])
def ask(body: Question, ws: dict = Depends(workspace)):
    """Answers from this workspace's documents only, citing them as [n]. If nothing relevant is found, `found` is
    false and no answer is generated (the language model is not called)."""
    from precisionrag.answer import grounded_answer
    t0 = time.perf_counter()
    res = STATE["retriever"].search(body.question, mode="hybrid_rerank", k=5, workspace=ws["id"]).to_dict()
    sources = [_source(h) for h in res["hits"]]
    found = bool(sources) and (res["params"] or {}).get("answerable", True) is not False
    out = {"question": body.question, "found": found, "sources": sources if found else sources[:3],
           "search_ms": round(res["timings_ms"].get("total", 0))}
    if not found:
        return {**out, "answer": None, "total_ms": round((time.perf_counter() - t0) * 1000)}
    a = grounded_answer(body.question, [s["text"] for s in sources])
    return {**out, "answer": clean_answer(a.get("answer")), "error": a.get("error"), "total_ms": round((time.perf_counter() - t0) * 1000)}
