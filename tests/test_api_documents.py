"""Uploads, the document library, API keys and rate limits — Qdrant and the models are mocks, so this runs offline."""
import time
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from api.jobs import Jobs
from api.main import app, state
from api.security import answer_limit
from precisionrag.cache import ResultCache

client = TestClient(app)


@pytest.fixture(autouse=True)
def fake_state(monkeypatch):
    for var in ("PRECISIONRAG_API_KEY", "PRECISIONRAG_READ_KEY", "ANSWER_RATE_PER_MIN", "MAX_UPLOAD_MB"):
        monkeypatch.delenv(var, raising=False)
    r = MagicMock()
    r.store.count.return_value = 7
    r.store.collection = "test_collection"
    r.search.return_value.to_dict.return_value = {"hits": [{"text": "p"}], "params": {"answerable": False}}
    up = MagicMock()
    up.upsert_document.side_effect = lambda text, doc_id, title, filename: {
        "status": "inserted", "doc_id": doc_id, "title": title, "chunks": 1, "text_len": len(text)}
    state.update(retrievers={"100k": r}, updater=up, cache=ResultCache(), jobs=Jobs())
    answer_limit.hits.clear()
    yield state
    state.clear()


def wait(job_id, timeout=5.0):
    t = time.time()
    while time.time() - t < timeout:
        job = client.get(f"/jobs/{job_id}").json()
        if job["status"] in ("done", "error"):
            return job
        time.sleep(0.02)
    raise AssertionError("job did not finish")


def test_upload_creates_a_job_that_indexes_the_text():
    r = client.post("/documents", files=[("files", ("Refund Policy.txt", b"Returns within 14 days.", "text/plain"))])
    assert r.status_code == 202
    job = r.json()["jobs"][0]
    assert job["doc_id"] == "refund-policy" and job["status"] in ("queued", "running", "done")
    done = wait(job["id"])
    assert done["status"] == "done" and done["result"]["title"] == "Refund Policy"
    state["updater"].upsert_document.assert_called_once()
    assert state["updater"].upsert_document.call_args.kwargs["filename"] == "Refund Policy.txt"


def test_unsupported_and_oversized_uploads_are_rejected(monkeypatch):
    assert client.post("/documents", files=[("files", ("a.exe", b"MZ", "application/octet-stream"))]).status_code == 415
    monkeypatch.setenv("MAX_UPLOAD_MB", "0.0001")
    big = client.post("/documents", files=[("files", ("big.txt", b"x" * 1000, "text/plain"))])
    assert big.status_code == 413


def test_a_parse_error_is_reported_on_the_job():
    r = client.post("/documents", files=[("files", ("broken.pdf", b"not a pdf", "application/pdf"))])
    done = wait(r.json()["jobs"][0]["id"])
    assert done["status"] == "error" and done["error"]


def test_writes_need_the_api_key_when_one_is_set(monkeypatch):
    monkeypatch.setenv("PRECISIONRAG_API_KEY", "s3cret")
    files = [("files", ("n.txt", b"hello there", "text/plain"))]
    assert client.post("/documents", files=files).status_code == 401
    assert client.post("/documents", files=files, headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.post("/documents", files=files, headers={"X-API-Key": "s3cret"}).status_code == 202
    assert client.delete("/documents/x").status_code == 401
    assert client.get("/config").json()["auth_required"] is True
    assert client.get("/search", params={"q": "hi"}).status_code == 200      # reads stay open by default


def test_reads_can_be_locked_too(monkeypatch):
    monkeypatch.setenv("PRECISIONRAG_API_KEY", "s3cret")
    monkeypatch.setenv("PRECISIONRAG_READ_KEY", "1")
    assert client.get("/search", params={"q": "hi"}).status_code == 401
    assert client.get("/search", params={"q": "hi"}, headers={"X-API-Key": "s3cret"}).status_code == 200


def test_answers_are_rate_limited_per_client(monkeypatch):
    monkeypatch.setenv("ANSWER_RATE_PER_MIN", "2")
    codes = [client.get("/answer", params={"q": "anything"}).status_code for _ in range(3)]
    assert codes == [200, 200, 429]


def test_library_lists_documents():
    state["updater"].list_documents.return_value = [{"doc_id": "a", "chunks": 3}, {"doc_id": "b", "chunks": 1}]
    data = client.get("/documents").json()
    assert data["count"] == 2 and data["chunks"] == 4


def test_security_headers_are_set():
    r = client.get("/config")
    assert r.headers["x-content-type-options"] == "nosniff" and ".pdf" in r.json()["allowed_types"]
