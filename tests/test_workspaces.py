"""Company workspaces: keys, isolation, uploads, URL import safety and cited answers.
Qdrant and the models are mocks; the workspace registry is a real SQLite file in a temp folder."""
import time
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from api import v1
from api.jobs import Jobs
from api.main import app
from api.security import answer_limit, signup_limit, upload_limit
from precisionrag.fetch import FetchError, check_url
from precisionrag.images import ImageStore
from precisionrag.store import make_filter
from precisionrag.workspaces import KEY_PREFIX, Registry, clean_name

client = TestClient(app)


@pytest.fixture(autouse=True)
def env(tmp_path, monkeypatch):
    for var in ("SIGNUP", "SIGNUP_TOKEN", "ANSWER_RATE_PER_MIN", "MAX_UPLOAD_MB"):
        monkeypatch.delenv(var, raising=False)
    docs = MagicMock()
    docs.key.side_effect = lambda w, s: f"{w}/{s}"
    docs.store.collection = "workspace_docs"
    docs.add.side_effect = lambda wid, slug, text, title, **kw: {"status": "inserted", "doc_id": slug, "title": title,
                                                                  "chunks": 1, "text": text, "workspace": wid}
    docs.stats.return_value = {"documents": 2, "parts": 5}
    retr = MagicMock()
    from precisionrag.insights import QuestionLog
    v1.STATE.update(registry=Registry(tmp_path / "ws.sqlite"), docs=docs, retriever=retr, jobs=Jobs(),
                    images=ImageStore(tmp_path / "files"), questions=QuestionLog(tmp_path / "ws.sqlite"))
    for lim in (answer_limit, signup_limit, upload_limit):
        lim.hits.clear()
    yield v1.STATE
    v1.STATE.clear()


def new_ws(name="Northwind Travel"):
    r = client.post("/v1/workspaces", json={"name": name})
    assert r.status_code == 201
    body = r.json()
    return body["workspace"], {"X-API-Key": body["api_key"]}


def wait(job_id, headers):
    for _ in range(250):
        j = client.get(f"/v1/jobs/{job_id}", headers=headers).json()
        if j["status"] in ("done", "error"):
            return j
        time.sleep(0.02)
    raise AssertionError("job did not finish")


# ---------------------------------------------------------------- registry
def test_keys_are_hashed_and_resolve_to_their_workspace(tmp_path):
    reg = Registry(tmp_path / "r.sqlite")
    ws, key = reg.create("  Acme   Retail ")
    assert ws["name"] == "Acme Retail" and key.startswith(KEY_PREFIX) and key not in ws["key_hint"]
    assert key.encode() not in (tmp_path / "r.sqlite").read_bytes()          # only the hash is stored
    assert reg.resolve(key)["id"] == ws["id"] and reg.resolve(key + "x") is None and reg.resolve(None) is None
    new = reg.rotate_key(ws["id"])
    assert reg.resolve(key) is None and reg.resolve(new)["id"] == ws["id"]


def test_names_are_validated():
    with pytest.raises(ValueError):
        clean_name("x")
    assert clean_name("Big\n  Co") == "Big Co"


def test_every_search_is_limited_to_one_workspace():
    f = make_filter(workspace="ws_1")
    assert f.must[0].key == "workspace" and f.must[0].match.value == "ws_1"


# ---------------------------------------------------------------- API: workspace
def test_create_workspace_then_use_its_key():
    ws, h = new_ws()
    me = client.get("/v1/workspace", headers=h).json()
    assert me["id"] == ws["id"] and me["documents"] == 2
    assert client.get("/v1/workspace").status_code == 401
    assert client.get("/v1/workspace", headers={"X-API-Key": "prag_wrong"}).status_code == 401


def test_rotating_the_key_locks_out_the_old_one():
    _, h = new_ws()
    new = client.post("/v1/workspace/key", headers=h).json()["api_key"]
    assert client.get("/v1/workspace", headers=h).status_code == 401
    assert client.get("/v1/workspace", headers={"X-API-Key": new}).status_code == 200


def test_signup_can_be_closed_or_need_an_invitation(monkeypatch):
    monkeypatch.setenv("SIGNUP", "closed")
    assert client.post("/v1/workspaces", json={"name": "Acme"}).status_code == 403
    monkeypatch.setenv("SIGNUP", "token")
    monkeypatch.setenv("SIGNUP_TOKEN", "invite-123")
    assert client.post("/v1/workspaces", json={"name": "Acme"}).status_code == 403
    assert client.post("/v1/workspaces", json={"name": "Acme"}, headers={"X-Signup-Token": "invite-123"}).status_code == 201


def test_delete_workspace_removes_its_documents_and_key():
    ws, h = new_ws()
    assert client.delete("/v1/workspace", headers=h).json()["status"] == "deleted"
    v1.STATE["docs"].delete_all.assert_called_once_with(ws["id"])
    assert client.get("/v1/workspace", headers=h).status_code == 401


# ---------------------------------------------------------------- API: documents
def test_upload_runs_as_a_job_in_the_callers_workspace():
    ws, h = new_ws()
    r = client.post("/v1/documents", headers=h, files=[("files", ("Travel Policy.txt", b"Hotels up to 180 euros.", "text/plain"))])
    assert r.status_code == 202
    done = wait(r.json()["jobs"][0]["id"], h)
    assert done["status"] == "done" and done["result"]["workspace"] == ws["id"] and done["result"]["doc_id"] == "travel-policy"


def test_jobs_are_private_to_their_workspace():
    _, h1 = new_ws("Company One")
    _, h2 = new_ws("Company Two")
    job = client.post("/v1/documents/text", headers=h1, json={"title": "Note", "text": "hello"}).json()["jobs"][0]
    assert client.get(f"/v1/jobs/{job['id']}", headers=h2).status_code == 404
    assert wait(job["id"], h1)["status"] == "done"


def test_bad_uploads_are_rejected(monkeypatch):
    _, h = new_ws()
    assert client.post("/v1/documents", headers=h, files=[("files", ("x.exe", b"MZ", "application/octet-stream"))]).status_code == 415
    monkeypatch.setenv("MAX_UPLOAD_MB", "0.0001")
    assert client.post("/v1/documents", headers=h, files=[("files", ("big.txt", b"x" * 1000, "text/plain"))]).status_code == 413
    r = client.post("/v1/documents", headers=h, files=[("files", ("broken.pdf", b"not a pdf", "application/pdf"))])
    assert wait(r.json()["jobs"][0]["id"], h)["status"] == "error"


def test_private_addresses_cannot_be_imported():
    for url in ("http://127.0.0.1/admin", "http://localhost:6333/collections", "http://10.0.0.5/", "http://169.254.169.254/latest",
                "file:///etc/passwd", "ftp://example.com/x", "http://user:pw@example.com/", "http://example.com:6333/"):
        with pytest.raises(FetchError):
            check_url(url)
    _, h = new_ws()
    assert client.post("/v1/documents/url", headers=h, json={"url": "http://127.0.0.1:8765/health"}).status_code == 400


def test_url_import_is_parsed_and_titled():
    _, h = new_ws()
    page = b"<html><head><title>Refund policy | Acme</title></head><body><p>Returns within 30 days.</p></body></html>"
    with patch("precisionrag.fetch.check_url", side_effect=lambda u: u), \
         patch("precisionrag.fetch.fetch", return_value=("https://acme.example/refunds", page, ".html")):
        r = client.post("/v1/documents/url", headers=h, json={"url": "https://acme.example/refunds"})
        done = wait(r.json()["jobs"][0]["id"], h)
    assert done["status"] == "done" and done["result"]["title"] == "Refund policy | Acme"
    assert "Returns within 30 days." in done["result"]["text"]


# ---------------------------------------------------------------- API: questions
HIT = {"rank": 1, "doc_id": "ws_x/travel-policy", "title": "Travel Policy", "chunk": 1, "n_chunks": 3,
       "text": "Hotels are reimbursed up to 180 euros per night.", "score": 4.7}


def test_ask_searches_only_the_workspace_and_cites_sources():
    ws, h = new_ws()
    v1.STATE["retriever"].search.return_value.to_dict.return_value = {
        "hits": [HIT], "params": {"answerable": True}, "timings_ms": {"total": 42}}
    with patch("precisionrag.llm.complete", return_value={"text": "Up to 180 euros [1]."}) as g:
        r = client.post("/v1/ask", headers=h, json={"question": "hotel limit?"}).json()
    assert v1.STATE["retriever"].search.call_args.kwargs["workspace"] == ws["id"]
    assert r["found"] and r["answer"] == "Up to 180 euros [1]." and r["sources"][0]["document"] == "travel-policy"
    assert r["sources"][0]["part"] == 2 and g.called


def test_ask_says_not_found_without_calling_the_llm():
    _, h = new_ws()
    v1.STATE["retriever"].search.return_value.to_dict.return_value = {
        "hits": [HIT], "params": {"answerable": False, "top_score": -9.1}, "timings_ms": {"total": 40}}
    with patch("precisionrag.llm.complete") as g:
        r = client.post("/v1/ask", headers=h, json={"question": "who won the 1998 world cup?"}).json()
    assert r["found"] is False and r["answer"] is None and not g.called


def test_answers_are_rate_limited(monkeypatch):
    _, h = new_ws()
    monkeypatch.setenv("ANSWER_RATE_PER_MIN", "1")
    v1.STATE["retriever"].search.return_value.to_dict.return_value = {"hits": [], "params": {}, "timings_ms": {}}
    codes = [client.post("/v1/ask", headers=h, json={"question": "q"}).status_code for _ in range(2)]
    assert codes == [200, 429]


def test_a_bare_reference_list_after_the_answer_is_removed():
    assert v1.clean_answer("Up to 180 euros [1]. Not on weekends [2].\n\n[1]\n[2]") == "Up to 180 euros [1]. Not on weekends [2]."
    assert v1.clean_answer("Five days [1].") == "Five days [1]." and v1.clean_answer(None) is None


def test_refresh_an_imported_page():
    from unittest.mock import patch
    ws, h = new_ws()
    v1.STATE["docs"].get.return_value = [{"url": "https://example.com/faq", "title": "FAQ", "chunk": 0}]
    with patch("precisionrag.fetch.fetch", return_value=("https://example.com/faq", b"<p>New answer.</p>", ".html")):
        jobs = client.post("/v1/documents/faq/refresh", headers=h).json()["jobs"]
        done = wait(jobs[0]["id"], h)
    assert done["status"] == "done"
    args = v1.STATE["docs"].add.call_args
    assert args.args[1:4] == ("faq", "New answer.", "FAQ") and args.kwargs["url"] == "https://example.com/faq"
    v1.STATE["docs"].get.return_value = [{"title": "Notes", "chunk": 0}]
    assert client.post("/v1/documents/notes/refresh", headers=h).status_code == 400
    v1.STATE["docs"].get.return_value = []
    assert client.post("/v1/documents/nope/refresh", headers=h).status_code == 404
