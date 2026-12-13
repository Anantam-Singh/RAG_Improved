"""Pieces that let several API processes share one machine: WAL databases, jobs visible to every process."""
import time

from api.jobs import INTERRUPTED, Jobs
from precisionrag import db


def wait(jobs, jid, timeout=5):
    end = time.time() + timeout
    while time.time() < end:
        j = jobs.get(jid)
        if j["status"] in ("done", "error"):
            return j
        time.sleep(0.02)
    raise AssertionError("job did not finish")


def test_databases_use_wal(tmp_path):
    db.init(tmp_path / "x.sqlite", "CREATE TABLE IF NOT EXISTS t (a INTEGER);")
    with db.connect(tmp_path / "x.sqlite") as c:
        assert c.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        c.execute("INSERT INTO t VALUES (1)")
    with db.connect(tmp_path / "x.sqlite") as c:
        assert c.execute("SELECT count(*) FROM t").fetchone()[0] == 1


def test_job_status_is_visible_to_another_process(tmp_path):
    a, b = Jobs(path=tmp_path / "jobs.sqlite"), Jobs(path=tmp_path / "jobs.sqlite")   # two API processes
    j = a.submit("text", {"workspace": "ws_1", "name": "x"}, lambda: {"chunks": 3})
    wait(a, j["id"])
    seen = b.get(j["id"])
    assert seen["status"] == "done" and seen["result"] == {"chunks": 3} and seen["workspace"] == "ws_1"
    bad = a.submit("file", {"workspace": "ws_2"}, lambda: 1 / 0)
    assert wait(b, bad["id"])["error"].startswith("ZeroDivisionError")
    assert [r["id"] for r in b.recent(workspace="ws_1")] == [j["id"]]


def test_a_job_left_running_by_a_stopped_process_is_reported(tmp_path, monkeypatch):
    path = tmp_path / "jobs.sqlite"
    a = Jobs(path=path)
    j = {"id": "abc", "kind": "file", "status": "running", "created": time.time(), "workspace": "w"}
    a._save(j)
    monkeypatch.setattr(time, "time", lambda real=time.time: real() + 3600)
    got = Jobs(path=path).get("abc")
    assert got["status"] == "error" and got["error"] == INTERRUPTED


def test_jobs_without_a_database_still_work():
    jobs = Jobs()
    j = jobs.submit("text", {"workspace": "w"}, lambda: "ok")
    assert wait(jobs, j["id"])["result"] == "ok" and jobs.get("nope") is None


def _req(ip="1.2.3.4", fwd=None):
    from types import SimpleNamespace
    return SimpleNamespace(client=SimpleNamespace(host=ip), headers={"x-forwarded-for": fwd} if fwd else {})


def test_rate_limits_are_shared_between_processes(tmp_path, monkeypatch):
    import pytest
    from fastapi import HTTPException
    from api.security import RateLimiter
    monkeypatch.setenv("RATE_LIMIT_DB", str(tmp_path / "rl.sqlite"))
    monkeypatch.setenv("TEST_RATE", "3")
    a, b = RateLimiter("TEST_RATE", 3), RateLimiter("TEST_RATE", 3)     # the same limit in two processes
    a(_req()); b(_req()); a(_req())
    with pytest.raises(HTTPException) as e:
        b(_req())
    assert e.value.status_code == 429 and int(e.value.headers["Retry-After"]) >= 1
    a(_req("5.6.7.8"))                                                  # other people are not affected


def test_client_address_behind_a_proxy(monkeypatch):
    from api.security import client_ip
    assert client_ip(_req("10.0.0.1", "203.0.113.9, 10.0.0.1")) == "10.0.0.1"     # not trusted by default
    monkeypatch.setenv("TRUST_PROXY", "1")
    assert client_ip(_req("10.0.0.1", "203.0.113.9, 10.0.0.1")) == "203.0.113.9"
    assert client_ip(_req("10.0.0.1")) == "10.0.0.1"


def test_responses_are_compressed_but_streams_are_not():
    from fastapi.testclient import TestClient
    from api.main import app
    c = TestClient(app)
    r = c.get("/ui/app.js", headers={"Accept-Encoding": "gzip"})
    assert r.status_code == 200 and r.headers.get("content-encoding") == "gzip"
    from starlette.middleware.gzip import DEFAULT_EXCLUDED_CONTENT_TYPES
    assert "text/event-stream" in DEFAULT_EXCLUDED_CONTENT_TYPES


def test_two_processes_creating_the_collection_never_delete_it():
    from unittest.mock import MagicMock
    from precisionrag.store import Store
    s = Store.__new__(Store)
    s.collection, s.client = "workspace_docs", MagicMock()
    s.client.collection_exists.side_effect = [False, True]          # the other process won the race
    s.recreate = MagicMock(side_effect=RuntimeError("already exists"))
    s.client.get_collection.return_value.payload_schema = {}
    assert s.ensure() is False and s.recreate.call_args.kwargs == {"drop": False}


def test_per_workspace_answer_limit_and_document_quota(env, monkeypatch):  # noqa: F811
    from api import security, v1
    monkeypatch.setenv("WORKSPACE_ANSWERS_PER_MIN", "2")
    monkeypatch.setenv("ANSWER_RATE_PER_MIN", "100")
    security.workspace_answer_limit.hits.clear()
    _, h1 = new_ws()
    _, h2 = new_ws("Second Co")
    v1.STATE["retriever"].search.return_value.to_dict.return_value = {"hits": [], "params": {}, "timings_ms": {}}
    ask = lambda h: client.post("/v1/ask", headers=h, json={"question": "hello there?", "follow_ups": False})  # noqa: E731
    assert [ask(h1).status_code for _ in range(3)] == [200, 200, 429]
    assert ask(h2).status_code == 200                       # another workspace is not affected
    monkeypatch.setenv("MAX_DOCUMENTS_PER_WORKSPACE", "3")
    v1.STATE["docs"].stats.return_value = {"documents": 3}
    v1.STATE["docs"].get.side_effect = lambda wid, slug: [HIT] if slug == "handbook" else []
    full = client.post("/v1/documents/text", headers=h1, json={"title": "New notes", "text": "x"})
    assert full.status_code == 403 and "full" in full.json()["detail"]
    ok = client.post("/v1/documents/text", headers=h1, json={"title": "Handbook", "text": "new version"})
    assert ok.status_code == 202                            # a new version of an existing document is fine
    v1.STATE["docs"].get.side_effect = None


from tests.test_workspaces import HIT, client, env, new_ws  # noqa: E402,F401  (fixture)
