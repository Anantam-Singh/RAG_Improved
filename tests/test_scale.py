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
