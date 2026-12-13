"""Background ingestion jobs: an upload returns at once; parsing, chunking and embedding run on worker threads
(one by default, so writes are serialised and two versions of one document never interleave). Poll GET /v1/jobs/{id}.

With a database path, job status is kept in SQLite: any API process can report on any job (several workers behind one
port), status survives a restart, and a job a stopped process left unfinished is reported as interrupted instead of
staying "running" for ever. Without one (tests), status lives in memory.
"""
from __future__ import annotations

import json
import os
import threading
import time
import traceback
import uuid
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

from precisionrag import db

KEEP = 300                      # in memory: most recent jobs kept
KEEP_DAYS = 7                   # in the database
STALE_AFTER = 30 * 60           # a job not updated for this long was left behind by a stopped process

SCHEMA = """CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    workspace TEXT,
    status TEXT NOT NULL,
    created REAL NOT NULL,
    updated REAL NOT NULL,
    data TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS jobs_ws ON jobs(workspace, created);"""

INTERRUPTED = "The server stopped before this finished. Add it again."


class Jobs:
    def __init__(self, workers: int | None = None, path: str | Path | None = None):
        workers = workers or int(os.getenv("INGEST_WORKERS", "1"))
        self.pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="ingest")
        self.jobs: OrderedDict[str, dict] = OrderedDict()
        self.lock = threading.Lock()
        self.path = Path(path) if path else None
        if self.path:
            db.init(self.path, SCHEMA)
            self._cleanup()

    # ------------------------------------------------------------------ storage
    def _save(self, job: dict) -> None:
        if not self.path:
            return
        with db.connect(self.path) as c:
            c.execute("INSERT INTO jobs (id, workspace, status, created, updated, data) VALUES (?,?,?,?,?,?) "
                      "ON CONFLICT(id) DO UPDATE SET status=excluded.status, updated=excluded.updated, data=excluded.data",
                      (job["id"], job.get("workspace"), job["status"], job["created"], time.time(),
                       json.dumps(self.public(job), default=str)))

    def _load(self, job_id: str) -> dict | None:
        with db.connect(self.path) as c:
            r = c.execute("SELECT status, updated, data FROM jobs WHERE id = ?", (job_id,)).fetchone()
        return self._row(r) if r else None

    @staticmethod
    def _row(r) -> dict:
        job = json.loads(r["data"])
        if r["status"] in ("queued", "running") and time.time() - r["updated"] > STALE_AFTER:
            job.update(status="error", error=INTERRUPTED)
        return job

    def _cleanup(self) -> None:
        with db.connect(self.path) as c:
            c.execute("DELETE FROM jobs WHERE created < ?", (time.time() - KEEP_DAYS * 86400,))

    # ------------------------------------------------------------------ API
    def submit(self, kind: str, info: dict, fn: Callable[[], dict]) -> dict:
        job = {"id": uuid.uuid4().hex[:12], "kind": kind, "status": "queued", "created": time.time(), **info}
        with self.lock:
            self.jobs[job["id"]] = job
            while len(self.jobs) > KEEP:
                self.jobs.popitem(last=False)
        self._save(job)

        def run():
            job.update(status="running", started=time.time())
            self._save(job)
            try:
                job.update(status="done", result=fn())
            except Exception as e:      # reported to the user; the server keeps running
                job.update(status="error", error=f"{type(e).__name__}: {e}", trace=traceback.format_exc(limit=3))
            job["finished"] = time.time()
            try:
                self._save(job)
            except Exception:           # a full disk must not hide the result from this process
                pass

        self.pool.submit(run)
        return self.public(job)

    def get(self, job_id: str) -> dict | None:
        job = self.jobs.get(job_id)
        if job:
            return self.public(job)
        return self._load(job_id) if self.path else None

    def recent(self, n: int = 50, workspace: str | None = None) -> list[dict]:
        if self.path:
            q, args = "SELECT status, updated, data FROM jobs", []
            if workspace:
                q, args = q + " WHERE workspace = ?", [workspace]
            with db.connect(self.path) as c:
                rows = c.execute(q + " ORDER BY created DESC LIMIT ?", (*args, n)).fetchall()
            return [self._row(r) for r in rows]
        with self.lock:
            jobs = [j for j in self.jobs.values() if not workspace or j.get("workspace") == workspace]
            return [self.public(j) for j in reversed(jobs[-n:])]

    @staticmethod
    def public(job: dict) -> dict:
        return {k: v for k, v in job.items() if k != "trace"}
