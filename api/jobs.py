"""Background ingestion jobs: an upload returns at once; parsing, chunking and embedding run on one worker thread
(writes are serialised, so two versions of one document can never interleave). Poll GET /jobs/{id} for progress."""
from __future__ import annotations

import threading
import time
import traceback
import uuid
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from typing import Callable

KEEP = 300


class Jobs:
    def __init__(self, workers: int = 1):
        self.pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="ingest")
        self.jobs: OrderedDict[str, dict] = OrderedDict()
        self.lock = threading.Lock()

    def submit(self, kind: str, info: dict, fn: Callable[[], dict]) -> dict:
        job = {"id": uuid.uuid4().hex[:12], "kind": kind, "status": "queued", "created": time.time(), **info}
        with self.lock:
            self.jobs[job["id"]] = job
            while len(self.jobs) > KEEP:
                self.jobs.popitem(last=False)

        def run():
            job.update(status="running", started=time.time())
            try:
                job.update(status="done", result=fn())
            except Exception as e:      # reported to the user; the server keeps running
                job.update(status="error", error=f"{type(e).__name__}: {e}", trace=traceback.format_exc(limit=3))
            job["finished"] = time.time()

        self.pool.submit(run)
        return self.public(job)

    def get(self, job_id: str) -> dict | None:
        job = self.jobs.get(job_id)
        return self.public(job) if job else None

    def recent(self, n: int = 50) -> list[dict]:
        with self.lock:
            return [self.public(j) for j in reversed(list(self.jobs.values())[-n:])]

    @staticmethod
    def public(job: dict) -> dict:
        return {k: v for k, v in job.items() if k != "trace"}
