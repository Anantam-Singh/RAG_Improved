"""Access control and abuse protection for a public deployment. Everything is off by default for local use.

    PRECISIONRAG_API_KEY=...      every write (upload, edit, delete) needs the header  X-API-Key: <key>
    PRECISIONRAG_READ_KEY=1       also require the key for search and answers
    ANSWER_RATE_PER_MIN=30        AI answers per client IP per minute (they cost LLM tokens)
    WORKSPACE_ANSWERS_PER_MIN=120 AI answers per workspace per minute, from all its users and its website widget
    MAX_DOCUMENTS_PER_WORKSPACE=5000  documents (files, notes, pages, photos) one workspace may hold; 0 = no limit
    UPLOAD_RATE_PER_MIN=20        uploads per client IP per minute
    SIGNUP=open|token|closed      who may create a workspace (token: header X-Signup-Token = SIGNUP_TOKEN)
    SIGNUP_RATE_PER_HOUR=5        new workspaces per client IP per hour

Company workspaces always need their own key (header X-API-Key); see precisionrag/workspaces.py.
"""
from __future__ import annotations

import hmac
import os
import threading
import time
from collections import defaultdict, deque

from fastapi import Header, HTTPException, Request


def _key() -> str | None:
    return os.getenv("PRECISIONRAG_API_KEY") or None


def auth_required() -> bool:
    return _key() is not None


def _check(given: str | None) -> None:
    key = _key()
    if key and not hmac.compare_digest((given or "").encode(), key.encode()):
        raise HTTPException(401, "This action needs a valid API key (header X-API-Key).")


def require_write_key(x_api_key: str | None = Header(None)) -> None:
    _check(x_api_key)


def require_read_key(x_api_key: str | None = Header(None)) -> None:
    if os.getenv("PRECISIONRAG_READ_KEY", "").lower() in ("1", "true", "yes"):
        _check(x_api_key)


def client_ip(request: Request) -> str:
    """The caller's address. Behind a reverse proxy (nginx, a load balancer) set TRUST_PROXY=1 so the address the
    proxy saw is used (X-Forwarded-For); otherwise every user would share the proxy's address and its limits."""
    if os.getenv("TRUST_PROXY", "").lower() in ("1", "true", "yes"):
        fwd = request.headers.get("x-forwarded-for", "").split(",")[0].strip()
        if fwd:
            return fwd[:64]
    return request.client.host if request.client else "unknown"


_RL_SCHEMA = """CREATE TABLE IF NOT EXISTS rate_hits (bucket TEXT NOT NULL, at REAL NOT NULL);
CREATE INDEX IF NOT EXISTS rate_hits_b ON rate_hits(bucket, at);"""


class RateLimiter:
    """Sliding window per client IP. In memory by default (one API process). Set RATE_LIMIT_DB to a SQLite file to
    share the counts between several API processes on one machine."""

    def __init__(self, env: str, default: int, window: int = 60):
        self.env, self.default, self.window = env, default, window
        self.hits: dict[str, deque] = defaultdict(deque)
        self.lock = threading.Lock()
        self._db_ready: str | None = None

    @property
    def limit(self) -> int:
        try:
            return int(os.getenv(self.env, self.default))
        except ValueError:
            return self.default

    def _refuse(self, retry: float) -> None:
        retry = max(1, int(retry))
        per = "minute" if self.window == 60 else f"{self.window // 60} minutes" if self.window < 3600 else "hour"
        raise HTTPException(429, f"Too many requests: limit is {self.limit} per {per}. Try again in {retry} s.",
                            headers={"Retry-After": str(retry)})

    def _shared(self, path: str, ip: str) -> None:
        from precisionrag import db
        if self._db_ready != path:
            db.init(path, _RL_SCHEMA)
            self._db_ready = path
        bucket, now = f"{self.env}:{ip}", time.time()
        with db.connect(path) as c:
            c.execute("BEGIN IMMEDIATE")                  # one process at a time counts and records
            c.execute("DELETE FROM rate_hits WHERE bucket = ? AND at <= ?", (bucket, now - self.window))
            n, first = c.execute("SELECT count(*), min(at) FROM rate_hits WHERE bucket = ?", (bucket,)).fetchone()
            if n >= self.limit:
                c.rollback()
                self._refuse(self.window - (now - first))
            c.execute("INSERT INTO rate_hits (bucket, at) VALUES (?, ?)", (bucket, now))

    def __call__(self, request: Request) -> None:
        self.hit(client_ip(request))

    def hit(self, ip: str) -> None:
        """Counts one request for `ip` (or any other key, such as a workspace id); 429 when over the limit."""
        if self.limit <= 0:
            return
        if path := os.getenv("RATE_LIMIT_DB"):
            return self._shared(path, ip)
        now = time.monotonic()
        with self.lock:
            q = self.hits[ip]
            while q and now - q[0] > self.window:
                q.popleft()
            if len(q) >= self.limit:
                self._refuse(self.window - (now - q[0]))
            q.append(now)


answer_limit = RateLimiter("ANSWER_RATE_PER_MIN", 30)
upload_limit = RateLimiter("UPLOAD_RATE_PER_MIN", 20)
signup_limit = RateLimiter("SIGNUP_RATE_PER_HOUR", 5, window=3600)
login_limit = RateLimiter("LOGIN_RATE_PER_MIN", 10)          # sign-in and sign-up attempts per client IP
# Per workspace, whoever asks: a website widget's visitors all have different IPs, so per-IP limits alone would let
# one busy tenant use up the shared LLM budget. Cached answers still count (they are cheap, but keep it simple).
workspace_answer_limit = RateLimiter("WORKSPACE_ANSWERS_PER_MIN", 120)


def signup_mode() -> str:
    m = os.getenv("SIGNUP", "open").lower()
    return m if m in ("open", "token", "closed") else "open"


def require_signup_allowed(x_signup_token: str | None = Header(None)) -> None:
    mode = signup_mode()
    if mode == "closed":
        raise HTTPException(403, "Creating workspaces is turned off on this server.")
    if mode == "token":
        token = os.getenv("SIGNUP_TOKEN", "")
        if not token or not hmac.compare_digest((x_signup_token or "").encode(), token.encode()):
            raise HTTPException(403, "Creating a workspace needs an invitation code.")
