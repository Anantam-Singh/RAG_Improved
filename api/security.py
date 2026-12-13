"""Access control and abuse protection for a public deployment. Everything is off by default for local use.

    PRECISIONRAG_API_KEY=...      every write (upload, edit, delete) needs the header  X-API-Key: <key>
    PRECISIONRAG_READ_KEY=1       also require the key for search and answers
    ANSWER_RATE_PER_MIN=30        AI answers per client IP per minute (they cost LLM tokens)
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


class RateLimiter:
    """Sliding window per client IP, in memory (one API process; use a shared store when scaling out)."""

    def __init__(self, env: str, default: int, window: int = 60):
        self.env, self.default, self.window = env, default, window
        self.hits: dict[str, deque] = defaultdict(deque)
        self.lock = threading.Lock()

    @property
    def limit(self) -> int:
        try:
            return int(os.getenv(self.env, self.default))
        except ValueError:
            return self.default

    def __call__(self, request: Request) -> None:
        if self.limit <= 0:
            return
        ip = request.client.host if request.client else "unknown"
        now = time.monotonic()
        with self.lock:
            q = self.hits[ip]
            while q and now - q[0] > self.window:
                q.popleft()
            if len(q) >= self.limit:
                retry = max(1, int(self.window - (now - q[0])))
                per = "minute" if self.window == 60 else f"{self.window // 60} minutes" if self.window < 3600 else "hour"
                raise HTTPException(429, f"Too many requests: limit is {self.limit} per {per}. Try again in {retry} s.",
                                    headers={"Retry-After": str(retry)})
            q.append(now)


answer_limit = RateLimiter("ANSWER_RATE_PER_MIN", 30)
upload_limit = RateLimiter("UPLOAD_RATE_PER_MIN", 20)
signup_limit = RateLimiter("SIGNUP_RATE_PER_HOUR", 5, window=3600)
login_limit = RateLimiter("LOGIN_RATE_PER_MIN", 10)          # sign-in and sign-up attempts per client IP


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
