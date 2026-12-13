"""Workspaces: one per company (or team). Each has its own API key and sees only its own documents.

Isolation: all companies share one Qdrant collection, and every chunk carries `workspace` (a tenant-indexed payload
field). Every read adds a `workspace = <id>` condition inside Qdrant's search, and point IDs include the workspace id,
so one company can never read, overwrite or delete another's documents.

API keys are shown once. Only a SHA-256 hash and a short prefix are stored (SQLite, data/workspaces.sqlite).
People, their sign-ins and their roles in each workspace are in precisionrag/accounts.py (same database).
"""
from __future__ import annotations

import hashlib
import os
import re
import secrets
import threading
from datetime import datetime, timezone
from pathlib import Path

from qdrant_client import models

from . import db
from .config import ROOT, get_settings
from .store import Store
from .updates import Updater

_lock = threading.Lock()
KEY_PREFIX = "prag_"
SCHEMA = """CREATE TABLE IF NOT EXISTS workspaces (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    key_hash TEXT NOT NULL UNIQUE,
    key_hint TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS api_keys (
    id TEXT PRIMARY KEY,
    workspace_id TEXT NOT NULL,
    name TEXT NOT NULL,
    key_hash TEXT NOT NULL UNIQUE,
    key_hint TEXT NOT NULL,
    role TEXT NOT NULL,
    origins TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    last_used_at TEXT
);
CREATE INDEX IF NOT EXISTS api_keys_ws ON api_keys(workspace_id);"""
KEY_ROLES = ("viewer", "editor", "admin")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _hash(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


def _new_key() -> str:
    return KEY_PREFIX + secrets.token_urlsafe(32)


def clean_name(name: str) -> str:
    name = re.sub(r"\s+", " ", (name or "")).strip()
    if not 2 <= len(name) <= 80:
        raise ValueError("workspace name must be 2 to 80 characters")
    return name


class Registry:
    """Workspace records and API keys."""

    def __init__(self, path: str | Path | None = None):
        p = Path(path or os.getenv("WORKSPACES_DB") or get_settings()["paths"].get("workspaces", "data/workspaces.sqlite"))
        self.path = p if p.is_absolute() else ROOT / p
        self.path.parent.mkdir(parents=True, exist_ok=True)
        db.init(self.path, SCHEMA)
        self._migrate()
        from .accounts import Accounts
        self.accounts = Accounts(self.path)        # people, sign-ins, members and invitations (same database)

    def _conn(self):
        return db.connect(self.path)

    @staticmethod
    def _public(row) -> dict:
        return {"id": row["id"], "name": row["name"], "key_hint": row["key_hint"], "created_at": row["created_at"]}

    def create(self, name: str) -> tuple[dict, str]:
        name, key, wid = clean_name(name), _new_key(), "ws_" + secrets.token_hex(6)
        with _lock, self._conn() as c:
            c.execute("INSERT INTO workspaces (id, name, key_hash, key_hint, created_at) VALUES (?,?,?,?,?)",
                      (wid, name, _hash(key), key[:9] + "…" + key[-4:], _now()))
        return self.get(wid), key

    def get(self, wid: str) -> dict | None:
        with self._conn() as c:
            row = c.execute("SELECT * FROM workspaces WHERE id=?", (wid,)).fetchone()
        return self._public(row) if row else None

    def resolve(self, key: str | None) -> dict | None:
        """API key → workspace, or None. Looks up the hash, so the key itself is never stored or compared."""
        if not key or not key.startswith(KEY_PREFIX):
            return None
        with self._conn() as c:
            row = c.execute("SELECT * FROM workspaces WHERE key_hash=?", (_hash(key),)).fetchone()
        return self._public(row) if row else None

    def _migrate(self) -> None:
        with self._conn() as c:
            cols = {r["name"] for r in c.execute("PRAGMA table_info(workspaces)")}
            if "content_version" not in cols:
                try:
                    c.execute("ALTER TABLE workspaces ADD COLUMN content_version INTEGER NOT NULL DEFAULT 0")
                except Exception:      # another process added it at the same moment
                    pass

    def bump(self, wid: str) -> None:
        """A document was added, changed or deleted: cached answers for this workspace no longer apply."""
        with self._conn() as c:
            c.execute("UPDATE workspaces SET content_version = content_version + 1 WHERE id=?", (wid,))

    def content_version(self, wid: str) -> int:
        with self._conn() as c:
            row = c.execute("SELECT content_version FROM workspaces WHERE id=?", (wid,)).fetchone()
        return row[0] if row else -1

    def rename(self, wid: str, name: str) -> dict:
        with _lock, self._conn() as c:
            c.execute("UPDATE workspaces SET name=? WHERE id=?", (clean_name(name), wid))
        return self.get(wid)

    def rotate_key(self, wid: str) -> str:
        """Issues a new key; the old one stops working immediately."""
        key = _new_key()
        with _lock, self._conn() as c:
            c.execute("UPDATE workspaces SET key_hash=?, key_hint=? WHERE id=?", (_hash(key), key[:9] + "…" + key[-4:], wid))
        return key

    def delete(self, wid: str) -> None:
        self.accounts.forget_workspace(wid)
        with _lock, self._conn() as c:
            c.execute("DELETE FROM api_keys WHERE workspace_id=?", (wid,))
            c.execute("DELETE FROM workspaces WHERE id=?", (wid,))

    # ------------------------------------------------------------------ extra API keys, each with a role
    @staticmethod
    def _key_public(row) -> dict:
        return {"id": row["id"], "name": row["name"], "role": row["role"], "key_hint": row["key_hint"],
                "origins": [o for o in (row["origins"] or "").split(" ") if o], "created_at": row["created_at"],
                "last_used_at": row["last_used_at"]}

    def create_key(self, wid: str, name: str, role: str = "viewer", origins: list[str] | None = None) -> tuple[dict, str]:
        """A named key limited to a role: e.g. a viewer key for a help-desk bot can ask but never change documents.
        `origins` (https://site.example) limits which websites may use it from a browser (the chat widget)."""
        name = re.sub(r"\s+", " ", name or "").strip()
        if not 1 <= len(name) <= 60:
            raise ValueError("give the key a name of 1 to 60 characters")
        if role not in KEY_ROLES:
            raise ValueError(f"role must be one of {', '.join(KEY_ROLES)}")
        clean = []
        for o in origins or []:
            o = o.strip().rstrip("/").lower()
            if not re.fullmatch(r"https?://[a-z0-9.-]+(:\d{1,5})?", o):
                raise ValueError(f"{o or 'an empty value'} is not a website origin like https://www.example.com")
            clean.append(o)
        if clean and role != "viewer":
            raise ValueError("a key used on websites is visible to visitors, so it can only be a viewer key")
        key, kid = _new_key(), "key_" + secrets.token_hex(6)
        with _lock, self._conn() as c:
            c.execute("INSERT INTO api_keys (id, workspace_id, name, key_hash, key_hint, role, origins, created_at) "
                      "VALUES (?,?,?,?,?,?,?,?)", (kid, wid, name, _hash(key), key[:9] + "…" + key[-4:], role,
                                                   " ".join(clean), _now()))
            row = c.execute("SELECT * FROM api_keys WHERE id=?", (kid,)).fetchone()
        return self._key_public(row), key

    def keys(self, wid: str) -> list[dict]:
        with self._conn() as c:
            rows = c.execute("SELECT * FROM api_keys WHERE workspace_id=? ORDER BY created_at", (wid,)).fetchall()
        return [self._key_public(r) for r in rows]

    def revoke_key(self, wid: str, kid: str) -> bool:
        with _lock, self._conn() as c:
            return c.execute("DELETE FROM api_keys WHERE id=? AND workspace_id=?", (kid, wid)).rowcount == 1

    def resolve_key(self, key: str | None) -> tuple[dict, str, dict | None] | None:
        """Any API key → (workspace, role, key info). The workspace's main key is an admin key (key info None)."""
        if not key or not key.startswith(KEY_PREFIX):
            return None
        ws = self.resolve(key)
        if ws:
            return ws, "admin", None
        with self._conn() as c:
            row = c.execute("SELECT * FROM api_keys WHERE key_hash=?", (_hash(key),)).fetchone()
        if row is None:
            return None
        ws = self.get(row["workspace_id"])
        if ws is None:
            return None
        now = _now()
        if not row["last_used_at"] or row["last_used_at"][:13] != now[:13]:     # at most one write an hour
            with self._conn() as c:
                c.execute("UPDATE api_keys SET last_used_at=? WHERE id=?", (now, row["id"]))
        return ws, row["role"], self._key_public(row)

    def count(self) -> int:
        with self._conn() as c:
            return c.execute("SELECT COUNT(*) FROM workspaces").fetchone()[0]


def merge_overlap(a: str, b: str, max_words: int = 80) -> str:
    """Joins two consecutive parts, dropping the words they share (parts overlap by design)."""
    if not a:
        return b
    aw, bw = a.split(), b.split()
    for n in range(min(max_words, len(aw), len(bw)), 4, -1):
        if aw[-n:] == bw[:n]:
            return a + " " + " ".join(bw[n:])
    return a + "\n" + b


class WorkspaceDocs:
    """A workspace's documents inside the shared collection. Document ids are short slugs inside a workspace; the
    stored doc_id is "<workspace>/<slug>", which makes point IDs unique per workspace."""

    def __init__(self, store: Store):
        self.store = store
        self.updater = Updater(store)

    @staticmethod
    def key(wid: str, slug: str) -> str:
        return f"{wid}/{slug}"

    def _flt(self, wid: str, **more) -> models.Filter:
        must = [models.FieldCondition(key="workspace", match=models.MatchValue(value=wid))]
        must += [models.FieldCondition(key=k, match=models.MatchValue(value=v)) for k, v in more.items()]
        return models.Filter(must=must)

    def add(self, wid: str, slug: str, text: str, title: str, filename: str | None = None, source: str = "upload",
            url: str | None = None) -> dict:
        r = self.updater.upsert_document(text, doc_id=self.key(wid, slug), title=title, filename=filename,
                                         source=source, corpus="internal", context_title=True,
                                         extra={"workspace": wid, "slug": slug, **({"url": url} if url else {})})
        return {**r, "doc_id": slug}

    def list(self, wid: str, limit: int = 1000) -> list[dict]:
        pts, _ = self.store.client.scroll(self.store.collection, scroll_filter=self._flt(wid, chunk=0), limit=limit,
                                          with_payload=True, with_vectors=False)
        rows = [{"id": p.payload.get("slug"), "title": p.payload.get("title") or p.payload.get("slug"),
                 "filename": p.payload.get("filename"), "url": p.payload.get("url"), "source": p.payload.get("source"),
                 "version": p.payload.get("version", 1), "updated_at": p.payload.get("updated_at"),
                 "parts": p.payload.get("n_chunks", 1), "topic": p.payload.get("topic"),
                 "preview": (p.payload.get("text") or "")[:240]} for p in pts]
        return sorted(rows, key=lambda r: r["updated_at"] or "", reverse=True)

    def get(self, wid: str, slug: str) -> list[dict]:
        pts, _ = self.store.client.scroll(self.store.collection, scroll_filter=self._flt(wid, slug=slug), limit=2000,
                                          with_payload=True, with_vectors=False)
        return sorted((p.payload for p in pts), key=lambda p: p.get("chunk", 0))

    def window(self, wid: str, slug: str, chunk: int, radius: int = 1) -> str:
        """A part together with its neighbours (overlap removed): more context for the answer than the part alone."""
        want = list(range(max(0, chunk - radius), chunk + radius + 1))
        pts, _ = self.store.client.scroll(self.store.collection, limit=len(want), with_payload=["chunk", "text"],
                                          with_vectors=False, scroll_filter=models.Filter(must=[
                                              models.FieldCondition(key="workspace", match=models.MatchValue(value=wid)),
                                              models.FieldCondition(key="slug", match=models.MatchValue(value=slug)),
                                              models.FieldCondition(key="chunk", match=models.MatchAny(any=want))]))
        text = ""
        for p in sorted(pts, key=lambda p: p.payload.get("chunk", 0)):
            text = merge_overlap(text, p.payload.get("text") or "")
        return text

    def delete(self, wid: str, slug: str) -> dict:
        r = self.updater.delete(self.key(wid, slug))
        return {**r, "doc_id": slug}

    def delete_all(self, wid: str) -> None:
        self.store.client.delete(self.store.collection, wait=True,
                                 points_selector=models.FilterSelector(filter=self._flt(wid)))

    def stats(self, wid: str) -> dict:
        c = self.store.client
        return {"documents": c.count(self.store.collection, count_filter=self._flt(wid, chunk=0), exact=True).count,
                "parts": c.count(self.store.collection, count_filter=self._flt(wid), exact=True).count}
