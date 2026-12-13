"""People, sign-in sessions, workspace membership and invitations.

* Passwords are hashed with scrypt (random salt per user); sign-in tokens and invitation tokens are stored only as
  SHA-256 hashes, so a copy of the database does not let anyone sign in.
* Roles per workspace: viewer (read and ask) < editor (also add and delete documents) < admin (also members, invites,
  the API key, renaming and deleting the workspace). A workspace always keeps at least one admin.
* Everything lives in the same SQLite file as the workspace registry (data/workspaces.sqlite).
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import re
import secrets
import sqlite3
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path

from . import db

ROLES = ("viewer", "editor", "admin")
RANK = {r: i for i, r in enumerate(ROLES)}
SESSION_DAYS = 30
SESSION_PREFIX, INVITE_PREFIX, RESET_PREFIX = "sess_", "inv_", "rst_"
RESET_MINUTES = 60
_lock = threading.Lock()
_EMAIL = re.compile(r"^[^@\s]{1,64}@[^@\s]{1,190}\.[^@\s]{2,}$")

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id TEXT PRIMARY KEY, email TEXT NOT NULL UNIQUE COLLATE NOCASE, name TEXT NOT NULL,
    pw TEXT NOT NULL, created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS sessions (
    token_hash TEXT PRIMARY KEY, user_id TEXT NOT NULL, created_at TEXT NOT NULL, expires_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS members (
    workspace_id TEXT NOT NULL, user_id TEXT NOT NULL, role TEXT NOT NULL, created_at TEXT NOT NULL,
    PRIMARY KEY (workspace_id, user_id));
CREATE TABLE IF NOT EXISTS invites (
    id TEXT PRIMARY KEY, token_hash TEXT NOT NULL UNIQUE, workspace_id TEXT NOT NULL, role TEXT NOT NULL,
    created_by TEXT, created_at TEXT NOT NULL, expires_at TEXT NOT NULL, uses INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS resets (
    token_hash TEXT PRIMARY KEY, user_id TEXT NOT NULL, expires_at TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS members_by_user ON members (user_id);
"""


class AccountError(ValueError):
    """A problem the person can fix (shown to them as is)."""


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(t: datetime) -> str:
    return t.isoformat(timespec="seconds")


def _sha(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def hash_password(pw: str, salt: bytes | None = None) -> str:
    salt = salt or secrets.token_bytes(16)
    dk = hashlib.scrypt(pw.encode(), salt=salt, n=2**14, r=8, p=1, dklen=32)
    return "scrypt$16384$8$1$" + base64.b64encode(salt).decode() + "$" + base64.b64encode(dk).decode()


def check_password(pw: str, stored: str) -> bool:
    try:
        _, n, r, p, salt, dk = stored.split("$")
        got = hashlib.scrypt(pw.encode(), salt=base64.b64decode(salt), n=int(n), r=int(r), p=int(p), dklen=32)
        return hmac.compare_digest(got, base64.b64decode(dk))
    except (ValueError, TypeError):
        return False


_DUMMY = hash_password("timing-equaliser")


def clean_email(email: str) -> str:
    email = (email or "").strip().lower()
    if not _EMAIL.match(email):
        raise AccountError("Enter a valid email address.")
    return email


def check_new_password(pw: str, email: str = "") -> None:
    if len(pw or "") < 8:
        raise AccountError("Use a password of at least 8 characters.")
    if len(pw) > 200:
        raise AccountError("That password is too long (200 characters at most).")
    if email and pw.lower() == email.lower():
        raise AccountError("Your password can't be your email address.")


def clean_person(name: str) -> str:
    name = re.sub(r"\s+", " ", name or "").strip()
    if not 1 <= len(name) <= 80:
        raise AccountError("Enter your name (up to 80 characters).")
    return name


class Accounts:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        db.init(self.path, SCHEMA)

    def _conn(self):
        return db.connect(self.path)

    @staticmethod
    def _user(row) -> dict:
        return {"id": row["id"], "email": row["email"], "name": row["name"], "created_at": row["created_at"]}

    # ------------------------------------------------------------------ people
    def create_user(self, email: str, password: str, name: str) -> dict:
        email, name = clean_email(email), clean_person(name)
        check_new_password(password, email)
        uid = "u_" + secrets.token_hex(8)
        try:
            with _lock, self._conn() as c:
                c.execute("INSERT INTO users (id, email, name, pw, created_at) VALUES (?,?,?,?,?)",
                          (uid, email, name, hash_password(password), _iso(_now())))
        except sqlite3.IntegrityError:
            raise AccountError("An account with this email already exists. Sign in instead.")
        return self.user(uid)

    def user(self, uid: str) -> dict | None:
        with self._conn() as c:
            row = c.execute("SELECT * FROM users WHERE id=?", (uid,)).fetchone()
        return self._user(row) if row else None

    def authenticate(self, email: str, password: str) -> dict | None:
        with self._conn() as c:
            row = c.execute("SELECT * FROM users WHERE email=?", ((email or "").strip().lower(),)).fetchone()
        if row is None:
            check_password(password or "", _DUMMY)          # same work either way: no "which emails exist" timing
            return None
        return self._user(row) if check_password(password or "", row["pw"]) else None

    def update_user(self, uid: str, name: str | None = None, password: str | None = None,
                    current_password: str | None = None, keep_session: str | None = None) -> dict:
        with self._conn() as c:
            row = c.execute("SELECT * FROM users WHERE id=?", (uid,)).fetchone()
        if row is None:
            raise AccountError("Account not found.")
        with _lock, self._conn() as c:
            if name is not None:
                c.execute("UPDATE users SET name=? WHERE id=?", (clean_person(name), uid))
            if password is not None:
                if not check_password(current_password or "", row["pw"]):
                    raise AccountError("Your current password is not correct.")
                check_new_password(password, row["email"])
                c.execute("UPDATE users SET pw=? WHERE id=?", (hash_password(password), uid))
                # every other device is signed out
                c.execute("DELETE FROM sessions WHERE user_id=? AND token_hash<>?", (uid, _sha(keep_session or "")))
        return self.user(uid)

    def delete_user(self, uid: str) -> None:
        for ws in self.workspaces_of(uid):
            if ws["role"] == "admin" and self.admin_count(ws["id"]) == 1 and len(self.members(ws["id"])) > 1:
                raise AccountError(f"You are the only admin of “{ws['name']}”. Make someone else admin first, "
                                   "or delete the workspace.")
        with _lock, self._conn() as c:
            c.execute("DELETE FROM sessions WHERE user_id=?", (uid,))
            c.execute("DELETE FROM members WHERE user_id=?", (uid,))
            c.execute("DELETE FROM users WHERE id=?", (uid,))

    # ------------------------------------------------------------------ sessions
    def start_session(self, uid: str) -> str:
        token = SESSION_PREFIX + secrets.token_urlsafe(32)
        now = _now()
        with _lock, self._conn() as c:
            c.execute("INSERT INTO sessions VALUES (?,?,?,?)", (_sha(token), uid, _iso(now), _iso(now + timedelta(days=SESSION_DAYS))))
            c.execute("DELETE FROM sessions WHERE expires_at < ?", (_iso(now),))
        return token

    def session_user(self, token: str | None) -> dict | None:
        if not token or not token.startswith(SESSION_PREFIX):
            return None
        with self._conn() as c:
            row = c.execute("SELECT u.* FROM sessions s JOIN users u ON u.id = s.user_id "
                            "WHERE s.token_hash=? AND s.expires_at > ?", (_sha(token), _iso(_now()))).fetchone()
        return self._user(row) if row else None

    def end_session(self, token: str) -> None:
        with _lock, self._conn() as c:
            c.execute("DELETE FROM sessions WHERE token_hash=?", (_sha(token or ""),))

    # ------------------------------------------------------------------ password reset
    def create_reset(self, email: str) -> tuple[dict, str] | None:
        """A one-time reset token for this email's account, valid for an hour; None if there is no such account.
        A new request replaces any earlier token."""
        try:
            email = clean_email(email)
        except AccountError:
            return None
        with self._conn() as c:
            row = c.execute("SELECT * FROM users WHERE email=?", (email,)).fetchone()
        if row is None:
            return None
        token, now = RESET_PREFIX + secrets.token_urlsafe(32), _now()
        with _lock, self._conn() as c:
            c.execute("DELETE FROM resets WHERE user_id=? OR expires_at < ?", (row["id"], _iso(now)))
            c.execute("INSERT INTO resets VALUES (?,?,?)",
                      (_sha(token), row["id"], _iso(now + timedelta(minutes=RESET_MINUTES))))
        return self._user(row), token

    def reset_password(self, token: str, password: str) -> dict:
        """Sets a new password with a reset token (used once) and signs out every device."""
        with self._conn() as c:
            row = c.execute("SELECT u.* FROM resets r JOIN users u ON u.id = r.user_id WHERE r.token_hash=? "
                            "AND r.expires_at > ?", (_sha(token or ""), _iso(_now()))).fetchone()
        if row is None:
            raise AccountError("This reset link has expired or was already used. Ask for a new one.")
        check_new_password(password, row["email"])
        with _lock, self._conn() as c:
            c.execute("UPDATE users SET pw=? WHERE id=?", (hash_password(password), row["id"]))
            c.execute("DELETE FROM resets WHERE user_id=?", (row["id"],))
            c.execute("DELETE FROM sessions WHERE user_id=?", (row["id"],))
        return self._user(row)

    # ------------------------------------------------------------------ membership
    def add_member(self, wid: str, uid: str, role: str) -> None:
        if role not in RANK:
            raise AccountError("Unknown role.")
        with _lock, self._conn() as c:
            old = c.execute("SELECT role FROM members WHERE workspace_id=? AND user_id=?", (wid, uid)).fetchone()
            if old is None:
                c.execute("INSERT INTO members VALUES (?,?,?,?)", (wid, uid, role, _iso(_now())))
            elif RANK[role] > RANK[old["role"]]:     # joining again never lowers a role
                c.execute("UPDATE members SET role=? WHERE workspace_id=? AND user_id=?", (role, wid, uid))

    def role(self, wid: str, uid: str) -> str | None:
        with self._conn() as c:
            row = c.execute("SELECT role FROM members WHERE workspace_id=? AND user_id=?", (wid, uid)).fetchone()
        return row["role"] if row else None

    def members(self, wid: str) -> list[dict]:
        with self._conn() as c:
            rows = c.execute("SELECT u.id, u.name, u.email, m.role, m.created_at FROM members m JOIN users u "
                             "ON u.id = m.user_id WHERE m.workspace_id=? ORDER BY m.created_at", (wid,)).fetchall()
        return [dict(r) for r in rows]

    def admin_count(self, wid: str) -> int:
        with self._conn() as c:
            return c.execute("SELECT COUNT(*) FROM members WHERE workspace_id=? AND role='admin'", (wid,)).fetchone()[0]

    def set_role(self, wid: str, uid: str, role: str) -> None:
        if role not in RANK:
            raise AccountError("Unknown role.")
        cur = self.role(wid, uid)
        if cur is None:
            raise AccountError("That person is not a member of this workspace.")
        if cur == "admin" and role != "admin" and self.admin_count(wid) == 1:
            raise AccountError("A workspace needs at least one admin. Make someone else admin first.")
        with _lock, self._conn() as c:
            c.execute("UPDATE members SET role=? WHERE workspace_id=? AND user_id=?", (role, wid, uid))

    def remove_member(self, wid: str, uid: str) -> None:
        if self.role(wid, uid) == "admin" and self.admin_count(wid) == 1:
            raise AccountError("A workspace needs at least one admin. Make someone else admin first.")
        with _lock, self._conn() as c:
            c.execute("DELETE FROM members WHERE workspace_id=? AND user_id=?", (wid, uid))

    def workspaces_of(self, uid: str) -> list[dict]:
        with self._conn() as c:
            rows = c.execute("SELECT w.id, w.name, m.role FROM members m JOIN workspaces w ON w.id = m.workspace_id "
                             "WHERE m.user_id=? ORDER BY w.name COLLATE NOCASE", (uid,)).fetchall()
        return [dict(r) for r in rows]

    def forget_workspace(self, wid: str) -> None:
        with _lock, self._conn() as c:
            c.execute("DELETE FROM members WHERE workspace_id=?", (wid,))
            c.execute("DELETE FROM invites WHERE workspace_id=?", (wid,))

    # ------------------------------------------------------------------ invitations
    def create_invite(self, wid: str, role: str, by: str | None, days: int = 7) -> tuple[dict, str]:
        if role not in RANK:
            raise AccountError("Unknown role.")
        token, iid, now = INVITE_PREFIX + secrets.token_urlsafe(24), "i_" + secrets.token_hex(6), _now()
        with _lock, self._conn() as c:
            c.execute("INSERT INTO invites (id, token_hash, workspace_id, role, created_by, created_at, expires_at) "
                      "VALUES (?,?,?,?,?,?,?)", (iid, _sha(token), wid, role, by, _iso(now),
                                                 _iso(now + timedelta(days=max(1, min(days, 30))))))
        return self.invites(wid, iid)[0], token

    def invites(self, wid: str, only: str | None = None) -> list[dict]:
        q = "SELECT id, role, created_at, expires_at, uses FROM invites WHERE workspace_id=? AND expires_at > ?"
        args: list = [wid, _iso(_now())]
        if only:
            q += " AND id=?"
            args.append(only)
        with self._conn() as c:
            return [dict(r) for r in c.execute(q + " ORDER BY created_at DESC", args).fetchall()]

    def revoke_invite(self, wid: str, iid: str) -> bool:
        with _lock, self._conn() as c:
            return c.execute("DELETE FROM invites WHERE workspace_id=? AND id=?", (wid, iid)).rowcount > 0

    def invite(self, token: str | None) -> dict | None:
        if not token or not token.startswith(INVITE_PREFIX):
            return None
        with self._conn() as c:
            row = c.execute("SELECT i.id, i.workspace_id, i.role, i.expires_at, w.name FROM invites i JOIN workspaces w "
                            "ON w.id = i.workspace_id WHERE i.token_hash=? AND i.expires_at > ?",
                            (_sha(token), _iso(_now()))).fetchone()
        return dict(row) if row else None

    def accept_invite(self, token: str, uid: str) -> dict:
        inv = self.invite(token)
        if inv is None:
            raise AccountError("This invitation link has expired or was withdrawn. Ask for a new one.")
        self.add_member(inv["workspace_id"], uid, inv["role"])
        with _lock, self._conn() as c:
            c.execute("UPDATE invites SET uses = uses + 1 WHERE id=?", (inv["id"],))
        return {"id": inv["workspace_id"], "name": inv["name"], "role": self.role(inv["workspace_id"], uid)}
