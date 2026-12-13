"""Question log, feedback and insights for workspace admins: how much people ask, how often the documents answer,
which questions find nothing (what to document next) and which answers people marked as not helpful.

Questions are kept for QUESTION_LOG_DAYS days (default 90). QUESTION_LOG=off keeps no question text (only counts are
lost: feedback then cannot be given either).
"""
from __future__ import annotations

import os
import re
import secrets
import time
from collections import Counter
from pathlib import Path

from . import db

SCHEMA = """CREATE TABLE IF NOT EXISTS questions (
    id TEXT PRIMARY KEY,
    workspace TEXT NOT NULL,
    user_id TEXT,
    question TEXT NOT NULL,
    found INTEGER NOT NULL,
    cached INTEGER NOT NULL DEFAULT 0,
    sources INTEGER NOT NULL DEFAULT 0,
    ms INTEGER,
    at REAL NOT NULL,
    helpful INTEGER,
    comment TEXT
);
CREATE INDEX IF NOT EXISTS questions_ws ON questions(workspace, at);"""


def enabled() -> bool:
    return os.getenv("QUESTION_LOG", "on").lower() not in ("off", "0", "false", "no")


def _norm(q: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", q.lower()).split())


class QuestionLog:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        db.init(self.path, SCHEMA)
        self.keep_days = float(os.getenv("QUESTION_LOG_DAYS", "90"))
        with db.connect(self.path) as c:
            c.execute("DELETE FROM questions WHERE at < ?", (time.time() - self.keep_days * 86400,))

    def record(self, workspace: str, user_id: str | None, question: str, found: bool, sources: int = 0,
               ms: int | None = None, cached: bool = False) -> str | None:
        if not enabled():
            return None
        qid = "q_" + secrets.token_hex(8)
        with db.connect(self.path) as c:
            c.execute("INSERT INTO questions (id, workspace, user_id, question, found, cached, sources, ms, at) "
                      "VALUES (?,?,?,?,?,?,?,?,?)",
                      (qid, workspace, user_id, question[:2000], int(found), int(cached), sources, ms, time.time()))
        return qid

    def feedback(self, workspace: str, qid: str, helpful: bool, comment: str | None = None) -> bool:
        with db.connect(self.path) as c:
            n = c.execute("UPDATE questions SET helpful=?, comment=? WHERE id=? AND workspace=?",
                          (int(helpful), (comment or "").strip()[:1000] or None, qid, workspace)).rowcount
        return n == 1

    def forget_workspace(self, workspace: str) -> None:
        with db.connect(self.path) as c:
            c.execute("DELETE FROM questions WHERE workspace=?", (workspace,))

    def summary(self, workspace: str, days: int = 30) -> dict:
        since = time.time() - days * 86400
        with db.connect(self.path) as c:
            rows = c.execute("SELECT question, found, cached, helpful, comment, ms, at, user_id FROM questions "
                             "WHERE workspace=? AND at>=? ORDER BY at DESC", (workspace, since)).fetchall()
        asked = len(rows)
        answered = sum(r["found"] for r in rows)
        rated = [r for r in rows if r["helpful"] is not None]
        per_day = Counter(time.strftime("%Y-%m-%d", time.gmtime(r["at"])) for r in rows)
        today = time.time()
        daily = [{"day": d, "questions": per_day.get(d, 0)}
                 for d in (time.strftime("%Y-%m-%d", time.gmtime(today - i * 86400)) for i in range(days - 1, -1, -1))]
        gaps: dict[str, dict] = {}
        for r in rows:
            if not r["found"]:
                g = gaps.setdefault(_norm(r["question"]), {"question": r["question"], "times": 0, "last": r["at"]})
                g["times"] += 1
        ms = sorted(r["ms"] for r in rows if r["ms"] is not None and not r["cached"])
        return {
            "days": days, "questions": asked, "answered": answered,
            "answer_rate": round(answered / asked, 3) if asked else None,
            "people": len({r["user_id"] for r in rows if r["user_id"]}),
            "from_cache": sum(r["cached"] for r in rows),
            "helpful": sum(1 for r in rated if r["helpful"]), "not_helpful": sum(1 for r in rated if not r["helpful"]),
            "median_ms": ms[len(ms) // 2] if ms else None,
            "daily": daily,
            "unanswered": sorted(gaps.values(), key=lambda g: (-g["times"], -g["last"]))[:20],
            "not_helpful_answers": [{"question": r["question"], "comment": r["comment"], "at": r["at"]}
                                    for r in rated if not r["helpful"]][:20],
        }
