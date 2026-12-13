"""Grounded answer generation: an LLM answers ONLY from the retrieved passages and cites them as [1]..[5].

Also: follow-up questions ("and for express shipping?") are rewritten into a standalone question before searching,
using the last turns of the conversation, so the search engine sees what the person actually means.
It uses a different Groq model than the RAGAS judge, so it never eats into the judge's daily quota.
"""
from __future__ import annotations

import re

from .groq_quota import available_keys  # noqa: F401  (re-exported: /config uses it)
from . import llm

SYSTEM = ("You answer questions using ONLY the numbered passages provided. Cite the passages you use like [1] or [2]. "
          "If the passages do not contain the answer, say exactly: \"The retrieved passages do not contain the answer.\" "
          "Answer in at most 3 sentences.")

SYSTEM_CHAT = ("You are a company's knowledge assistant. Answer using ONLY the numbered passages provided; earlier turns "
               "are context for what the user means, not a source of facts. Cite every fact like [1] or [2]. If the "
               "passages do not contain the answer, say exactly: \"The retrieved passages do not contain the answer.\" "
               "Be concise: a short paragraph, or a short list when the answer has several items.")

NO_PASSAGE = ("No relevant passage found: the best match scores below the reranker's confidence threshold, so no "
              "answer is generated.")

REFUSAL = "The retrieved passages do not contain the answer."


def is_refusal(text: str | None) -> bool:
    """The model's fixed 'not in the passages' reply (possibly with small variations in punctuation)."""
    t = re.sub(r"[^a-z ]", "", (text or "").lower()).strip()
    return t.startswith("the retrieved passages do not contain the answer") and len(t) < 90


REWRITE = ("Rewrite the user's LAST question as one standalone search query, using the conversation to resolve words "
           "like 'it', 'that', 'they' or 'what about…'. Keep names, numbers and terms exactly. If the question already "
           "stands alone, repeat it unchanged. Output only the query, no quotes, no explanation.")

_FOLLOW_UP = re.compile(r"\b(it|its|that|this|these|those|they|them|their|there|he|she|his|her|what about|how about|"
                        r"and|also|same|else|instead|then|which one|the other|more)\b", re.I)


def _history_messages(history: list[dict] | None, turns: int = 3) -> list[dict]:
    msgs: list[dict] = []
    for h in (history or [])[-turns:]:
        if h.get("q"):
            msgs.append({"role": "user", "content": str(h["q"])[:2000]})
        if h.get("a"):
            msgs.append({"role": "assistant", "content": str(h["a"])[:3000]})
    return msgs


def answer_messages(question: str, passages: list[str], history: list[dict] | None = None) -> list[dict]:
    context = "\n\n".join(f"[{i}] {p}" for i, p in enumerate(passages, 1))
    system = SYSTEM_CHAT if history else SYSTEM
    return [{"role": "system", "content": system}, *_history_messages(history),
            {"role": "user", "content": f"Passages:\n{context}\n\nQuestion: {question}"}]


def grounded_answer(question: str, passages: list[str], history: list[dict] | None = None) -> dict:
    r = llm.complete(answer_messages(question, passages, history), max_tokens=600)
    return {"answer": r.get("text"), "error": r.get("error"), "model": r.get("model"), "ms": r.get("ms")}


def needs_rewrite(question: str, history: list[dict] | None) -> bool:
    return bool(history) and (len(question.split()) <= 8 or bool(_FOLLOW_UP.search(question)))


def rewrite_query(question: str, history: list[dict] | None) -> str:
    """A standalone version of a follow-up question; the question itself when there is nothing to resolve or the model
    is unavailable."""
    if not needs_rewrite(question, history):
        return question
    convo = "\n".join(f"User: {h.get('q', '')}\nAssistant: {(h.get('a') or '')[:600]}" for h in history[-3:])
    r = llm.complete([{"role": "system", "content": REWRITE},
                  {"role": "user", "content": f"Conversation:\n{convo}\n\nLast question: {question}"}], max_tokens=80)
    lines = (r.get("text") or "").strip().strip('"').splitlines()
    q = lines[0].strip().strip('"') if lines else ""
    return q if 2 <= len(q) <= 400 else question


FOLLOW_UPS = ("Suggest up to 3 short follow-up questions the user might ask next. Each must be answerable from the "
              "passages below, must not repeat the question already asked, and must be at most 12 words. Write one "
              "question per line, nothing else: no numbering, no quotes.")


def suggest_follow_ups(question: str, answer: str | None, passages: list[str], n: int = 3) -> list[str]:
    """Next questions the documents can answer, so the user can keep exploring with one click. [] if unavailable."""
    if not passages:
        return []
    ctx = "\n\n".join(f"[{i}] {p[:1500]}" for i, p in enumerate(passages[:5], 1))
    r = llm.complete([{"role": "system", "content": FOLLOW_UPS},
                      {"role": "user", "content": f"Passages:\n{ctx}\n\nQuestion asked: {question}\n"
                                                  f"Answer given: {(answer or '')[:800]}"}], max_tokens=120)
    seen, out = {question.strip().lower().rstrip("?")}, []
    for line in (r.get("text") or "").splitlines():
        q = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line).strip().strip('"')
        if 8 <= len(q) <= 120 and q.lower().rstrip("?") not in seen:
            seen.add(q.lower().rstrip("?"))
            out.append(q if q.endswith("?") else q + "?")
    return out[:n]
