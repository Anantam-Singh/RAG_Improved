"""Grounded answer generation: an LLM answers ONLY from the retrieved passages and cites them as [1]..[5].

Also: follow-up questions ("and for express shipping?") are rewritten into a standalone question before searching,
using the last turns of the conversation, so the search engine sees what the person actually means.
It uses a different Groq model than the RAGAS judge, so it never eats into the judge's daily quota.
"""
from __future__ import annotations

import re

from .groq_quota import available_keys  # noqa: F401  (re-exported: /config uses it)
from . import llm

# Partial answers: tested on 10 fixed cases (scripts/eval_workspace_answers.py has the live version). An explicit
# "[partial]" tag and a "never infer" rule made the model refuse clear answers in tables (e.g. "Dense (Phase 1
# baseline)") and hedge complete ones, so the rule is one plain sentence.
# Long table-like passages (a benchmark report) plus an earlier unrelated turn made the model refuse; telling it
# to read labels and rows fixed that without making off-topic questions get answers (10 fixed cases).
PARTIAL_RULE = ("The passages may be tables or reports: read their labels and rows carefully, they count as stating what "
                "they say. If the passages answer only part of the question, give that part and say briefly what they do not "
                "specify, without guessing the rest. If the passages do not contain the answer, say exactly: "
                "\"The retrieved passages do not contain the answer.\"")

SYSTEM = ("You answer questions using ONLY the numbered passages provided. Cite the passages you use like [1] or [2]. "
          + PARTIAL_RULE + " Answer in at most 3 sentences. Answer in the language the question is written in.")

# "The earlier turns may be about a different topic": without it, a new question after an unrelated one (pricing,
# then "What is the difference between Phase 1 and Phase 2?") was refused although the passages answered it.
SYSTEM_CHAT = ("You are a company's knowledge assistant. Answer the user's LAST question using ONLY the numbered passages "
               "provided. The earlier turns only tell you what the user means; they may be about a different topic, "
               "which is fine. Cite every fact like [1] or [2]. "
               + PARTIAL_RULE + " Be concise: a short paragraph, or a short list when the answer has several items. Answer in the "
               "language the question is written in.")

NO_PASSAGE = ("No relevant passage found: the best match scores below the reranker's confidence threshold, so no "
              "answer is generated.")

REFUSAL = "The retrieved passages do not contain the answer."


def is_refusal(text: str | None) -> bool:
    """The model's fixed 'not in the passages' reply (possibly with small variations in punctuation)."""
    t = re.sub(r"[^a-z ]", "", (text or "").lower()).strip()
    return t.startswith("the retrieved passages do not contain the answer") and len(t) < 90


REWRITE = ("Rewrite the user's LAST question as one standalone search query in English, using the conversation (if "
           "any) to resolve words like 'it', 'that', 'they' or 'what about…'. Translate it if it is in another "
           "language. Keep names, numbers and terms exactly. If the question already stands alone and is in English, "
           "repeat it unchanged. Output only the query, no quotes, no explanation.")

_EN = set("the is are was were be do does did can could should would will i you we they he she it my our your "
          "what when where who why how which of to in for with and or not this that there from by at".split())
_OTHER = set("le la les des du est et pour avec que qui nous vous combien quel quelle dans sur une "        # French
             "el los las es y para con por como qué cuál cuántos cuándo dónde una del "              # Spanish
             "der die das und ist mit nicht ich wir sie wie was wann welche eine für auf".split())  # German


def looks_english(q: str) -> bool:
    """Cheap check before paying for a translation: mostly ASCII letters, and not more common French, Spanish or
    German words than common English ones."""
    letters = [c for c in q if c.isalpha()]
    if letters and sum(c.isascii() for c in letters) / len(letters) < 0.8:
        return False
    words = re.findall(r"[^\W\d_]+", q.lower())
    return sum(w in _OTHER for w in words) <= sum(w in _EN for w in words)


_FOLLOW_UP = re.compile(r"^\s*(and|also|but|or|so)\b|\b(it|its|that|this|these|those|they|them|their|there|he|she|"
                        r"his|her|what about|how about|same|else|instead|then|which one|the other|more)\b", re.I)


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
    if not looks_english(question):
        return True
    return bool(history) and (len(question.split()) <= 8 or bool(_FOLLOW_UP.search(question)))


def rewrite_query(question: str, history: list[dict] | None) -> str:
    """A standalone version of a follow-up question; the question itself when there is nothing to resolve or the model
    is unavailable."""
    if not needs_rewrite(question, history):
        return question
    convo = "\n".join(f"User: {h.get('q', '')}\nAssistant: {(h.get('a') or '')[:600]}" for h in (history or [])[-3:]) or "(none)"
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
