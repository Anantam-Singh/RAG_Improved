"""Answer-level check on a live workspace: does each question get an answer, a partial answer, or "not found"?

    python scripts/eval_workspace_answers.py --key prag_… [--base http://127.0.0.1:8765] [--out results/workspace/x.json]

Uses the 22 hand-written questions about the sample documents (12 the documents cover, 10 they don't). Needs a running
server and a key for a workspace holding the sample documents. Illustrative, not a benchmark: 22 questions.
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.request

IN_DOMAIN = ["Can I work from home?", "Am I allowed to work remotely on Fridays?", "What are the core hours?",
             "How much was the taxi including tip?", "When do I get my money back after returning something?",
             "Can I carry over unused holiday?", "How many vacation days do I have?", "Is a cracked screen covered?",
             "How long is the warranty?", "How fast is express delivery?", "Do you ship abroad?",
             "Who approves remote days?"]
OFF_TOPIC = ["Who won the 1998 world cup?", "What is the capital of Australia?", "Is there a gym at the office?",
             "What is our parking policy?", "How do I reset my laptop password?", "What is the stock price today?",
             "Write me a poem about cats", "What is the company dress code?", "Who is the CEO?",
             "How do I book a meeting room?"]


def ask(base: str, key: str, q: str) -> dict:
    req = urllib.request.Request(base + "/v1/ask", json.dumps({"question": q, "follow_ups": False}).encode(),
                                 {"Content-Type": "application/json", "X-API-Key": key})
    for _ in range(5):
        try:
            return json.load(urllib.request.urlopen(req, timeout=90))
        except urllib.error.HTTPError as e:
            if e.code != 429:
                raise
            time.sleep(int(e.headers.get("Retry-After", "10")) + 1)
    raise RuntimeError("rate limited")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--key", required=True)
    ap.add_argument("--base", default="http://127.0.0.1:8765")
    ap.add_argument("--out")
    ap.add_argument("--label", default="")
    a = ap.parse_args()
    rows = []
    for group, qs in (("in_domain", IN_DOMAIN), ("off_topic", OFF_TOPIC)):
        for q in qs:
            r = ask(a.base, a.key, q)
            rows.append({"group": group, "q": q, "found": bool(r.get("found")), "declined": bool(r.get("declined")),
                         "partial": bool(r.get("partial")),
                         "answer": r.get("answer"), "cited": r.get("cited")})
            tag = "PARTIAL" if r.get("partial") else "ANSWER " if r.get("found") else "none   "
            print(f"{group:9} {tag} {q} -> {(r.get('answer') or '')[:150]}")
    summary = {g: {"questions": sum(r["group"] == g for r in rows),
                   "answered": sum(r["group"] == g and r["found"] and not r["partial"] for r in rows),
                   "partial": sum(r["group"] == g and r["partial"] for r in rows)} for g in ("in_domain", "off_topic")}
    print(json.dumps(summary))
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump({"label": a.label, "date": time.strftime("%Y-%m-%d"), "summary": summary, "rows": rows}, f,
                      ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
