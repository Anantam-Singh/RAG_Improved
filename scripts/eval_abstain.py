""""No relevant passage" detection: when the best reranker score is low, say so instead of answering.

For each served deployment (100k on the CPU profile, 500k on the GPU profile) Phase 2 search is run on
  * answerable questions   — dev_large (tuning) and test (reporting), each with a human-labelled passage
  * unanswerable questions — no_answer_dev (tuning) and no_answer_test (reporting): annotators found no passage
and the top reranker score is recorded. The threshold is tuned on the dev sets only, with a product rule:
refuse at most 5% of answerable questions, and within that, catch as many unanswerable ones as possible.
The test sets are scored once with the frozen threshold.

    python -m scripts.eval_abstain                 # both deployments
    python -m scripts.eval_abstain --index 500k
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from precisionrag.config import get_settings
from precisionrag.results import save_csv, save_json
from precisionrag.retriever import Retriever
from precisionrag.store import Store

MAX_FALSE_REFUSAL = 0.05
DEPLOY = {"100k": (None, "cpu"), "500k": ("msmarco_500k", "cuda")}


def load(name):
    p = get_settings().eval_dir / f"{name}.jsonl"
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def run(r: Retriever, rows, split, answerable):
    out = []
    for row in rows:
        res = r.search(row["query"], mode="hybrid_rerank")
        rel = set(row.get("relevant", []))
        out.append({"qid": row["qid"], "split": split, "answerable": answerable,
                    "top_score": res.hits[0].score if res.hits else float("-inf"),
                    "relevant_in_top5": bool(rel & {h.passage_id for h in res.hits}) if answerable else None})
    return out


def pick_threshold(dev: pd.DataFrame) -> float:
    """Highest threshold that refuses at most MAX_FALSE_REFUSAL of the answerable dev questions."""
    ans = np.sort(dev[dev.answerable].top_score.to_numpy())
    return float(ans[int(np.floor(MAX_FALSE_REFUSAL * len(ans)))])     # scores below this are refused


def rates(df: pd.DataFrame, thr: float) -> dict:
    a, u = df[df.answerable], df[~df.answerable]
    refused_a = a[a.top_score < thr]
    return {"answerable_n": len(a), "unanswerable_n": len(u),
            "unanswerable_caught": round(float((u.top_score < thr).mean()), 4),
            "answerable_refused": round(float((a.top_score < thr).mean()), 4),
            "refused_answerable_with_relevant_in_top5": int(refused_a.relevant_in_top5.sum()),
            "answerable_median_score": round(float(a.top_score.median()), 3),
            "unanswerable_median_score": round(float(u.top_score.median()), 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", nargs="+", default=list(DEPLOY), choices=list(DEPLOY))
    args = ap.parse_args()
    summary = {}
    for index in args.index:
        coll, device = DEPLOY[index]
        r = Retriever(Store(coll), device=device)
        r.warmup()
        rows = (run(r, load("dev_large"), "dev", True) + run(r, load("no_answer_dev"), "dev", False)
                + run(r, load("test"), "test", True) + run(r, load("no_answer_test"), "test", False))
        df = pd.DataFrame(rows)
        save_csv(f"abstain/{index}_perquery.csv", df, index=index, device=device, reranker=r.reranker.name,
                 rerank_depth=r.profile["rerank_depth"])
        thr = pick_threshold(df[df.split == "dev"])
        summary[index] = {"device": device, "reranker": r.reranker.name, "threshold": round(thr, 4),
                          "rule": f"refuse at most {MAX_FALSE_REFUSAL:.0%} of answerable dev questions",
                          "dev": rates(df[df.split == "dev"], thr), "test": rates(df[df.split == "test"], thr)}
        print(index, json.dumps(summary[index]), flush=True)
    save_json("abstain/summary.json", summary)


if __name__ == "__main__":
    main()
