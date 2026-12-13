"""Paired-bootstrap confidence intervals for the 500k test run (results/ir/test_*_msmarco_500k_perquery.csv).

Writes results/ir/test_bootstrap_msmarco_500k.json. The "candidate_recall" block (is a correct passage in the dense /
BM25 / union pool at depth 10/20/50?) does not depend on the reranker, so it is carried over from the existing file.

    python -m scripts.eval_ir --modes dense bm25 hybrid dense_rerank hybrid_rerank --split test --collection msmarco_500k
    python -m scripts.bootstrap_500k
"""
from __future__ import annotations

import json

import pandas as pd

from precisionrag.config import get_settings
from precisionrag.metrics import paired_bootstrap
from precisionrag.results import save_json

PAIRS = [("hybrid", "dense"), ("hybrid_rerank", "dense"), ("dense_rerank", "dense"), ("hybrid_rerank", "dense_rerank")]


def main():
    R = get_settings().results_dir / "ir"
    df = {m: pd.read_csv(R / f"test_{m}_msmarco_500k_perquery.csv").set_index("qid")
          for m in {x for p in PAIRS for x in p}}
    out = {}
    for new, base in PAIRS:
        a, b = df[base], df[new].loc[df[base].index]
        out[f"{new}_vs_{base}"] = {k: paired_bootstrap(list(a[k]), list(b[k])) for k in ("mrr@10", "recall@5")}
        print(f"{new:14s} vs {base:13s} MRR {out[f'{new}_vs_{base}']['mrr@10']}")
    old = R / "test_bootstrap_msmarco_500k.json"
    cand = json.loads(old.read_text(encoding="utf-8"))["data"].get("candidate_recall") if old.exists() else None
    save_json("ir/test_bootstrap_msmarco_500k.json", {"bootstrap": out, "candidate_recall": cand},
              collection="msmarco_500k")


if __name__ == "__main__":
    main()
