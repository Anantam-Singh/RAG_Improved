"""Experiment: can the final ranking use more than the cross-encoder score?

Three signals are tested on TUNING questions only (dev_large), at both index sizes:
  * re-ranker model   — the current MiniLM-L-6 against larger open cross-encoders
  * score blending    — final = CE score + alpha * (fused score / best fused score in the pool)
                        (today the first-stage evidence is thrown away once the cross-encoder has scored)
  * soft topic routing— final += lambda if the passage's topic is one of the question's 2 predicted topics
                        (a boost instead of a filter: a wrong guess can no longer remove the answer)

Steps (the slow parts run once and are cached in data/rank_cache/, which is not committed):

    python -m scripts.exp_rank_signals cache --collection msmarco        # candidates: top-30 fused, ranks, topics
    python -m scripts.exp_rank_signals score --collection msmarco --model cross-encoder/ms-marco-MiniLM-L-6-v2
    python -m scripts.exp_rank_signals sweep --collection msmarco        # every model x depth x alpha x lambda
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np
import pandas as pd

from precisionrag.config import get_settings
from precisionrag.fusion import fuse
from precisionrag.metrics import per_query
from precisionrag.results import save_csv

POOL = 30
ALPHAS = (0.0, 0.5, 1.0, 2.0, 3.0, 5.0, 8.0)
LAMBDAS = (0.0, 0.25, 0.5, 1.0, 2.0)
DEPTHS = (10, 20, 30)


def cache_dir() -> Path:
    d = Path("data/rank_cache")
    d.mkdir(parents=True, exist_ok=True)
    return d


def slug(model: str) -> str:
    return model.replace("/", "__")


def load_rows(split: str) -> list[dict]:
    path = get_settings().eval_dir / f"{split}.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def cmd_cache(args):
    from precisionrag.retriever import Retriever
    from precisionrag.store import Store
    from precisionrag.tags import query_topics
    s = get_settings()
    r = Retriever(Store(args.collection))
    weights = s["retrieval"]["weights_hybrid_rerank"]
    out = []
    for i, row in enumerate(load_rows(args.split), 1):
        qv = r.dense.encode_query(row["query"])
        d, b = r.store.search_both(qv, r.sparse.encode_query(row["query"]), s["retrieval"]["prefetch_limit"])
        d_rank = {p.id: k for k, p in enumerate(d, 1)}
        b_rank = {p.id: k for k, p in enumerate(b, 1)}
        fused = fuse("weighted_rrf", {"dense": d, "bm25": b}, weights, s["retrieval"]["rrf_k"])[:POOL]
        out.append({"qid": row["qid"], "query": row["query"], "relevant": row["relevant"],
                    "qtopics": query_topics(qv, top=3),
                    "cands": [{"pid": p.payload.get("passage_id"), "text": p.payload.get("text", ""), "fused": fs,
                               "d_rank": d_rank.get(p.id), "b_rank": b_rank.get(p.id), "topic": p.payload.get("topic")}
                              for p, fs in fused]})
        if i % 200 == 0:
            print(f"  cached {i} questions", flush=True)
    path = cache_dir() / f"{args.split}_{r.store.collection}.json"
    path.write_text(json.dumps(out), encoding="utf-8")
    print(f"wrote {path} ({len(out)} questions)")


def cmd_score(args):
    import torch
    from sentence_transformers import CrossEncoder
    coll = args.collection or get_settings()["qdrant"]["collection"]
    data = json.loads((cache_dir() / f"{args.split}_{coll}.json").read_text(encoding="utf-8"))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = CrossEncoder(args.model, device=dev, max_length=512)
    if dev == "cuda":
        model.model.half()
    model.predict([("warm up", "warm up the model")] * 4, show_progress_bar=False)
    scores, ms20 = [], []
    for q in data:
        texts = [c["text"] for c in q["cands"]]
        if dev == "cuda":
            torch.cuda.synchronize()
        t = time.perf_counter()
        sc20 = model.predict([(q["query"], x) for x in texts[:20]], batch_size=32, show_progress_bar=False)
        if dev == "cuda":
            torch.cuda.synchronize()
        ms20.append((time.perf_counter() - t) * 1000)
        rest = model.predict([(q["query"], x) for x in texts[20:]], batch_size=32, show_progress_bar=False) \
            if len(texts) > 20 else []
        scores.append([float(v) for v in list(sc20) + list(rest)])
    path = cache_dir() / f"{args.split}_{coll}__{slug(args.model)}.json"
    path.write_text(json.dumps({"model": args.model, "device": dev, "fp16": dev == "cuda",
                                "rerank20_ms_median": round(statistics.median(ms20), 1), "scores": scores}),
                    encoding="utf-8")
    print(f"wrote {path} | rerank 20 on {dev}: median {statistics.median(ms20):.1f} ms")


def rank_one(q: dict, sc: list[float], depth: int, alpha: float, lam: float, k_topics: int = 2) -> list:
    cands = q["cands"][:depth]
    top = max(c["fused"] for c in cands)
    qt = {name for name, _ in q["qtopics"][:k_topics]}
    final = [s + alpha * (c["fused"] / top) + (lam if c["topic"] in qt else 0.0)
             for s, c in zip(sc[:depth], cands)]
    order = np.argsort(-np.asarray(final), kind="stable")
    return [cands[i]["pid"] for i in order]


def evaluate(data, scores, depth, alpha, lam) -> dict:
    mets = [per_query(rank_one(q, sc, depth, alpha, lam)[:10], set(q["relevant"])) for q, sc in zip(data, scores)]
    return {k: round(statistics.mean(m[k] for m in mets), 4) for k in ("mrr@10", "ndcg@10", "recall@5", "hit@5")}


def cmd_sweep(args):
    coll = args.collection or get_settings()["qdrant"]["collection"]
    data = json.loads((cache_dir() / f"{args.split}_{coll}.json").read_text(encoding="utf-8"))
    table = []
    for f in sorted(cache_dir().glob(f"{args.split}_{coll}__*.json")):
        sf = json.loads(f.read_text(encoding="utf-8"))
        for depth in DEPTHS:
            for alpha in ALPHAS:
                for lam in LAMBDAS:
                    table.append({"model": sf["model"], "rerank20_ms_gpu": sf["rerank20_ms_median"], "depth": depth,
                                  "alpha": alpha, "topic_boost": lam,
                                  **evaluate(data, sf["scores"], depth, alpha, lam)})
        base = [t for t in table if t["model"] == sf["model"]]
        best = max(base, key=lambda t: t["mrr@10"])
        plain = {d: next(t for t in base if t["depth"] == d and t["alpha"] == 0 and t["topic_boost"] == 0)["mrr@10"]
                 for d in DEPTHS}
        print(f"{sf['model']:45s} plain MRR by depth {plain} | best {best['mrr@10']:.4f} at depth {best['depth']} "
              f"alpha {best['alpha']} boost {best['topic_boost']} | rerank20 {sf['rerank20_ms_median']} ms GPU")
    save_csv(f"experiments/rank_signals_{args.split}_{coll}.csv", pd.DataFrame(table), split=args.split,
             collection=coll, pool=POOL)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["cache", "score", "sweep"])
    ap.add_argument("--collection", default=None)
    ap.add_argument("--split", default="dev_large", choices=["dev", "dev_large", "test"])
    ap.add_argument("--model", default=None)
    args = ap.parse_args()
    {"cache": cmd_cache, "score": cmd_score, "sweep": cmd_sweep}[args.step](args)


if __name__ == "__main__":
    main()
