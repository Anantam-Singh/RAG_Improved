"""Scalability experiment: int8 scalar quantisation of the 500k collection (no re-embedding, no re-index of texts).

int8 keeps a 1-byte-per-dimension copy of every dense vector in RAM (384 B instead of 1,536 B) and moves the original
float32 vectors to disk; Qdrant searches the int8 copy and re-scores the best candidates with the originals.

    python -m scripts.quantize ram --label float32       # baseline: warm the index, record Qdrant memory
    python -m scripts.quantize apply                     # int8 in RAM, originals on disk (waits for the optimizer)
    (restart Qdrant so memory is measured from a clean start)
    python -m scripts.quantize ram --label int8
    python -m scripts.eval_ir --modes dense hybrid_rerank --split test --collection msmarco_500k --tag int8
    python -m scripts.quantize revert                    # back to float32 in RAM

Memory is the Qdrant process (both collections) after the same 300 warm-up searches on the 500k collection.
"""
from __future__ import annotations

import argparse
import json
import time

import psutil
from qdrant_client import models

from precisionrag.config import get_settings
from precisionrag.results import results_path, save_json
from precisionrag.store import DENSE, Store

COLL = "msmarco_500k"


def qdrant_memory() -> dict:
    procs = [p for p in psutil.process_iter(["name"]) if "qdrant" in (p.info["name"] or "").lower()]
    mem = [p.memory_info() for p in procs]
    return {"rss_mb": round(sum(m.rss for m in mem) / 2**20),
            "private_mb": round(sum(getattr(m, "private", 0) for m in mem) / 2**20)}


def wait_green(store: Store) -> float:
    t = time.time()
    time.sleep(2)
    return round(store.wait_ready() + (time.time() - t), 1)


def cmd_apply(store: Store):
    store.client.update_collection(
        COLL, vectors_config={DENSE: models.VectorParamsDiff(on_disk=True)},
        quantization_config=models.ScalarQuantization(scalar=models.ScalarQuantizationConfig(
            type=models.ScalarType.INT8, quantile=0.99, always_ram=True)))
    print(f"int8 applied, optimizer finished in {wait_green(store)} s")


def cmd_revert(store: Store):
    store.client.update_collection(COLL, vectors_config={DENSE: models.VectorParamsDiff(on_disk=False)},
                                   quantization_config=models.Disabled.DISABLED)
    print(f"reverted to float32 in RAM, optimizer finished in {wait_green(store)} s")


def cmd_ram(store: Store, label: str):
    from precisionrag.retriever import Retriever
    rows = [json.loads(line) for line in (get_settings().eval_dir / "dev_large.jsonl").read_text(
        encoding="utf-8").splitlines() if line.strip()][:300]
    r = Retriever(store)
    for row in rows:                                       # same warm-up for every label
        r.store.search_both(r.dense.encode_query(row["query"]), r.sparse.encode_query(row["query"]), 50)
    info = store.client.get_collection(COLL)
    entry = {"label": label, **qdrant_memory(), "points": info.points_count,
             "quantization": str(info.config.quantization_config), "vectors_on_disk":
                 info.config.params.vectors[DENSE].on_disk, "warmup_searches": len(rows)}
    path = results_path("scale/quantization.json")
    data = json.loads(path.read_text(encoding="utf-8"))["data"] if path.exists() else {}
    data[label] = entry
    save_json("scale/quantization.json", data, collection=COLL)
    print(json.dumps(entry))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["apply", "revert", "ram"])
    ap.add_argument("--label", default="current")
    args = ap.parse_args()
    store = Store(COLL)
    {"apply": lambda: cmd_apply(store), "revert": lambda: cmd_revert(store),
     "ram": lambda: cmd_ram(store, args.label)}[args.step]()


if __name__ == "__main__":
    main()
