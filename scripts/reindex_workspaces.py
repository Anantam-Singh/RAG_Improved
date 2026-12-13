"""Re-encodes workspace document parts that were indexed before contextual titles existed, in place.

Each part is encoded again as "<document title>\\n<part>" (dense and BM25), exactly as new uploads are, and marked
with ctx=1. Text, ids and payloads stay the same, so nothing is re-chunked and no answer cache needs clearing beyond
the restart. Safe to run again: parts already marked are skipped.

    python scripts/reindex_workspaces.py            # all workspaces
    python scripts/reindex_workspaces.py --dry-run  # only count
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qdrant_client import models  # noqa: E402

from precisionrag.config import get_settings  # noqa: E402
from precisionrag.encoders import get_dense, get_sparse  # noqa: E402
from precisionrag.store import DENSE, SPARSE, Store, to_sparse  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--batch", type=int, default=64)
    args = ap.parse_args()
    s = get_settings()
    store = Store(os.getenv("WORKSPACE_COLLECTION") or s["qdrant"].get("workspace_collection", "workspace_docs"))
    old = models.Filter(must=[models.IsEmptyCondition(is_empty=models.PayloadField(key="ctx"))],
                        must_not=[models.IsEmptyCondition(is_empty=models.PayloadField(key="workspace"))])
    total = store.client.count(store.collection, count_filter=old, exact=True).count
    print(f"{total} parts in '{store.collection}' to re-encode with their document title")
    if args.dry_run or not total:
        return
    dense, sparse, done, t0, offset = get_dense(), get_sparse(), 0, time.time(), None
    while True:
        pts, offset = store.client.scroll(store.collection, scroll_filter=old, limit=args.batch, offset=offset,
                                          with_payload=["title", "text"], with_vectors=False)
        if not pts:
            break
        texts = [f"{p.payload.get('title')}\n{p.payload.get('text', '')}" if p.payload.get("title")
                 else p.payload.get("text", "") for p in pts]
        dv, sv = dense.encode_passages(texts), sparse.encode_passages(texts)
        store.client.update_vectors(store.collection, points=[
            models.PointVectors(id=p.id, vector={DENSE: list(map(float, dv[i])), SPARSE: to_sparse(sv[i])})
            for i, p in enumerate(pts)], wait=True)
        store.client.set_payload(store.collection, payload={"ctx": 1}, points=[p.id for p in pts], wait=True)
        done += len(pts)
        print(f"  {done}/{total}  ({time.time() - t0:.0f} s)")
        if offset is None:
            break
    print("done")


if __name__ == "__main__":
    main()
