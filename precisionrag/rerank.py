"""Cross-encoder reranker: reads (question, passage) TOGETHER and scores how well the passage answers the question.

Far more accurate than comparing two separate vectors, but too slow for the whole corpus — so it only reorders the
small candidate list produced by hybrid retrieval. Each hardware profile names its own model (config.yaml):
the GPU profile runs bge-reranker-base in fp16 on the top 30, the CPU profile runs MiniLM-L-6 on the top 10.
"""
from __future__ import annotations

from functools import lru_cache

from .config import get_settings


def reranker_name(device: str) -> str:
    s = get_settings()
    profile = s["profiles"]["gpu" if device == "cuda" else "cpu"]
    return profile.get("reranker") or s["models"]["reranker"]


class Reranker:
    def __init__(self, device: str | None = None, name: str | None = None):
        s = get_settings()
        from sentence_transformers import CrossEncoder
        self.device = device or s.device
        self.name = name or reranker_name(self.device)
        self.model = CrossEncoder(self.name, device=self.device, max_length=512)
        profile = s["profiles"]["gpu" if self.device == "cuda" else "cpu"]
        if self.device == "cuda" and profile.get("fp16"):
            self.model.model.half()

    def score(self, query: str, texts: list[str]) -> list[float]:
        if not texts:
            return []
        return self.model.predict([(query, t) for t in texts], batch_size=32, show_progress_bar=False).tolist()


@lru_cache(maxsize=4)
def get_reranker(device: str | None = None, name: str | None = None) -> Reranker:
    return Reranker(device, name)
