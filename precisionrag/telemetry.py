"""Operational metrics in the Prometheus text format (GET /metrics), with no extra dependency.

Counted: HTTP requests per route (the route template, never the raw path, so ids don't explode the series count) with
status class and duration; language-model calls per purpose (answer, vision…) with outcome, duration and tokens;
answer-cache hits and misses; questions answered or not found. No workspace ids or user data are ever labels.

Each API process keeps its own numbers and every series carries `pid`, so several workers behind one address can be
told apart (scrape each worker, or sum by everything except pid).
"""
from __future__ import annotations

import os
import threading
from collections import defaultdict

_lock = threading.Lock()
_counters: dict[tuple, float] = defaultdict(float)
_hist: dict[tuple, list] = {}
BUCKETS = (0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30)
HELP = {
    "prag_http_requests_total": ("counter", "HTTP requests by route template, method and status class"),
    "prag_http_request_seconds": ("histogram", "HTTP request duration by route template"),
    "prag_llm_calls_total": ("counter", "Language-model calls by purpose and outcome"),
    "prag_llm_seconds": ("histogram", "Language-model call duration by purpose"),
    "prag_llm_tokens_total": ("counter", "Language-model tokens by purpose and direction"),
    "prag_answer_cache_total": ("counter", "Answer cache lookups by result"),
    "prag_answers_total": ("counter", "Questions answered, by outcome"),
    "prag_llm_key_rotations_total": ("counter", "Switches to another API key after a rate-limit or auth error"),
}


def _key(name: str, labels: dict) -> tuple:
    return (name, tuple(sorted((k, str(v)) for k, v in labels.items())))


def inc(name: str, value: float = 1, **labels) -> None:
    with _lock:
        _counters[_key(name, labels)] += value


def observe(name: str, seconds: float, **labels) -> None:
    k = _key(name, labels)
    with _lock:
        h = _hist.setdefault(k, [0] * (len(BUCKETS) + 1) + [0.0])   # per-bucket counts, total count, sum
        for i, b in enumerate(BUCKETS):
            if seconds <= b:
                h[i] += 1
        h[len(BUCKETS)] += 1
        h[-1] += seconds


def _fmt(labels: tuple, extra: tuple = ()) -> str:
    items = [*labels, ("pid", str(os.getpid())), *extra]
    return "{" + ",".join(f'{k}="{v.replace(chr(92), "/").replace(chr(34), chr(39))}"' for k, v in items) + "}"


def render() -> str:
    with _lock:
        counters, hist = dict(_counters), {k: list(v) for k, v in _hist.items()}
    lines, seen = [], set()

    def head(name: str) -> None:
        if name not in seen and name in HELP:
            seen.add(name)
            lines.extend([f"# HELP {name} {HELP[name][1]}", f"# TYPE {name} {HELP[name][0]}"])

    for (name, labels), v in sorted(counters.items()):
        head(name)
        lines.append(f"{name}{_fmt(labels)} {v:g}")
    for (name, labels), h in sorted(hist.items()):
        head(name)
        for i, b in enumerate(BUCKETS):
            lines.append(f"{name}_bucket{_fmt(labels, (('le', f'{b:g}'),))} {h[i]}")
        lines.append(f"{name}_bucket{_fmt(labels, (('le', '+Inf'),))} {h[len(BUCKETS)]}")
        lines.append(f"{name}_count{_fmt(labels)} {h[len(BUCKETS)]}")
        lines.append(f"{name}_sum{_fmt(labels)} {h[-1]:.6f}")
    return "\n".join(lines) + "\n"


def reset() -> None:
    with _lock:
        _counters.clear()
        _hist.clear()
