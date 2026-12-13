"""One place that talks to the language model (Groq): plain or streamed, text or images, moving to the next API key
in .env when one reaches its limit. Reasoning that some models print first (<think>…</think>) is removed."""
from __future__ import annotations

import threading
import time
from collections.abc import Iterator

from .config import get_settings
from . import telemetry
from .groq_quota import KeyPool, available_keys

_pool: KeyPool | None = None
_lock = threading.Lock()


class LLMUnavailable(RuntimeError):
    pass


def model_for(kind: str = "answer") -> str:
    g = get_settings()["groq"]
    return (g.get("vision_model") if kind == "vision" else None) or g["answer_model"]


def _pool_or_raise() -> KeyPool:
    global _pool
    with _lock:
        if _pool is None:
            if not available_keys():
                raise LLMUnavailable("GROQ_API_KEY not set")
            _pool = KeyPool()
        return _pool


def _strip_think(text: str) -> str:
    return text.split("</think>", 1)[1] if "</think>" in text else text


def _record(kind: str, outcome: str, t: float, usage=None) -> None:
    telemetry.inc("prag_llm_calls_total", purpose=kind, outcome=outcome)
    telemetry.observe("prag_llm_seconds", time.perf_counter() - t, purpose=kind)
    if usage is not None:
        telemetry.inc("prag_llm_tokens_total", getattr(usage, "prompt_tokens", 0) or 0, purpose=kind, direction="in")
        telemetry.inc("prag_llm_tokens_total", getattr(usage, "completion_tokens", 0) or 0, purpose=kind, direction="out")


def complete(messages: list[dict], max_tokens: int = 600, kind: str = "answer", temperature: float = 0) -> dict:
    """{"text", "model", "ms"} or {"text": None, "error"}."""
    try:
        pool = _pool_or_raise()
    except LLMUnavailable as e:
        telemetry.inc("prag_llm_calls_total", purpose=kind, outcome="unavailable")
        return {"text": None, "error": str(e)}
    from groq import AuthenticationError, Groq, RateLimitError
    model, t = model_for(kind), time.perf_counter()
    while True:
        try:
            r = Groq(api_key=pool.key, timeout=60).chat.completions.create(
                model=model, temperature=temperature, max_tokens=max_tokens, messages=messages)
            _record(kind, "ok", t, getattr(r, "usage", None))
            return {"text": _strip_think(r.choices[0].message.content or "").strip(), "model": model,
                    "ms": round((time.perf_counter() - t) * 1000, 1)}
        except (RateLimitError, AuthenticationError) as e:
            telemetry.inc("prag_llm_key_rotations_total", reason=type(e).__name__)
            if not pool.rotate(model, type(e).__name__):
                _record(kind, "quota", t)
                return {"text": None, "error": f"{type(e).__name__} on every Groq key"}
        except Exception as e:
            _record(kind, "error", t)
            return {"text": None, "error": f"{type(e).__name__}: {str(e)[:200]}"}


def stream(messages: list[dict], max_tokens: int = 700, kind: str = "answer") -> Iterator[str]:
    """Yields pieces of the answer as they are written. Raises LLMUnavailable if no model can be reached before the
    first piece; a failure after that ends the stream."""
    pool = _pool_or_raise()
    from groq import AuthenticationError, Groq, RateLimitError
    model, t, purpose = model_for(kind), time.perf_counter(), kind + "_stream"
    while True:
        try:
            chunks = Groq(api_key=pool.key, timeout=60).chat.completions.create(
                model=model, temperature=0, max_tokens=max_tokens, messages=messages, stream=True)
            break
        except (RateLimitError, AuthenticationError) as e:
            telemetry.inc("prag_llm_key_rotations_total", reason=type(e).__name__)
            if not pool.rotate(model, type(e).__name__):
                _record(purpose, "quota", t)
                raise LLMUnavailable(f"{type(e).__name__} on every Groq key")
        except Exception as e:
            _record(purpose, "error", t)
            raise LLMUnavailable(f"{type(e).__name__}: {str(e)[:200]}")
    try:
        yield from _pieces(chunks)
        _record(purpose, "ok", t)
    except Exception:
        _record(purpose, "error", t)
        raise


def _pieces(chunks) -> Iterator[str]:
    head, thinking, started = "", None, False
    for ch in chunks:
        piece = (ch.choices[0].delta.content or "") if ch.choices else ""
        if not piece:
            continue
        if thinking is None:                        # decide whether the reply opens with hidden reasoning
            head += piece
            if len(head) < 8 and "<think>".startswith(head.lstrip()[:7]):
                continue
            thinking = head.lstrip().startswith("<think>")
            piece, head = (head, "") if not thinking else ("", head)
        if thinking:
            head += piece
            if "</think>" not in head:
                continue
            piece, thinking = head.split("</think>", 1)[1], False
        if not started:
            piece = piece.lstrip()
            started = bool(piece)
        if piece:
            yield piece
