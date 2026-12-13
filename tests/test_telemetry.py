"""GET /metrics: Prometheus text with route templates (never raw ids), LLM calls, cache hits; optional token."""
from unittest.mock import patch

from api import v1
from precisionrag import telemetry
from tests.test_workspaces import HIT, client, env, new_ws  # noqa: F401  (fixture)


def test_metrics_count_routes_llm_calls_and_cache(monkeypatch):
    from api.main import app  # noqa: F401  (middleware)
    telemetry.reset()
    _, h = new_ws()
    v1.STATE["retriever"].search.return_value.to_dict.return_value = {"hits": [HIT], "params": {"answerable": True}, "timings_ms": {}}
    body = {"question": "How long do refunds take?", "follow_ups": False}
    with patch("precisionrag.llm.complete", return_value={"text": "Five days [1]."}):
        assert client.post("/v1/ask", headers=h, json=body).status_code == 200
        assert client.post("/v1/ask", headers=h, json=body).json().get("cached")
    client.get("/v1/documents/some-secret-doc-id", headers=h)
    text = client.get("/metrics").text
    assert 'prag_http_requests_total{method="POST",route="/v1/ask",status="2xx"' in text
    assert 'route="/v1/documents/{doc_id}"' in text and "some-secret-doc-id" not in text
    assert 'prag_answer_cache_total{result="hit"' in text and 'prag_answers_total{outcome="cached"' in text
    assert "prag_http_request_seconds_bucket" in text and "# TYPE prag_http_requests_total counter" in text
    assert h["X-API-Key"] not in text and "ws_" not in text                 # no tenant data in labels
    monkeypatch.setenv("METRICS_TOKEN", "s3cret")
    assert client.get("/metrics").status_code == 401
    assert client.get("/metrics", headers={"Authorization": "Bearer s3cret"}).status_code == 200


def test_llm_calls_are_counted_with_tokens(monkeypatch):
    from types import SimpleNamespace as NS

    from precisionrag import llm
    telemetry.reset()
    fake = NS(choices=[NS(message=NS(content="hi"))], usage=NS(prompt_tokens=12, completion_tokens=3))
    pool = NS(key="k", rotate=lambda *a: False)
    monkeypatch.setattr(llm, "_pool_or_raise", lambda: pool)
    with patch("groq.Groq") as G:
        G.return_value.chat.completions.create.return_value = fake
        assert llm.complete([{"role": "user", "content": "x"}], kind="rewrite")["text"] == "hi"
    text = telemetry.render()
    assert 'prag_llm_calls_total{outcome="ok",purpose="rewrite"' in text
    assert 'prag_llm_tokens_total{direction="in",purpose="rewrite"' in text and "} 12" in text


def test_liveness_and_readiness():
    from api.main import app  # noqa: F401
    assert client.get("/health/live").json() == {"status": "ok"}
    assert client.get("/health/ready").status_code in (200, 503)
