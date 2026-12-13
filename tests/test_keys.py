"""Named API keys with a role: a viewer key can ask but not change anything; keys can be revoked one by one."""
from api import v1
from tests.test_workspaces import HIT, client, env, new_ws  # noqa: F401  (fixture)


def test_scoped_keys():
    ws, h = new_ws()                                       # h = the main (admin) key
    r = client.post("/v1/workspace/keys", headers=h, json={"name": "Help desk bot", "role": "viewer"})
    assert r.status_code == 201
    info, key = r.json()["key"], r.json()["api_key"]
    assert key.startswith("prag_") and info["role"] == "viewer" and key not in str(client.get("/v1/workspace/keys", headers=h).json())
    hv = {"X-API-Key": key}
    v1.STATE["retriever"].search.return_value.to_dict.return_value = {"hits": [HIT], "params": {"answerable": True}, "timings_ms": {}}
    assert client.get("/v1/search", headers=hv, params={"q": "hotel"}).status_code == 200
    assert client.post("/v1/documents/text", headers=hv, json={"title": "x", "text": "y"}).status_code == 403
    assert client.get("/v1/workspace/keys", headers=hv).status_code == 403
    assert client.get("/v1/workspace/keys", headers=h).json()["keys"][0]["last_used_at"]
    assert client.delete(f"/v1/workspace/keys/{info['id']}", headers=h).status_code == 200
    assert client.get("/v1/search", headers=hv, params={"q": "hotel"}).status_code == 401


def test_key_validation_and_isolation():
    _, h1 = new_ws()
    _, h2 = new_ws("Other Co")
    assert client.post("/v1/workspace/keys", headers=h1, json={"name": "x", "role": "owner"}).status_code == 400
    assert client.post("/v1/workspace/keys", headers=h1, json={"name": "w", "origins": ["javascript:alert(1)"]}).status_code == 400
    k = client.post("/v1/workspace/keys", headers=h1, json={"name": "w", "origins": ["https://WWW.Example.com/"]}).json()
    assert k["key"]["origins"] == ["https://www.example.com"]
    assert client.delete(f"/v1/workspace/keys/{k['key']['id']}", headers=h2).status_code == 404   # not theirs


def test_website_keys_are_viewer_only_and_locked_to_their_sites():
    from api.main import app  # noqa: F401  (middleware)
    _, h = new_ws()
    assert client.post("/v1/workspace/keys", headers=h, json={"name": "w", "role": "editor",
                                                             "origins": ["https://shop.example"]}).status_code == 400
    key = client.post("/v1/workspace/keys", headers=h, json={"name": "Site chat", "origins": ["https://shop.example"]}).json()["api_key"]
    v1.STATE["docs"].stats.return_value = {"documents": 3}
    ok = client.get("/v1/widget", headers={"X-API-Key": key, "Origin": "https://shop.example"})
    assert ok.status_code == 200 and ok.headers["access-control-allow-origin"] == "https://shop.example"
    assert client.get("/v1/widget", headers={"X-API-Key": key, "Origin": "https://evil.example"}).status_code == 403
    pre = client.options("/v1/ask/stream", headers={"Origin": "https://shop.example", "Access-Control-Request-Method": "POST",
                                                     "Access-Control-Request-Headers": "content-type,x-api-key"})
    assert pre.status_code == 204 and "X-API-Key" in pre.headers["access-control-allow-headers"]
    other = client.get("/v1/documents", headers={**h, "Origin": "https://shop.example"})   # not a widget path: no CORS
    assert "access-control-allow-origin" not in other.headers


def test_widget_script_is_served():
    from api.main import app  # noqa: F401
    r = client.get("/ui/widget.js")
    assert r.status_code == 200 and "attachShadow" in r.text and "/v1/ask/stream" in r.text
