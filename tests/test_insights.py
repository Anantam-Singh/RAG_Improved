"""Question log, feedback and the admin insights view."""
from unittest.mock import patch

from api import v1
from tests.test_workspaces import HIT, client, env, new_ws  # noqa: F401  (fixture)


def _ask(h, q, found=True, answer="Up to 180 euros [1]."):
    v1.STATE["retriever"].search.return_value.to_dict.return_value = {
        "hits": [HIT], "params": {"answerable": found}, "timings_ms": {"total": 30}}
    with patch("precisionrag.llm.complete", return_value={"text": answer}):
        return client.post("/v1/ask", headers=h, json={"question": q, "follow_ups": False}).json()


def test_feedback_and_insights():
    _, h = new_ws()
    a = _ask(h, "Hotel limit in Paris?")
    _ask(h, "Hotel limit in Paris?")                                  # same question: from the cache
    _ask(h, "Parking at the office?", found=False)
    _ask(h, "parking at the office", found=False)
    _ask(h, "Who won the 1998 world cup?", found=False)
    assert a["id"].startswith("q_")
    r = client.post(f"/v1/answers/{a['id']}/feedback", headers=h, json={"helpful": False, "comment": "Out of date"})
    assert r.status_code == 200
    assert client.post("/v1/answers/q_nope/feedback", headers=h, json={"helpful": True}).status_code == 404
    s = client.get("/v1/insights", headers=h).json()
    assert s["questions"] == 5 and s["answered"] == 2 and s["answer_rate"] == 0.4 and s["from_cache"] == 2
    assert s["unanswered"][0]["times"] == 2 and "parking" in s["unanswered"][0]["question"].lower()
    assert s["not_helpful"] == 1 and s["not_helpful_answers"][0]["comment"] == "Out of date"
    assert len(s["daily"]) == 30 and s["daily"][-1]["questions"] == 5


def test_feedback_is_limited_to_the_workspace_and_insights_to_admins():
    _, h1 = new_ws()
    _, h2 = new_ws("Other Co")
    a = _ask(h1, "Hotel limit?")
    assert client.post(f"/v1/answers/{a['id']}/feedback", headers=h2, json={"helpful": True}).status_code == 404
    reg = v1.STATE["registry"]
    ws_id = client.get("/v1/workspace", headers=h1).json()["id"]
    user = reg.accounts.create_user("viewer@example.com", "a long password 1", "Vic")
    reg.accounts.add_member(ws_id, user["id"], "viewer")
    token = reg.accounts.start_session(user["id"])
    hv = {"Authorization": f"Bearer {token}", "X-Workspace": ws_id}
    assert client.get("/v1/insights", headers=hv).status_code == 403
    assert client.post(f"/v1/answers/{a['id']}/feedback", headers=hv, json={"helpful": True}).status_code == 200


def test_question_log_can_be_turned_off(monkeypatch):
    _, h = new_ws()
    monkeypatch.setenv("QUESTION_LOG", "off")
    assert _ask(h, "Hotel limit?")["id"] is None
    assert client.get("/v1/insights", headers=h).json()["questions"] == 0
