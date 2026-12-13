"""Follow-up questions, streamed answers, citation checks, neighbouring parts, and the LLM stream's reasoning filter."""
import json
from types import SimpleNamespace
from unittest.mock import patch

from api import v1
from api.main import app  # noqa: F401  (routes)
from precisionrag import answer, llm
from precisionrag.workspaces import merge_overlap
from tests.test_workspaces import HIT, client, env, new_ws  # noqa: F401  (fixture)


def test_follow_up_is_rewritten_with_the_conversation():
    _, h = new_ws()
    v1.STATE["retriever"].search.return_value.to_dict.return_value = {
        "hits": [HIT], "params": {"answerable": True}, "timings_ms": {"total": 30}}
    history = [{"q": "What is the hotel limit in Paris?", "a": "Up to 180 euros a night [1]."}]
    with patch("precisionrag.llm.complete", side_effect=[{"text": "hotel limit for managers in Paris"},
                                                         {"text": "Managers get 220 euros [1]."}]) as c:
        r = client.post("/v1/ask", headers=h, json={"question": "and for managers?", "history": history, "follow_ups": False}).json()
    assert v1.STATE["retriever"].search.call_args.args[0] == "hotel limit for managers in Paris"
    assert r["searched_for"] == "hotel limit for managers in Paris" and r["answer"] == "Managers get 220 euros [1]."
    msgs = c.call_args.args[0]
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user"]   # earlier turn is context


def test_standalone_question_is_not_rewritten():
    assert not answer.needs_rewrite("How many days of annual leave does a full-time employee get per year?",
                                    [{"q": "x", "a": "y"}])
    assert not answer.needs_rewrite("and for managers?", [])
    with patch("precisionrag.llm.complete") as c:
        assert answer.rewrite_query("what about it?", []) == "what about it?" and not c.called
    with patch("precisionrag.llm.complete", return_value={"text": None, "error": "down"}):
        assert answer.rewrite_query("and that?", [{"q": "a", "a": "b"}]) == "and that?"   # falls back


def test_citations_to_missing_sources_are_removed():
    text, cited = v1.check_citations("Refunds take 14 days [1][7]. Express is extra [2] .", 2)
    assert text == "Refunds take 14 days [1]. Express is extra [2]." and cited == [1, 2]
    assert v1.check_citations(None, 3) == (None, [])


def test_streamed_answer():
    _, h = new_ws()
    v1.STATE["retriever"].search.return_value.to_dict.return_value = {
        "hits": [HIT], "params": {"answerable": True}, "timings_ms": {"total": 30}}
    with patch("precisionrag.llm.stream", return_value=iter(["Up to ", "180 euros [1]", " [9]."])):
        body = client.post("/v1/ask/stream", headers=h, json={"question": "hotel limit?", "follow_ups": False}).text
    events = [(b.split("\n")[0][7:], json.loads(b.split("\n")[1][6:])) for b in body.strip().split("\n\n")]
    names = [e for e, _ in events]
    assert names == ["sources", "token", "token", "token", "done"]
    assert events[0][1]["sources"][0]["document"] == "travel-policy"
    assert events[-1][1]["answer"] == "Up to 180 euros [1]." and events[-1][1]["cited"] == [1]


def test_streamed_not_found_skips_the_model():
    _, h = new_ws()
    v1.STATE["retriever"].search.return_value.to_dict.return_value = {
        "hits": [HIT], "params": {"answerable": False}, "timings_ms": {"total": 30}}
    with patch("precisionrag.llm.stream") as s:
        body = client.post("/v1/ask/stream", headers=h, json={"question": "world cup 1998?"}).text
    assert "event: done" in body and '"answer": null' in body and not s.called


def test_viewer_rights_are_enough_to_stream_but_a_key_is_needed():
    assert client.post("/v1/ask/stream", json={"question": "x"}).status_code == 401


def test_neighbouring_parts_are_joined_without_the_overlap():
    a = "one two three four five six seven eight"
    b = "four five six seven eight nine ten"
    assert merge_overlap(a, b) == "one two three four five six seven eight nine ten"
    assert merge_overlap("", b) == b and merge_overlap("x y", "z") == "x y\nz"


def _chunks(*pieces):
    return [SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=p))]) for p in pieces]


def test_stream_hides_model_reasoning(monkeypatch):
    class Fake:
        def __init__(self, pieces): self.pieces = pieces
        def __call__(self, **kw):
            return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **k: _chunks(*self.pieces))))
    monkeypatch.setattr(llm, "_pool_or_raise", lambda: SimpleNamespace(key="k", rotate=lambda *a: False))
    import groq
    monkeypatch.setattr(groq, "Groq", Fake(["<th", "ink>let me see", " more</thi", "nk>\n\nThe ", "answer [1]."]))
    assert "".join(llm.stream([{"role": "user", "content": "q"}])) == "The answer [1]."
    monkeypatch.setattr(groq, "Groq", Fake(["The ", "answer."]))
    assert "".join(llm.stream([{"role": "user", "content": "q"}])) == "The answer."


def test_follow_up_suggestions():
    with patch("precisionrag.llm.complete", return_value={"text": "1. What about managers?\n- What about managers\n\"Is breakfast included\"\nhotel limit?\nok"}):
        out = answer.suggest_follow_ups("hotel limit?", "180 euros [1].", ["Hotels up to 180 euros."])
    assert out == ["What about managers?", "Is breakfast included?"]      # numbered, duplicate, asked, too short removed
    assert answer.suggest_follow_ups("q", "a", []) == []


def test_ask_returns_follow_ups_and_stream_sends_them_last():
    _, h = new_ws()
    v1.STATE["retriever"].search.return_value.to_dict.return_value = {
        "hits": [HIT], "params": {"answerable": True}, "timings_ms": {"total": 30}}
    with patch("precisionrag.llm.complete", side_effect=[{"text": "Up to 180 euros [1]."}, {"text": "Is breakfast included?"}]):
        r = client.post("/v1/ask", headers=h, json={"question": "hotel limit?"}).json()
    assert r["follow_ups"] == ["Is breakfast included?"]
    with patch("precisionrag.llm.complete", return_value={"text": "Up to 180 euros [1]."}) as c:
        r = client.post("/v1/ask", headers=h, json={"question": "hotel limit?", "follow_ups": False}).json()
    assert r["follow_ups"] == [] and c.call_count == 1
    with patch("precisionrag.llm.stream", return_value=iter(["Up to 180 euros [1]."])), \
         patch("precisionrag.llm.complete", return_value={"text": "Is breakfast included?"}):
        body = client.post("/v1/ask/stream", headers=h, json={"question": "hotel limit?"}).text
    assert body.strip().split("\n\n")[-1] == 'event: follow_ups\ndata: ["Is breakfast included?"]'


def test_model_refusal_counts_as_not_found_but_still_suggests():
    _, h = new_ws()
    v1.STATE["retriever"].search.return_value.to_dict.return_value = {
        "hits": [HIT, {**HIT, "rank": 2}], "params": {"answerable": True}, "timings_ms": {"total": 30}}
    with patch("precisionrag.llm.complete", side_effect=[{"text": "The retrieved passages do not contain the answer."},
                                                         {"text": "What is the hotel limit?"}]):
        r = client.post("/v1/ask", headers=h, json={"question": "parking at the office?"}).json()
    assert r["found"] is False and r["answer"] is None and r["declined"] and r["follow_ups"] == ["What is the hotel limit?"]
    assert answer.is_refusal("The retrieved passages do not contain the answer") and not answer.is_refusal("Refunds take 5 days [1].")


def test_repeated_question_is_answered_from_cache_until_documents_change():
    ws, h = new_ws()
    search = v1.STATE["retriever"].search
    search.return_value.to_dict.return_value = {"hits": [HIT], "params": {"answerable": True}, "timings_ms": {"total": 30}}
    with patch("precisionrag.llm.complete", return_value={"text": "Up to 180 euros [1]."}) as c:
        first = client.post("/v1/ask", headers=h, json={"question": "Hotel limit?", "follow_ups": False}).json()
        calls = (search.call_count, c.call_count)
        again = client.post("/v1/ask", headers=h, json={"question": "hotel   limit", "follow_ups": False}).json()
        assert again["cached"] and again["answer"] == first["answer"] and (search.call_count, c.call_count) == calls
        streamed = client.post("/v1/ask/stream", headers=h, json={"question": "hotel limit?", "follow_ups": False}).text
        assert '"cached": true' in streamed and (search.call_count, c.call_count) == calls
        v1.STATE["registry"].bump(ws["id"])                       # a document changed
        fresh = client.post("/v1/ask", headers=h, json={"question": "hotel limit?", "follow_ups": False}).json()
        assert "cached" not in fresh and search.call_count > calls[0]
        n = search.call_count                                     # follow-ups depend on the conversation: never cached
        client.post("/v1/ask", headers=h, json={"question": "hotel limit?", "follow_ups": False,
                                                "history": [{"q": "a", "a": "b"}]})
        assert search.call_count > n


def test_adding_or_deleting_a_document_clears_cached_answers():
    ws, h = new_ws()
    before = v1.STATE["registry"].content_version(ws["id"])
    v1.STATE["docs"].delete.return_value = {"status": "deleted", "doc_id": "travel-policy"}
    client.delete("/v1/documents/travel-policy", headers=h)
    assert v1.STATE["registry"].content_version(ws["id"]) == before + 1


def test_gray_zone_lets_the_model_decide():
    _, h = new_ws()
    v1.STATE["retriever"].search.return_value.to_dict.return_value = {
        "hits": [HIT, {**HIT, "rank": 2}, {**HIT, "rank": 3}, {**HIT, "rank": 4}],
        "params": {"answerable": False, "maybe": True, "top_score": -8.7}, "timings_ms": {"total": 30}}
    with patch("precisionrag.llm.complete", return_value={"text": "Yes, 2 days a week with approval [1]."}) as c:
        r = client.post("/v1/ask", headers=h, json={"question": "can I work from home?", "follow_ups": False}).json()
    assert r["found"] is True and r["answer"].startswith("Yes") and "[4]" not in c.call_args.args[0][-1]["content"]
    with patch("precisionrag.llm.complete", return_value={"text": "The retrieved passages do not contain the answer."}):
        r = client.post("/v1/ask", headers=h, json={"question": "parking at the office?", "follow_ups": False}).json()
    assert r["found"] is False and r["answer"] is None and r["declined"]


def test_questions_in_other_languages_are_searched_in_english_and_in_their_own():
    assert answer.looks_english("How long do refunds take?") and answer.looks_english("Refund time?")
    assert not answer.looks_english("रिफंड में कितना समय लगता है?")
    assert not answer.looks_english("Combien de jours de congé avons-nous par an ?")
    _, h = new_ws()
    v1.STATE["retriever"].search.return_value.to_dict.return_value = {
        "hits": [HIT], "params": {"answerable": True}, "timings_ms": {"total": 30}}
    with patch("precisionrag.llm.complete", side_effect=[{"text": "How long do refunds take?"},
                                                         {"text": "रिफंड 5 कार्य दिवसों में होता है [1]।"}]) as c:
        r = client.post("/v1/ask", headers=h, json={"question": "रिफंड में कितना समय लगता है?", "follow_ups": False}).json()
    queries = [x.args[0] for x in v1.STATE["retriever"].search.call_args_list]
    assert queries == ["How long do refunds take?", "रिफंड में कितना समय लगता है?"]       # translated, then original
    assert r["searched_for"] == "How long do refunds take?" and r["answer"].startswith("रिफंड")
    assert "language the question is written in" in c.call_args.args[0][0]["content"]


def test_partial_answers_are_shown_but_count_as_gaps():
    assert answer.split_partial("[partial] The policy allows 2 days [1].") == (True, "The policy allows 2 days [1].")
    assert answer.split_partial("**[Partial]** x") == (True, "x")
    assert answer.split_partial("Five days [1].") == (False, "Five days [1].")
    pieces = ["[par", "tial", "] The policy", " allows 2 days [1]."]
    assert "".join(answer.strip_partial_stream(iter(pieces))) == "The policy allows 2 days [1]."
    assert "".join(answer.strip_partial_stream(iter(["[1", "] says five days."]))) == "[1] says five days."
    assert "".join(answer.strip_partial_stream(iter(["Yes", "."]))) == "Yes."
    _, h = new_ws()
    v1.STATE["retriever"].search.return_value.to_dict.return_value = {
        "hits": [HIT], "params": {"answerable": True}, "timings_ms": {"total": 30}}
    reply = "[partial] The policy allows 2 remote days a week [1]; it does not name specific days."
    with patch("precisionrag.llm.complete", return_value={"text": reply}):
        r = client.post("/v1/ask", headers=h, json={"question": "Can I work remotely on Fridays?", "follow_ups": False}).json()
    assert r["found"] and r["partial"] and r["answer"].startswith("The policy") and r["cited"] == [1]
    with patch("precisionrag.llm.stream", return_value=iter(["[partial", "] The policy", " allows 2 days [1]."])):
        body = client.post("/v1/ask/stream", headers=h, json={"question": "Fridays remote ok?", "follow_ups": False}).text
    assert "[partial" not in body.split("event: done")[0] and '"partial": true' in body
    summary = v1.STATE["questions"].summary(v1.STATE["registry"].resolve(h["X-API-Key"])["id"], 30)
    assert any("Fridays" in q["question"] for q in summary["unanswered"])     # the admin sees the gap
