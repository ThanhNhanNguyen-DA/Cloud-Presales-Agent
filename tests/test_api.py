"""
Tests for the FastAPI backend (Phase 9) using FastAPI's TestClient.

The graph and the feedback tool are mocked so the suite is deterministic and does
not require a live Groq/Supabase connection (the same pattern as the other tests).
"""

from unittest.mock import patch, AsyncMock
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app, headers={"X-API-Key": "test-api-key"})


def test_health_check():
    with patch("app.main._ping_database"):
        response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "database": "ok"}


def test_health_reports_an_unreachable_database_without_failing_liveness():
    with patch("app.main._ping_database", side_effect=ConnectionError("Name or service not known")):
        response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "degraded", "database": "unreachable"}


def test_chat_endpoint():
    """The endpoint is async, runs the graph via ainvoke, and returns the live RAGAS scorecard."""
    mock_result = {"route": "general", "final_response": "Hello! How can I help you today?",
                   "raw_tool_output": None}
    ragas = {"faithfulness": None, "answer_relevancy": 0.7}
    with patch("app.main.graph") as mock_graph, \
         patch("app.main.evaluate_answer_async", new=AsyncMock(return_value=ragas)) as mock_eval:
        mock_graph.ainvoke = AsyncMock(return_value=mock_result)
        response = client.post("/chat", json={"query": "Hello"})

    assert response.status_code == 200
    data = response.json()
    assert len(data["response"]) > 0
    assert data["route"] == "general"
    mock_eval.assert_awaited()          # scored live, after the answer
    assert data["ragas"] == ragas       # returned with the answer


def test_chat_stream_endpoint():
    # With stream_mode=["updates","messages"], the graph yields (mode, payload) tuples.
    async def fake_stream(_state, **_kwargs):  # **_kwargs absorbs stream_mode=[...]
        yield ("updates", {"supervisor": {"route": "general", "final_response": None}})
        yield ("updates", {"general": {"route": "general", "final_response": "Hi there!"}})

    ragas = {"faithfulness": None, "answer_relevancy": 0.7}
    with patch("app.main.graph") as mock_graph, \
         patch("app.main.evaluate_answer_async", new=AsyncMock(return_value=ragas)):
        mock_graph.astream = fake_stream
        response = client.post("/chat/stream", json={"query": "Hello"})

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    body = response.text
    assert '"type": "progress"' in body
    assert '"node": "supervisor"' in body
    assert '"type": "ragas"' in body    # live scorecard emitted after the answer
    assert '"type": "final"' in body
    assert "Hi there!" in body


def _post_feedback(payload):
    """
    Call /feedback through the REAL `store_feedback` function (so its input schema is
    genuinely validated), with only the DB and the embedding model mocked. These tests
    used to hit the live Supabase project and insert fake corrections into the feedback
    memory on every run.
    """
    with patch("app.tools.memory_tools.embed_text", return_value=[0.0] * 512), \
         patch("app.tools.memory_tools.supabase") as mock_sb:
        response = client.post("/feedback", json=payload)
    return response, mock_sb


def test_feedback_endpoint_upvote_no_correction():
    """Upvote case: `store_feedback` must accept correction=None."""
    response, mock_sb = _post_feedback({
        "query": "test query",
        "response": "test response",
        "is_positive": True,
        "correction": None
    })

    assert response.status_code == 200
    assert "recorded successfully" in response.json()["message"]
    mock_sb.table.assert_called_once_with("cloud_feedback_memory")
    row = mock_sb.table.return_value.insert.call_args.args[0]
    assert row["is_positive"] is True and row["user_correction"] is None


def test_feedback_endpoint_downvote_with_correction():
    """Downvote case with a correction string."""
    response, mock_sb = _post_feedback({
        "query": "test query",
        "response": "wrong response",
        "is_positive": False,
        "correction": "The correct answer is X."
    })

    assert response.status_code == 200
    assert "recorded successfully" in response.json()["message"]
    row = mock_sb.table.return_value.insert.call_args.args[0]
    assert row["is_positive"] is False
    assert row["user_correction"] == "The correct answer is X."


if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v", "-s"])


def _post_lead(body):
    from unittest.mock import MagicMock
    with patch("app.tools.lead_tools.supabase") as sb:
        sb.table.return_value.insert.return_value.execute.return_value = MagicMock(data=[{"id": "lead-1"}])
        return client.post("/leads", json=body), sb


def test_lead_requires_email_or_phone_and_validates_them():
    assert _post_lead({"kind": "contact", "name": "An"})[0].status_code == 422
    assert _post_lead({"kind": "contact", "name": "An", "email": "not-an-email"})[0].status_code == 422


def test_contact_lead_is_saved_with_the_requested_slot():
    response, sb = _post_lead({"kind": "contact", "name": "An", "phone": "0912 345 678",
                               "preferred_time": "2026-12-01T14:00:00", "session_id": "s1"})
    assert response.status_code == 200 and response.json() == {"id": "lead-1", "sizing": None}
    sb.table.assert_called_once_with("cloud_leads")
    row = sb.table.return_value.insert.call_args.args[0]
    assert row["preferred_time"].startswith("2026-12-01T14:00") and row["session_id"].endswith(":s1")


def test_config_lead_gets_sizing_from_the_calculator_tools():
    response, sb = _post_lead({"kind": "config", "name": "An", "email": "an@example.com",
                               "requirements": {"app_type": "java", "ccu": 500}})
    sizing = response.json()["sizing"]
    assert response.status_code == 200 and set(sizing) == {"vm"} and "error" not in sizing["vm"]
    assert sb.table.return_value.insert.call_args.args[0]["sizing"] == sizing


def test_chat_returns_the_lead_form_and_does_not_cache_it():
    result = {"route": "lead", "final_response": "Form below.", "raw_tool_output": None,
              "form_prefill": {"kind": "contact", "name": "An"}}
    with patch("app.main.graph") as mock_graph, patch("app.main.cache") as cache, \
         patch("app.main.evaluate_answer_async", new=AsyncMock(return_value={})):
        cache.get_answer.return_value = None
        mock_graph.ainvoke = AsyncMock(return_value=result)
        response = client.post("/chat", json={"query": "Tôi muốn đặt lịch tư vấn"})
    assert response.json()["form"] == {"kind": "contact", "name": "An"}
    cache.put_answer.assert_not_called()
