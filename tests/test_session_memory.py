"""GET /history: lets a reloaded UI restore its conversation."""

from unittest.mock import patch

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage

from app.main import app
from tests.conftest import TEST_API_KEY

client = TestClient(app, headers={"X-API-Key": TEST_API_KEY})


def test_history_endpoint_is_scoped_to_the_caller():
    msgs = [HumanMessage("Backup 10GB?"), AIMessage("16,7 phút")]
    with patch("app.main.load_conversation_history", return_value=msgs) as load:
        resp = client.get("/history", params={"session_id": "abc-1"})
    assert resp.json() == {"messages": [{"role": "user", "content": "Backup 10GB?"},
                                        {"role": "assistant", "content": "16,7 phút"}]}
    assert load.call_args.args[0] == "tester:abc-1"          # namespaced by API key


def test_history_endpoint_validates_input():
    assert client.get("/history", params={"session_id": "../etc"}).status_code == 422
    assert TestClient(app).get("/history", params={"session_id": "a"}).status_code == 401
