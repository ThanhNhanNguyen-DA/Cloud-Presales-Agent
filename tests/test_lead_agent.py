"""Lead route: routing word, pre-fill extraction (never saved), and the UI payload."""

import sys
from datetime import date, time
from pathlib import Path
from unittest.mock import MagicMock, patch

from langchain_core.messages import AIMessage

from app.agents import lead_agent
from app.graph.supervisor import parse_route

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ui"))
from lead_form import lead_payload, parse_time  # noqa: E402


def test_lead_is_a_route():
    assert parse_route("Lead.") == "lead"


def test_lead_agent_exposes_the_tool_arguments_as_form_prefill():
    call = AIMessage(content="", tool_calls=[{"name": "prefill_form", "id": "1",
                                              "args": {"kind": "contact", "name": "An", "phone": "0912345678"}}])
    llm = MagicMock()
    llm.invoke.side_effect = [call, AIMessage(content="Form below.")]
    state = {"user_query": "Đặt lịch tư vấn, tên An, sđt 0912345678", "messages": []}
    with patch.object(lead_agent, "llm_with_tools", llm), patch("app.tools.lead_tools.supabase") as sb:
        out = lead_agent.lead_agent_node(state)
    assert out["form_prefill"] == {"kind": "contact", "name": "An", "phone": "0912345678"}
    assert out["raw_tool_output"] is None and out["final_response"] == "Form below."
    sb.table.assert_not_called()           # pre-fill only: the user submits the form


def test_ui_payload_drops_empty_fields_and_builds_the_slot():
    values = {"name": " An ", "email": "", "phone": "0912345678", "day": date(2026, 12, 1), "at": time(14, 0),
              "ccu": 0, "app_type": "java"}
    assert lead_payload("contact", values, "s1") == {
        "kind": "contact", "name": "An", "phone": "0912345678",
        "preferred_time": "2026-12-01T14:00:00", "session_id": "s1"}
    config = lead_payload("config", {**values, "ccu": 500, "day": None})
    assert config["requirements"] == {"ccu": 500, "app_type": "java"} and "preferred_time" not in config


def test_parse_time_is_best_effort():
    assert parse_time("2026-12-01 9:30") == (date(2026, 12, 1), time(9, 30))
    assert parse_time("tuần sau") == (None, None)
