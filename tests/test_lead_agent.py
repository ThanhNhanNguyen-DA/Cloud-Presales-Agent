"""Lead route: routing word, pre-fill extraction (never saved)."""

from unittest.mock import MagicMock, patch

from langchain_core.messages import AIMessage

from app.agents import lead_agent
from app.graph.supervisor import parse_route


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
