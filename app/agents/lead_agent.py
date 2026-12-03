"""
Lead Agent: the user wants to be contacted, book a consultation, or send configuration needs.
It only pre-fills a form from what the user already said (tool `prefill_form`); the user
reviews and submits it in the UI (POST /leads). Nothing is saved from here.
"""

import ast

from app.agents.tool_agent import run_tool_agent
from app.graph.state import GraphState
from app.llm import get_chat_llm
from app.tools.lead_tools import prefill_form
from app.prompts import load

TOOLS = [prefill_form]

llm = get_chat_llm(temperature=0)
llm_with_tools = llm.bind_tools(TOOLS)

SYSTEM_PROMPT = load("lead_agent")


def lead_agent_node(state: GraphState) -> dict:
    """Run the tool loop, then expose the last prefill_form call's fields as `form_prefill`."""
    result = run_tool_agent(state, llm_with_tools=llm_with_tools, tools=TOOLS, system_prompt=SYSTEM_PROMPT)
    form = None
    for entry in (result.get("raw_tool_output") or "").split("\n---\n"):
        if entry.startswith("prefill_form(") and " -> " in entry:
            try:
                form = ast.literal_eval(entry.split(" -> ", 1)[1]).get("form")
            except (ValueError, SyntaxError, AttributeError):
                pass
    # Not a fact-checked answer: keep raw_tool_output out of grading/RAGAS context.
    return {**result, "raw_tool_output": None, "form_prefill": form}
