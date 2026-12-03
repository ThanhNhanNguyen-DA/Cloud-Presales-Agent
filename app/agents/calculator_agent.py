"""
Calculator & Sizing Agent for the Presales Cloud system.
Uses LLM function calling (Groq, see GROQ_MODELS) to invoke the 3 calculation tools.
"""

from app.llm import get_chat_llm
from app.graph.state import GraphState
from app.agents.tool_agent import run_tool_agent
from app.tools.presales_tools import (
    calculate_backup_and_cost,
    size_web_app_vm,
    size_database_storage
)
from app.prompts import load


TOOLS = [calculate_backup_and_cost, size_web_app_vm, size_database_storage]

llm = get_chat_llm(temperature=0)
llm_with_tools = llm.bind_tools(TOOLS)

SYSTEM_PROMPT = load("calculator_agent")


def calculator_agent_node(state: GraphState) -> dict:
    """Calculator Agent node: answers cost / backup / VM / storage sizing questions with the calculation tools. (Loop, error handling and retry feedback: app/agents/tool_agent.py.)"""
    return run_tool_agent(
        state, llm_with_tools=llm_with_tools, tools=TOOLS, system_prompt=SYSTEM_PROMPT
    )
