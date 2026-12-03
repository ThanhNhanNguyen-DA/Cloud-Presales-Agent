"""
Document Agent for RAG-based lookup of technical documentation, SLA, security, and compliance info.
Uses semantic search over cloud_documents table via Supabase vector similarity.
"""

from app.llm import get_chat_llm
from app.graph.state import GraphState
from app.agents.tool_agent import run_tool_agent
from app.tools.rag_tools import search_cloud_documents
from app.prompts import load


TOOLS = [search_cloud_documents]

llm = get_chat_llm(temperature=0)
llm_with_tools = llm.bind_tools(TOOLS)

SYSTEM_PROMPT = load("document_agent")


def document_agent_node(state: GraphState) -> dict:
    """Document Agent node: answers SLA / security / compliance questions from the RAG document store. (Loop, error handling and retry feedback: app/agents/tool_agent.py.)"""
    return run_tool_agent(
        state, llm_with_tools=llm_with_tools, tools=TOOLS, system_prompt=SYSTEM_PROMPT
    )
