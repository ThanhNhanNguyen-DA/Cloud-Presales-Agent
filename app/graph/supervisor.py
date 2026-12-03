"""
Supervisor node for routing user queries to appropriate handlers.
Includes mandatory experience retrieval before routing.
Uses the LLM (Groq, see GROQ_MODELS) to classify intent into one of 4 groups.
"""

import logging
import re

from langchain_core.messages import HumanMessage

from app.llm import get_chat_llm
from app.graph.state import GraphState, Route
from app.tools.memory_tools import retrieve_past_experiences
from app.prompts import load

logger = logging.getLogger(__name__)


llm = get_chat_llm(temperature=0, role="supervisor")

ROUTING_PROMPT = load("supervisor_routing")


def _format_history_for_routing(messages, max_messages: int = 4) -> str:
    """Render the last few turns as a compact block for the routing prompt (empty if none)."""
    if not messages:
        return ""
    recent = messages[-max_messages:]
    lines = []
    for m in recent:
        role = "User" if isinstance(m, HumanMessage) else "Assistant"
        text = (m.content or "").strip().replace("\n", " ")
        if len(text) > 300:
            text = text[:300] + "…"
        lines.append(f"{role}: {text}")
    return "\nRecent conversation:\n" + "\n".join(lines) + "\n"


VALID_ROUTES: tuple[Route, ...] = ("calculator", "document", "lead", "general")
_ROUTE_WORD = re.compile(r"\b(" + "|".join(VALID_ROUTES) + r")\b")


def parse_route(content) -> Route:
    """
    Extract the route from the classifier's reply.

    Tolerates casing, punctuation, quotes or extra words ("Calculator.", "**document**",
    "Route: document"); the first valid route word wins. Falls back to "general".
    """
    text = content if isinstance(content, str) else str(content or "")
    match = _ROUTE_WORD.search(text.lower())
    return match.group(1) if match else "general"


def supervisor_node(state: GraphState) -> dict:
    """
    Supervisor node:
    1. Retrieves past (reviewed) corrections — mandatory, not an LLM decision.
    2. Classifies the question into one of the 4 routes, using the recent conversation so
       follow-ups ("and the monthly cost?") classify correctly.

    Returns the partial state update {"route", "retrieved_experience"}.
    """
    query = state["user_query"]
    experience_context = retrieve_past_experiences(query)

    history_section = _format_history_for_routing(state.get("messages") or [])
    prompt = ROUTING_PROMPT.format(query=query, history_section=history_section)
    route = parse_route(llm.invoke(prompt).content)
    logger.info("route=%s corrections=%s", route, "yes" if experience_context else "no")
    return {"route": route, "retrieved_experience": experience_context}
