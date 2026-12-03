"""app/prompts/*.md: every prompt loads, the brand is inserted, and placeholders still format."""

from pathlib import Path

import pytest

from app import prompts

PROMPT_DIR = Path(prompts.__file__).parent
NAMES = sorted(p.stem for p in PROMPT_DIR.glob("*.md") if p.stem != "README")


@pytest.mark.parametrize("name", NAMES)
def test_every_prompt_loads_non_empty_with_brand_inserted(name):
    text = prompts.load(name)
    assert text.strip() and "{{brand}}" not in text


def test_routing_prompt_keeps_exactly_its_placeholders():
    from app.graph.supervisor import ROUTING_PROMPT
    # KeyError / ValueError on a stray or missing brace
    assert "QUESTION-X" in ROUTING_PROMPT.format(query="QUESTION-X", history_section="")


def test_persona_prompts_share_the_brand():
    from app.agents import calculator_agent, document_agent, lead_agent
    from app.graph.builder import GENERAL_SYSTEM_PROMPT
    from app.graph.supervisor import ROUTING_PROMPT
    for text in (calculator_agent.SYSTEM_PROMPT, document_agent.SYSTEM_PROMPT, lead_agent.SYSTEM_PROMPT,
                 GENERAL_SYSTEM_PROMPT, ROUTING_PROMPT):
        assert text.startswith(prompts.BRAND)
