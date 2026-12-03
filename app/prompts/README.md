# System prompts

The system prompts of the five main agents live here as Markdown. Edit the text freely;
code only loads it (`app/prompts/__init__.py`). Restart the API after an edit. Internal
notes (retry / tool-budget notes, HyDE, reviewed-correction usage), the fact-check warnings
and the grading/evaluation prompts stay in code.

`{{brand}}` at the top of a prompt is replaced by `brand.md`: company identity, name and tone,
shared by every agent. Write it once there.

| File | Used by | Placeholders it MUST keep |
|---|---|---|
| `brand.md` | inserted into every `{{brand}}` | none |
| `supervisor_routing.md` | supervisor: picks calculator / document / lead / general. Reply must be one of those words | `{history_section}`, `{query}` |
| `general.md` | greetings, small talk, general cloud concepts, competitor questions | none |
| `document_agent.md` | answers from our documentation (RAG) | none |
| `calculator_agent.md` | cost / sizing calculations | none |
| `lead_agent.md` | contact, consultation booking and configuration-request forms | none |

Rules:
- `supervisor_routing.md` (and `brand.md`, which is inserted into it) go through Python
  `str.format`: write a literal brace as `{{` / `}}`, and keep only the placeholders listed above.
  `tests/test_prompts.py` fails if a brace or placeholder is wrong.
- Changing a prompt changes behaviour: rerun `python -m evals.eval_e2e` (and
  `python -m scripts.eval_orchestrator` for routing) before relying on it.
