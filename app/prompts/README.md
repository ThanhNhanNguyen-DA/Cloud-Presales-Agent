# System prompts

The system prompts of the five main agents live here as Markdown. Edit the text freely;
code only loads it (`app/prompts/__init__.py`). Restart the API after an edit. Internal
notes (retry / tool-budget notes, HyDE, reviewed-correction usage), the fact-check warnings
and the grading/evaluation prompts stay in code.

`{{brand}}` at the top of a prompt is replaced by `brand.md`: company identity, name, tone and the
instruction-protection rule, shared by every agent. Write it once there; `{{brand}}` must be the
first line of each prompt. The UI repeats the identity in `ui/lib/brand.ts`: keep them in step.

| File | Used by | Placeholders it MUST keep |
|---|---|---|
| `brand.md` | inserted into every `{{brand}}` | none |
| `supervisor_routing.md` | supervisor: picks calculator / document / lead / general. Reply must be one of those words | `{history_section}`, `LATEST question: {query}` (tests read that label) |
| `general.md` | greetings, small talk, general cloud concepts, competitor questions | none; keep `RULE 1` before `Otherwise:` (tested) |
| `document_agent.md` | answers from our documentation (RAG) | none |
| `calculator_agent.md` | cost / sizing calculations | none |
| `lead_agent.md` | contact, consultation booking and configuration-request forms | none |

Rules:
- `supervisor_routing.md` (and `brand.md`, which is inserted into it) go through Python
  `str.format`: write a literal brace as `{{` / `}}`, and keep only the placeholders listed above.
  `tests/test_prompts.py` fails if a brace or placeholder is wrong.
- Changing a prompt changes behaviour: rerun `python -m evals.eval_e2e` (and
  `python -m scripts.eval_orchestrator` for routing) before relying on it.
- `eval_e2e` is offline by default and does not run the prompts; use `--live` to judge a prompt change.
  `eval_orchestrator` needs `--models`, e.g. `--models groq:qwen/qwen3.8-27b --suites routing`.
- Cached answers outlive a restart (Redis, `ANSWER_CACHE_TTL_SECONDS`); clear them after a prompt change.
