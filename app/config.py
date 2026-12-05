import os
from dotenv import load_dotenv

load_dotenv()

# Groq is the LLM provider (GPT-OSS 120B, Qwen3.8 fallback). Embeddings are an API call too
# (app/tools/embedding_tool.py); only the reranker runs locally (app/tools/reranker.py).
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
SUPABASE_URL = os.getenv("SUPABASE_URL")
# The backend needs a key that bypasses RLS (sql/migrations/002_security.sql denies anon /
# publishable keys): the new-format secret key (sb_secret_…), or a legacy service_role key in
# SUPABASE_KEY. SUPABASE_KEY wins when set, so tests / offline evals keep their dummy key.
SUPABASE_KEY = os.getenv("SUPABASE_KEY") or os.getenv("SUPABASE_SECRET_KEY")
# Qwen3-Embedding-0.6B served by any OpenAI-compatible /embeddings endpoint, truncated via MRL to
# EMBEDDING_DIM. Must stay the model that embedded the stored vectors, or re-ingest everything.
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "@cf/qwen/qwen3-embedding-0.6b")  # Cloudflare Workers AI name
EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIM", "512"))
# Cloudflare: https://api.cloudflare.com/client/v4/accounts/<ACCOUNT_ID>/ai/v1/embeddings (free daily quota).
EMBEDDING_API_URL = os.getenv("EMBEDDING_API_URL")
EMBEDDING_API_KEY = os.getenv("EMBEDDING_API_KEY")

# Ordered model chains. FallbackChatLLM (app/llm.py) tries them in order and moves on when a
# model is rate-limited, removed, or returns an invalid tool call. Each entry is
# "provider:model" (groq | gemini | hf) or a bare Groq model name.
#   LLM_MODELS          default chain (specialist agents, general answers); GROQ_MODELS is
#                       accepted as the old name.
#   <ROLE>_MODELS       optional per-role chain: SUPERVISOR_MODELS, GRADER_MODELS, JUDGE_MODELS.
# Default chain (benchmarks: scripts/eval_orchestrator.py, 16 tool-calling cases):
#   gpt-oss-120b  tools 1.00 · gpt-oss-20b tools 1.00 · gemini-3.5-flash-lite tools 1.00 (slow on
#   the free tier, skipped without GEMINI_API_KEY). qwen3.8-27b is NOT in the agent chain: it
#   produced invalid tool names (tools 0.44); it is the supervisor's model instead (no tools).
# (The Llama 3.x models used originally were removed from Groq in 2026.)
DEFAULT_MODELS = "openai/gpt-oss-120b,openai/gpt-oss-20b,gemini:gemini-3.5-flash-lite"


def _model_list(value: str) -> list[str]:
    return [m.strip() for m in value.split(",") if m.strip()]


GROQ_MODELS = _model_list(os.getenv("LLM_MODELS") or os.getenv("GROQ_MODELS") or DEFAULT_MODELS)


# Per-role defaults, chosen with scripts/eval_orchestrator.py (54 routing questions, vi/en):
# qwen3.8-27b routed 100% correctly at 0.35 s p50 (gpt-oss-120b: 98%, 0.75 s) — and moving
# routing off gpt-oss-120b leaves more of its free-tier quota for the agents and the grader.
ROLE_DEFAULTS = {"supervisor": "qwen/qwen3.8-27b,openai/gpt-oss-120b"}


def models_for(role: str | None = None) -> list[str]:
    """Model chain for a role: <ROLE>_MODELS env, else the role default, else the default chain."""
    if role:
        override = _model_list(os.getenv(f"{role.upper()}_MODELS", "") or ROLE_DEFAULTS.get(role, ""))
        if override:
            return override
    return GROQ_MODELS


def _unset(value: str | None) -> bool:
    """Empty, or still the placeholder copied from .env.example / .env.staging.example."""
    v = (value or "").strip().lower()
    return not v or "change-me" in v or "your_" in v or "your-" in v


def validate_config(server: bool = False) -> None:
    """
    Fail fast when a required setting is missing (or still a placeholder), listing all of them.

    Called when the API starts (server=True) and before the first Supabase client is built,
    not at import time — so tests and tooling can import the app without a real .env.
    `server=True` adds the API keys, which scripts (ingestion, evals) don't need.
    AUTH_DISABLED=true (throwaway local runs) waives them, as app/security.py allows.
    """
    required = [
        ("GROQ_API_KEY", GROQ_API_KEY),
        ("SUPABASE_URL", SUPABASE_URL),
        ("SUPABASE_SECRET_KEY (or SUPABASE_KEY)", SUPABASE_KEY),
        ("EMBEDDING_API_URL", EMBEDDING_API_URL),
        ("EMBEDDING_API_KEY", EMBEDDING_API_KEY),
    ]
    if server and os.getenv("AUTH_DISABLED", "").strip().lower() not in {"1", "true", "yes"}:
        required += [("API_KEYS", os.getenv("API_KEYS")), ("ADMIN_API_KEY", os.getenv("ADMIN_API_KEY"))]
    missing = [name for name, value in required if _unset(value)]
    if missing:
        raise ValueError(
            f"Missing or placeholder settings: {', '.join(missing)}. "
            "Set them in the environment or .env (see .env.example / .env.staging.example)."
        )
