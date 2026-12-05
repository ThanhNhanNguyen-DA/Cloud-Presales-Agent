"""
Shared embedding helper: Qwen3-Embedding-0.6B through an OpenAI-compatible /embeddings API.

The model is natively 1024-dim but trained with Matryoshka (MRL), so the vector is truncated
to EMBEDDING_DIM (512) and L2-normalized here, exactly as sentence-transformers did when the
stored vectors were made locally. Normalized vectors keep pgvector's `<=>` cosine correct.

Settings: EMBEDDING_API_URL, EMBEDDING_API_KEY, EMBEDDING_MODEL, EMBEDDING_DIM.
Used by the Document Agent (RAG), the Feedback Memory, canned answers and the ingestion scripts.
"""
import math

import requests

from app.config import EMBEDDING_API_KEY, EMBEDDING_API_URL, EMBEDDING_DIM, EMBEDDING_MODEL

# The model's built-in "query" prompt (config_sentence_transformers.json); documents get none.
QUERY_PROMPT = "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:"

_session = requests.Session()


def _request_embedding(text: str) -> list[float]:
    """One API call; returns the provider's full-size vector."""
    response = _session.post(
        EMBEDDING_API_URL,
        headers={"Authorization": f"Bearer {EMBEDDING_API_KEY}"},
        json={"model": EMBEDDING_MODEL, "input": [text], "encoding_format": "float"},
        timeout=15,
    )
    response.raise_for_status()
    return response.json()["data"][0]["embedding"]


def _truncate_normalize(vector: list[float]) -> list[float]:
    vector = vector[:EMBEDDING_DIM]
    if len(vector) != EMBEDDING_DIM:
        raise ValueError(f"Embedding API returned {len(vector)} dims, expected >= {EMBEDDING_DIM}")
    norm = math.sqrt(sum(v * v for v in vector))
    if not norm or not math.isfinite(norm):
        raise ValueError("Embedding API returned an empty or invalid vector")
    return [v / norm for v in vector]


def embed_text(text: str) -> list:
    """Embed a DOCUMENT (no prompt). Returns EMBEDDING_DIM L2-normalized floats."""
    return _truncate_normalize(_request_embedding(text))


def embed_query(text: str) -> list:
    """
    Embed a search QUERY. Qwen3-Embedding is trained with an instruction prefix on the query
    side only. Measured on evals/retrieval/ranking.json: MRR@10 0.81 -> 0.83 with the prefix.
    """
    return _truncate_normalize(_request_embedding(QUERY_PROMPT + text))
