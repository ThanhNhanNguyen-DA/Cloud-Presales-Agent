"""
Cross-encoder reranking for RAG results (local model, CPU or GPU).

Vector search gives a candidate list fast; a cross-encoder then reads (question, chunk)
pairs together and re-scores them. Measured on evals/retrieval/ranking.json (60 questions):

    first stage only                      Hit@1 0.72  MRR 0.83
    + BAAI/bge-reranker-v2-m3             Hit@1 0.83  MRR 0.89   ~25 s/query on CPU
    + mmarco-mMiniLMv2-L12 (default)      Hit@1 0.78  MRR 0.86   ~4 s/query on CPU (16 threads)

Voyage's hosted reranker was tried: its free tier (3 requests/min without a card) left most
questions without passages. Scores use a sigmoid scale, NOT calibrated probabilities of answer correctness.
RERANK_MIN_SCORE (default 0.1) is a provisional relevance cutoff. Calibrate it on
reviewed positive AND negative queries with scripts.calibrate_retrieval.

Settings: RERANK_ENABLED (default true), RERANK_MODEL, RERANK_MIN_SCORE.
The model is loaded lazily (and warmed up at API start-up, see app/main.py).
"""

from __future__ import annotations

import logging
import math
import os
import re
import threading
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)

RERANK_MODEL = os.getenv("RERANK_MODEL", "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1")
RERANK_MIN_SCORE = float(os.getenv("RERANK_MIN_SCORE", "0.1"))
if not math.isfinite(RERANK_MIN_SCORE) or not 0 <= RERANK_MIN_SCORE <= 1:
    raise ValueError("RERANK_MIN_SCORE must be a finite value in [0, 1].")


_model = None
_lock = threading.Lock()


def rerank_enabled() -> bool:
    return os.getenv("RERANK_ENABLED", "true").strip().lower() not in {"0", "false", "no"}


def get_reranker():
    """Load the cross-encoder once (fp16 on GPU); thread-safe."""
    global _model
    if _model is None:
        with _lock:
            if _model is None:
                import torch
                from sentence_transformers import CrossEncoder

                kwargs = {"torch_dtype": torch.float16} if torch.cuda.is_available() else {}
                _model = CrossEncoder(RERANK_MODEL, max_length=512, model_kwargs=kwargs,
                                      activation_fn=torch.nn.Sigmoid())
                logger.info("Loaded reranker %s", RERANK_MODEL)
    return _model


@dataclass
class RerankResult:
    documents: list[dict[str, Any]]
    status: str  # scored | disabled | unavailable
    threshold: float


def rank_documents(query: str, docs: list[dict[str, Any]], top_k: int,
                   min_score: float = RERANK_MIN_SCORE) -> RerankResult:
    """Filter scored evidence; a model failure never silently bypasses the cutoff."""
    if not docs:
        return RerankResult([], "scored", min_score)
    if not rerank_enabled():
        return RerankResult(docs[:top_k], "disabled", min_score)
    try:
        scores = get_reranker().predict([(query, d["content"]) for d in docs], batch_size=16)
        scores = [float(score) for score in scores]
        if len(scores) != len(docs) or any(not math.isfinite(s) or not 0 <= s <= 1 for s in scores):
            raise ValueError("Invalid reranker scores")
    except Exception as exc:  # noqa: BLE001 - never lose the answer because of the reranker
        logger.warning("Reranking unavailable; returning no unverified passages: %s", exc)
        return RerankResult([], "unavailable", min_score)
    ranked = sorted(
        ({**d, "rerank_score": float(s)} for d, s in zip(docs, scores, strict=True)),
        key=lambda d: d["rerank_score"], reverse=True,
    )
    # Repeated ingestion must not fill the context with copies of the same passage.
    unique, seen = [], {}
    for doc in ranked:
        key = (re.sub(r"\s+", " ", doc["content"]).strip().casefold(),
               doc.get("service_name"), (doc.get("metadata") or {}).get("provider"))
        if doc["rerank_score"] < min_score:
            continue
        if key in seen:
            if doc.get("id"):
                seen[key].setdefault("duplicate_ids", []).append(doc["id"])
            continue
        unique.append(doc)
        seen[key] = doc
    return RerankResult(unique[:top_k], "scored", min_score)



COMPRESS_MIN_SCORE = float(os.getenv("COMPRESS_MIN_SCORE", "0.05"))
COMPRESS_MIN_CHARS = 400   # shorter chunks are already focused
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+|\n+")


def _is_table(text: str) -> bool:
    """Price/spec tables lose their meaning when split into 'sentences'."""
    lines = [line for line in text.splitlines() if line.strip()]
    return "|" in text or (len(lines) >= 3 and sum(bool(re.search(r"\d", line)) for line in lines) > len(lines) * 0.6)


def compress_documents(query: str, docs: list[dict[str, Any]],
                       min_score: float = COMPRESS_MIN_SCORE) -> list[dict[str, Any]]:
    """
    Keep only the sentences of each passage the cross-encoder finds relevant to the query,
    plus their neighbours (definitions, conditions). Metadata is untouched, so citations and
    the grounding check still work. Any doubt (short chunk, table, model error, nothing kept)
    keeps the passage whole: dropping evidence is worse than a longer context.
    """
    plans = []  # (doc index, sentences)
    for i, doc in enumerate(docs):
        text = doc.get("content") or ""
        if len(text) >= COMPRESS_MIN_CHARS and not _is_table(text):
            sentences = [s.strip() for s in _SENTENCE_END.split(text) if s.strip()]
            if len(sentences) > 2:
                plans.append((i, sentences))
    if not plans:
        return docs
    pairs = [(query, s) for _, sentences in plans for s in sentences]
    try:
        scores = [float(s) for s in get_reranker().predict(pairs, batch_size=32)]
        if len(scores) != len(pairs):
            raise ValueError("Invalid reranker scores")
    except Exception as exc:  # noqa: BLE001 - compression is optional
        logger.warning("Context compression unavailable: %s", exc)
        return docs
    result = list(docs)
    pos = 0
    for i, sentences in plans:
        own = scores[pos:pos + len(sentences)]
        pos += len(sentences)
        keep = {j + d for j, s in enumerate(own) if s >= min_score for d in (-1, 0, 1)}
        keep = sorted(k for k in keep if 0 <= k < len(sentences))
        if not keep or len(keep) == len(sentences):
            continue
        parts, previous = [], None
        for k in keep:
            if previous is not None and k != previous + 1:
                parts.append("…")
            parts.append(sentences[k])
            previous = k
        original = docs[i]["content"]
        result[i] = {**docs[i], "content": " ".join(parts), "compressed": True,
                     "original_chars": len(original)}
    return result
