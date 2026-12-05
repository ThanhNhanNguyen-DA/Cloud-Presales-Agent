"""
RAG tools: semantic search over `cloud_documents` with cross-encoder reranking.

Pipeline:
  vector candidates (+ optional HyDE vector candidates) + optional keyword candidates
  -> reciprocal rank fusion -> provenance/scope checks -> rerank -> relevance cutoff
  -> top TOP_K (optionally compressed to their relevant sentences) with sources.

The LLM chooses only the query (and a category filter); thresholds and counts
are fixed here — the model used to pick values like match_count=10, threshold=0.5.

* search_cloud_documents — OUR documentation (SLA, security, features…).
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from langchain_core.tools import tool

from app.db.supabase_client import supabase
from app.observability import _request_id
from app.retrieval.log_format import format_retrieval_record, readable_log_path
from app.tools.embedding_tool import embed_query
from app.retrieval.ranking import eligible_documents, expand_aliases, lexical_query, reciprocal_rank_fusion
from app.tools.reranker import RERANK_MIN_SCORE, compress_documents, rank_documents

logger = logging.getLogger(__name__)

CANDIDATES = 15            # vector-search candidates handed to the reranker
TOP_K = 4                  # chunks returned to the agent
VECTOR_THRESHOLD = 0.3     # loose: the reranker does the real filtering
# Microsoft/Azure customer stories (scripts/pdf_casestudy_chunker.py): partner reference
# material, not CMC Cloud's own documentation. Searched only when explicitly requested.
CASE_STUDY_CATEGORY = "CaseStudy"


HYDE_PROMPT = """Write 2-3 sentences that could appear in CMC Cloud's product documentation and
answer the question below. Write in the SAME language as the question. Do not add a preamble.

Question: {query}"""


def _flag(name: str, default: str = "false") -> bool:
    return os.getenv(name, default).strip().lower() not in {"0", "false", "no", ""}


def _hyde_passage(query: str) -> str | None:
    """
    HyDE: a hypothetical answer passage, embedded as an extra vector query. It may contain
    invented facts; that is harmless here because it only proposes candidates — the reranker
    scores every candidate against the ORIGINAL question, and the keyword channel never sees it.
    """
    from app.llm import get_chat_llm  # lazy: retrieval evals import this module without an LLM

    try:
        llm = get_chat_llm(temperature=0, rate_limit_max_retries=0)  # never stall retrieval
        text = str(llm.invoke(HYDE_PROMPT.format(query=query)).content or "").strip()
        return text or None
    except Exception as exc:  # noqa: BLE001 - HyDE is optional; the plain query still searches
        logger.warning("HyDE passage unavailable: %s", exc)
        return None


@dataclass
class RetrievalResult:
    documents: list[dict]
    method: str
    rerank_status: str
    threshold: float
    notes: list[str] = field(default_factory=list)


class VectorCandidates(list):
    def __init__(self, rows: list[dict], *, legacy: bool = False):
        super().__init__(rows)
        self.legacy = legacy


def _missing_rpc(exc: Exception) -> bool:
    text = str(exc).lower()
    return getattr(exc, "code", None) == "PGRST202" or any(
        marker in text for marker in ("function does not exist", "could not find the function")
    )


def _vector_search(query: str, *, category: str | None = None,
                   exclude: list[str] | None = None) -> list[dict]:
    """
    Candidates from the RPC. Uses the migration-003 signature (exclude_categories);
    if the database hasn't been migrated yet, falls back to the original
    signature and applies the same filters in Python.
    """
    params = {"query_embedding": embed_query(query), "match_threshold": VECTOR_THRESHOLD,
              "match_count": CANDIDATES, "filter_category": category}
    try:
        rows = supabase.rpc("match_cloud_documents", {
            **params, "exclude_categories": exclude}).execute().data or []
        return VectorCandidates(rows)
    except Exception as exc:  # noqa: BLE001 - old function signature (migration 003 not run)
        if not _missing_rpc(exc):
            raise
        logger.warning("Legacy document RPC in use; apply migration 003 (code=%s).",
                       getattr(exc, "code", "missing_function"))
    params["match_count"] = CANDIDATES * 4
    rows = supabase.rpc("match_cloud_documents", params).execute().data or []
    rows = [r for r in rows if not exclude or r.get("category") not in exclude]
    return VectorCandidates(rows[:CANDIDATES], legacy=True)


# JSONL for analysis + a sibling .log for readers (empty path = both off).
# Passage text is not stored, only ids, sources and scores.
RETRIEVAL_LOG_PATH = os.getenv("RETRIEVAL_LOG_PATH", "logs/retrieval.jsonl")
_log_lock = threading.Lock()


def _log_retrieval(question: str, query: str, category: str | None, candidates: int,
                   result: RetrievalResult, seconds: float) -> None:
    if not RETRIEVAL_LOG_PATH:
        return
    record = {
        "ts": datetime.now(UTC).isoformat(timespec="seconds"), "request_id": _request_id.get(),
        "question": question, "expanded_query": query if query != question else None, "category": category,
        "method": result.method, "rerank_status": result.rerank_status, "threshold": result.threshold,
        "candidates": candidates, "accepted": len(result.documents), "seconds": round(seconds, 3),
        "notes": result.notes,
        "documents": [{"id": d.get("id"), "service_name": d.get("service_name"),
                       "score": d.get("rerank_score"), "source": (d.get("metadata") or {}).get("source")}
                      for d in result.documents],
    }
    path = Path(RETRIEVAL_LOG_PATH)
    outputs = ((path, json.dumps(record, ensure_ascii=False) + "\n"),
               (readable_log_path(path), format_retrieval_record(record)))
    with _log_lock:
        for destination, text in outputs:
            try:
                destination.parent.mkdir(parents=True, exist_ok=True)
                with destination.open("a", encoding="utf-8") as f:
                    f.write(text)
            except OSError as exc:  # either log may fail without breaking retrieval or the other log
                logger.warning("Retrieval log not written (%s): %s", destination, exc)


def retrieve_documents(query: str, *, category: str | None = None,
                       exclude: list[str] | None = None,
                       hybrid: bool | None = None, top_k: int = TOP_K,
                       min_score: float = RERANK_MIN_SCORE) -> RetrievalResult:
    """The shared production/evaluation path: scoped candidates -> RRF -> rerank."""
    started, question = time.perf_counter(), query
    notes = []
    vector_error: Exception | None = None
    query = expand_aliases(query)  # "KMS" -> "KMS (Key Management Service)" for every stage
    try:
        vector = _vector_search(query, category=category, exclude=exclude)
        if getattr(vector, "legacy", False):
            notes.append("Legacy vector search in use; migration 003 is needed for the current retrieval backend.")
    except Exception as exc:  # noqa: BLE001 - lexical retrieval may still find evidence
        logger.warning("Vector retrieval unavailable: %s", exc)
        vector, vector_error = [], exc
        notes.append("Semantic retrieval unavailable; coverage may be incomplete.")
    hyde: list[dict] = []
    if vector_error is None and _flag("HYDE_ENABLED"):
        passage = _hyde_passage(query)
        try:
            hyde = _vector_search(passage, category=category, exclude=exclude) if passage else []
        except Exception as exc:  # noqa: BLE001 - the plain vector channel already answered
            logger.warning("HyDE vector search failed: %s", exc)
        if not passage:
            notes.append("Hypothetical-answer search unavailable; using the question only.")
    keyword = []
    method = "vector"
    enabled = hybrid if hybrid is not None else _flag("HYBRID_SEARCH_ENABLED", "true")
    terms = lexical_query(query)
    if enabled and terms:
        try:
            # AND first (all identifiers present — precise), then OR if nothing matches:
            # without IDF, a common term otherwise drowns a rare price or product code.
            for text in dict.fromkeys((lexical_query(query, mode="and"), terms)):
                keyword = supabase.rpc("search_cloud_documents_lexical", {
                    "query_text": text, "match_count": CANDIDATES, "filter_category": category,
                    "exclude_categories": exclude,
                }).execute().data or []
                if keyword:
                    break
            method = "hybrid"
        except Exception as exc:  # noqa: BLE001 - migration 004 is optional during rollout
            logger.warning("Keyword retrieval unavailable: %s", exc)
            notes.append("Keyword retrieval unavailable; using semantic candidates only.")
    if vector_error is not None and method != "hybrid":
        # No channel answered: the store is down. An empty result would read as "we have no
        # documents on this", so fail loudly; the tool loop reports it to the agent as an error.
        raise RuntimeError(f"Document store unreachable: {vector_error}") from vector_error
    vector = eligible_documents(vector, category=category, exclude=exclude)
    keyword = eligible_documents(keyword, category=category, exclude=exclude)
    hyde = eligible_documents(hyde, category=category, exclude=exclude)
    if hyde:
        method += "+hyde"
    candidates = reciprocal_rank_fusion(vector, hyde, keyword, limit=CANDIDATES * 2)
    ranked = rank_documents(query, candidates, top_k, min_score)
    if ranked.status == "scored" and _flag("CONTEXT_COMPRESSION_ENABLED"):
        ranked.documents = compress_documents(query, ranked.documents)
    if ranked.status == "disabled":
        notes.append("Relevance checking is disabled. These are unverified candidates, not confirmed answers.")
    elif ranked.status == "unavailable":
        notes.append("Relevance checking unavailable. No passages are accepted for factual claims.")
    result = RetrievalResult(ranked.documents, method, ranked.status, ranked.threshold, notes)
    _log_retrieval(question, query, category, len(candidates), result, time.perf_counter() - started)
    return result


def _format(result: RetrievalResult, title: str) -> str:
    lines = [f"### {title}:",
             f"Retrieval: {result.method}; relevance check: {result.rerank_status}.",
             "Relevance scores are not probabilities of factual correctness.",
             "Answer only the parts supported by cited passages; explicitly identify missing information."]
    if result.rerank_status == "scored":
        lines.append(f"Relevance cutoff: {result.threshold:g} (requires calibration on reviewed queries).")
    lines.extend(f"Coverage note: {note}" for note in result.notes)
    for idx, doc in enumerate(result.documents, 1):
        meta = doc.get("metadata") or {}
        source = meta.get("source") or "?"
        fetched = f" | fetched {meta['fetched_at'][:10]}" if meta.get("fetched_at") else ""
        score = f"{doc['rerank_score']:.2f}" if "rerank_score" in doc else "unscored"
        section = f" | Section: {meta['section_path']}" if meta.get("section_path") else ""
        excerpt = " | Excerpt (relevant sentences only)" if doc.get("compressed") else ""
        lines.append(
            f"\n[{idx}] Service: {doc.get('service_name')} | Category: {doc.get('category')} | "
            f"Source: {source}{section}{fetched} | Relevance: {score}{excerpt}\n{doc.get('content')}"
        )
    return "\n".join(lines)


def _empty_result(result: RetrievalResult, message: str) -> str:
    notes = " ".join(result.notes)
    return f"{message} {notes} State what information is missing; do not guess.".strip()


def document_scope(category: str | None = None) -> dict:
    """
    Scope of search_cloud_documents, shared with the retrieval evals: our own documents only.
    Partner case studies only when asked for by category.
    """
    if category == CASE_STUDY_CATEGORY:
        return {"category": category, "exclude": None}
    return {"category": category, "exclude": [CASE_STUDY_CATEGORY]}


@tool
def search_cloud_documents(query: str, category: str | None = None) -> str:
    """
    Searches OUR OWN (CMC Cloud) technical, SLA, security, compliance, product and feature documentation.

    Args:
        query: The question or topic to search for (rephrase it as a full question).
        category: Optional filter: 'SLA', 'Security', 'Compliance', 'Feature' (CMC Cloud docs and product pages), or
            'CaseStudy' = Microsoft/Azure customer stories (partner references, NOT CMC Cloud's
            own customers or facts): use it only when the user asks for customer stories or
            references; they are excluded otherwise. Leave empty to search our own documents
            (recommended unless the user names a category).

    Returns:
        The most relevant passages with service name, category and source, or a message
        that no relevant document exists.
    """
    result = retrieve_documents(query, **document_scope(category))
    if not result.documents and category and result.rerank_status != "unavailable":
        # The LLM's category guess may not exist in the corpus (e.g. no "SLA" documents yet):
        # search our own documents rather than wrongly concluding there is no information.
        result = retrieve_documents(query, **document_scope())
        result.notes.append(f"No accepted evidence in category {category!r}; broader passages may answer only part of the question.")
    if not result.documents:
        return _empty_result(result, "No relevant documents found in the database for this question.")
    return _format(result, "DOCUMENT SEARCH RESULTS")
