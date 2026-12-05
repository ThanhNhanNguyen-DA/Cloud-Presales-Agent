"""RAG pipeline tests: query embedding, candidate search, reranking, scope separation."""

from unittest.mock import MagicMock, patch

import pytest

from app.tools import rag_tools, reranker


def _doc(i, score=0.8, category="Feature", content=None):
    return {"id": str(i), "service_name": f"svc{i}", "category": category, "similarity": score,
            "content": content or f"content {i}", "metadata": {"source": f"doc{i}.docx"}}


@pytest.fixture
def rpc(monkeypatch):
    monkeypatch.setenv("HYBRID_SEARCH_ENABLED", "false")
    with patch.object(rag_tools, "embed_query", return_value=[0.0] * 512), \
         patch.object(rag_tools, "supabase") as sb:
        yield sb


def test_document_search_excludes_partner_case_studies(rpc):
    case_study = {**_doc(2), "category": "CaseStudy", "content": "Saxo Bank uses Azure OpenAI"}
    rpc.rpc.return_value.execute.return_value = MagicMock(data=[_doc(1), case_study])
    with patch.object(reranker, "rerank_enabled", return_value=False):
        out = rag_tools.search_cloud_documents.invoke({"query": "SLA?"})
    params = rpc.rpc.call_args.args[1]
    assert params["exclude_categories"] == ["CaseStudy"] and params["match_count"] == 15
    assert "svc1" in out and "Source: doc1.docx" in out
    assert "Saxo Bank" not in out          # even if an old RPC ignores the filter


def test_case_studies_only_on_explicit_request(rpc):
    case_study = {**_doc(2), "category": "CaseStudy", "content": "Saxo Bank uses Azure OpenAI"}
    rpc.rpc.return_value.execute.return_value = MagicMock(data=[case_study])
    with patch.object(reranker, "rerank_enabled", return_value=False):
        out = rag_tools.search_cloud_documents.invoke({"query": "bank customer story", "category": "CaseStudy"})
    params = rpc.rpc.call_args.args[1]
    assert params["filter_category"] == "CaseStudy" and params["exclude_categories"] is None
    assert "Saxo Bank" in out


def test_falls_back_to_old_rpc_signature_and_filters_in_python(rpc):
    old_rows = [_doc(1), _doc(2, category="CaseStudy"), _doc(3)]
    rpc.rpc.return_value.execute.side_effect = [RuntimeError("function does not exist"),
                                                MagicMock(data=old_rows)]
    with patch.object(reranker, "rerank_enabled", return_value=False):
        out = rag_tools.search_cloud_documents.invoke({"query": "q"})
    assert "exclude_categories" not in rpc.rpc.call_args.args[1]
    assert "svc2" not in out and "svc1" in out and "svc3" in out
    assert "Legacy vector search in use" in out


def test_reranker_reorders_and_drops_irrelevant(rpc):
    rpc.rpc.return_value.execute.return_value = MagicMock(data=[_doc(1), _doc(2), _doc(3)])
    fake = MagicMock()
    fake.predict.return_value = [0.02, 0.95, 0.40]
    with patch.object(reranker, "get_reranker", return_value=fake):
        out = rag_tools.search_cloud_documents.invoke({"query": "q"})
    assert out.index("svc2") < out.index("svc3") and "svc1" not in out
    assert "Relevance: 0.95" in out


def test_nothing_relevant_says_so(rpc):
    rpc.rpc.return_value.execute.return_value = MagicMock(data=[_doc(1)])
    fake = MagicMock()
    fake.predict.return_value = [0.001]
    with patch.object(reranker, "get_reranker", return_value=fake):
        assert "No relevant documents" in rag_tools.search_cloud_documents.invoke({"query": "weather?"})


def test_reranker_failure_does_not_bypass_relevance_check():
    docs = [_doc(1), _doc(2)]
    with patch.object(reranker, "get_reranker", side_effect=RuntimeError("CUDA OOM")):
        result = reranker.rank_documents("q", docs, top_k=1)
        assert result.documents == [] and result.status == "unavailable"


def test_llm_cannot_set_thresholds_any_more():
    from langchain_core.utils.function_calling import convert_to_openai_tool
    props = convert_to_openai_tool(rag_tools.search_cloud_documents)["function"]["parameters"]["properties"]
    assert set(props) == {"query", "category"}


def test_embed_query_uses_the_query_prompt_and_truncates_to_unit_length():
    from app.tools import embedding_tool
    full = [3.0, 4.0] + [0.0] * (embedding_tool.EMBEDDING_DIM - 2) + [9.0] * 512  # 1024-dim, tail dropped
    with patch.object(embedding_tool, "_request_embedding", return_value=full) as api:
        vector = embedding_tool.embed_query("hello")
        assert embedding_tool.embed_text("doc") == vector  # documents: same math, no prompt
    assert api.call_args_list[0].args[0] == embedding_tool.QUERY_PROMPT + "hello"
    assert api.call_args_list[1].args[0] == "doc"
    assert len(vector) == embedding_tool.EMBEDDING_DIM and vector[:2] == [0.6, 0.8]



def test_empty_category_filter_retries_without_it(rpc):
    rpc.rpc.return_value.execute.side_effect = [MagicMock(data=[]), MagicMock(data=[_doc(7)])]
    with patch.object(reranker, "rerank_enabled", return_value=False):
        out = rag_tools.search_cloud_documents.invoke({"query": "SLA?", "category": "SLA"})
    first, second = (c.args[1] for c in rpc.rpc.call_args_list)
    assert first["filter_category"] == "SLA" and second["filter_category"] is None
    assert "svc7" in out




def test_hyde_adds_a_vector_channel_but_reranks_with_the_original_question(rpc, monkeypatch):
    monkeypatch.setenv("HYDE_ENABLED", "true")
    rpc.rpc.return_value.execute.side_effect = [MagicMock(data=[_doc(1)]), MagicMock(data=[_doc(2)])]
    fake = MagicMock()
    fake.predict.return_value = [0.9, 0.8]
    with patch.object(rag_tools, "_hyde_passage", return_value="ELB distributes traffic."), \
         patch.object(reranker, "get_reranker", return_value=fake):
        result = rag_tools.retrieve_documents("ELB là gì?")
    assert result.method == "vector+hyde"
    assert {d["id"] for d in result.documents} == {"1", "2"}
    assert all(q.startswith("ELB (Elastic Load Balancer) là gì") for q, _ in fake.predict.call_args.args[0])


def test_hyde_failure_falls_back_to_the_question(rpc, monkeypatch):
    monkeypatch.setenv("HYDE_ENABLED", "true")
    rpc.rpc.return_value.execute.return_value = MagicMock(data=[_doc(1)])
    with patch.object(rag_tools, "_hyde_passage", return_value=None), \
         patch.object(reranker, "rerank_enabled", return_value=False):
        result = rag_tools.retrieve_documents("q")
    assert result.method == "vector" and [d["id"] for d in result.documents] == ["1"]
    assert any("Hypothetical-answer" in n for n in result.notes)


LONG = ("Cloud Server supports snapshots. " * 6 + "The SLA for Cloud Server is 99.95% monthly uptime. "
        + "Billing is per hour. " * 3 + "Support is available by ticket. " * 6)


def test_compression_keeps_relevant_sentences_and_neighbours():
    sentences = [s for s in LONG.split(". ") if s]
    fake = MagicMock()
    fake.predict.side_effect = lambda pairs, **_: [0.9 if "SLA" in s else 0.0 for _, s in pairs]
    with patch.object(reranker, "get_reranker", return_value=fake):
        [doc] = reranker.compress_documents("SLA?", [_doc(1, content=LONG)])
    assert doc["compressed"] and "99.95%" in doc["content"]
    assert "snapshots" in doc["content"] and "Billing" in doc["content"]   # neighbours kept
    assert "Support" not in doc["content"] and len(doc["content"]) < len(LONG) and len(sentences) > 3


def test_compression_keeps_short_tables_and_errors_whole():
    table = "| Plan | Price |\n" + "| A | 100 |\n" * 40
    fake = MagicMock()
    fake.predict.return_value = []
    with patch.object(reranker, "get_reranker", return_value=fake):
        docs = [_doc(1, content="short"), _doc(2, content=table)]
        assert reranker.compress_documents("q", docs) == docs
    with patch.object(reranker, "get_reranker", side_effect=RuntimeError("OOM")):
        docs = [_doc(1, content=LONG)]
        assert reranker.compress_documents("q", docs) == docs


@pytest.mark.parametrize("filename", ["retrieval.jsonl", "custom.log"])
def test_each_retrieval_appends_json_and_readable_logs(rpc, tmp_path, filename):
    import json
    from app.retrieval.log_format import readable_log_path

    log = tmp_path / "logs" / filename
    rpc.rpc.return_value.execute.return_value = MagicMock(data=[_doc(1), _doc(2)])
    fake = MagicMock()
    fake.predict.return_value = [0.9, 0.01]
    with patch.object(rag_tools, "RETRIEVAL_LOG_PATH", str(log)), patch.object(reranker, "get_reranker", return_value=fake):
        rag_tools.search_cloud_documents.invoke({"query": "q1"})
        rag_tools.search_cloud_documents.invoke({"query": "q2"})
    lines = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    assert [r["question"] for r in lines] == ["q1", "q2"]
    assert lines[0]["rerank_status"] == "scored" and lines[0]["accepted"] == 1
    assert lines[0]["documents"][0]["score"] == 0.9 and "content" not in lines[0]["documents"][0]
    readable = readable_log_path(log).read_text(encoding="utf-8")
    assert readable.count("TRUY XUẤT TÀI LIỆU |") == 2
    assert readable.index("q1") < readable.index("q2")
    assert "1 / 2 đoạn được chọn" in readable
    assert "svc1" in readable and "doc1.docx" in readable and "0.900000" in readable
    assert "content 1" not in readable and "svc2" not in readable


@pytest.mark.parametrize("broken_format", ["jsonl", "readable"])
def test_log_write_failure_keeps_retrieval_and_other_log_working(tmp_path, monkeypatch, caplog, broken_format):
    from app.retrieval.log_format import readable_log_path

    log = tmp_path / "retrieval.jsonl"
    readable = readable_log_path(log)
    broken = log if broken_format == "jsonl" else readable
    broken.mkdir()  # opening a directory for append fails even when tests run as root
    monkeypatch.setattr(rag_tools, "RETRIEVAL_LOG_PATH", str(log))
    result = rag_tools.RetrievalResult([], "vector", "scored", 0.1)
    rag_tools._log_retrieval("Không có kết quả?", "Không có kết quả?", None, 0, result, 0.125)
    working = readable if broken_format == "jsonl" else log
    assert "Không có kết quả?" in working.read_text(encoding="utf-8")
    assert "Retrieval log not written" in caplog.text


def test_empty_log_path_disables_both_outputs(monkeypatch):
    monkeypatch.setattr(rag_tools, "RETRIEVAL_LOG_PATH", "")
    with patch.object(rag_tools, "Path") as path:
        rag_tools._log_retrieval("q", "q", None, 0,
                                 rag_tools.RetrievalResult([], "vector", "scored", 0.1), 0.1)
    path.assert_not_called()
