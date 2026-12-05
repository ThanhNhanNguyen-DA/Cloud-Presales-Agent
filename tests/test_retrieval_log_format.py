"""Readable retrieval records and offline conversion of existing JSONL logs."""

import json

import pytest

from app.retrieval.log_format import format_retrieval_record
from scripts.format_retrieval_logs import render_log


@pytest.fixture
def record():
    return {
        "ts": "2026-12-05T08:08:40+00:00", "request_id": "req-123",
        "question": "Còn về ELB thì sao?\nCó hỗ trợ không?",
        "expanded_query": "ELB (Elastic Load Balancer)", "category": None,
        "method": "hybrid", "rerank_status": "scored", "threshold": 0.1,
        "candidates": 20, "accepted": 1, "seconds": 19.756, "notes": [],
        "documents": [{"id": "doc-1", "service_name": "CMC Cloud ELB", "score": 0.999915838,
                       "source": "https://cmccloud.vn/dich-vu/elastic-load-balancer"}],
    }


def test_readable_record_keeps_vietnamese_time_query_and_sources(record):
    text = format_retrieval_record(record)
    assert "05/12/2026 15:08:40 (UTC+07:00)" in text
    assert "Còn về ELB thì sao? Có hỗ trợ không?" in text
    assert "ELB (Elastic Load Balancer)" in text and "req-123" in text
    assert "Không chỉ định" in text
    assert "19.756 giây" in text and "1 / 20 đoạn được chọn" in text
    assert "[1] CMC Cloud ELB" in text and "0.999916" in text and "doc-1" in text
    assert record["documents"][0]["source"] in text
    assert "không phải xác suất câu trả lời đúng" in text


@pytest.mark.parametrize("status", ["scored", "unavailable", "disabled"])
def test_empty_records_show_status_and_coverage_notes(record, status):
    record.update(documents=[], accepted=0, expanded_query=None, rerank_status=status,
                  notes=["Keyword retrieval unavailable; using semantic candidates only."])
    text = format_retrieval_record(record)
    assert "Không có đoạn tài liệu nào được chọn." in text
    assert "0 / 20 đoạn được chọn" in text and status in text
    assert record["notes"][0] in text and "GHI CHÚ" in text
    assert "Truy vấn mở rộng" not in text


def test_disabled_reranker_does_not_display_unscored_as_zero(record):
    record["rerank_status"] = "disabled"
    record["documents"][0]["score"] = None
    text = format_retrieval_record(record)
    assert "chưa được kiểm tra độ liên quan" in text
    assert "Chưa chấm điểm" in text and "0.000000" not in text


def test_rebuild_preserves_source_and_does_not_duplicate_records(tmp_path, record):
    source = tmp_path / "retrieval.jsonl"
    data = json.dumps(record, ensure_ascii=False) + "\n\n" + json.dumps(record) + "\n"
    source.write_text(data, encoding="utf-8")
    destination = tmp_path / "readable" / "retrieval.log"
    for _ in range(2):
        assert render_log(source, destination) == 2
        text = destination.read_text(encoding="utf-8")
        assert text.count("TRUY XUẤT TÀI LIỆU |") == 2
        assert "CMC Cloud ELB" in text
    assert source.read_text(encoding="utf-8") == data


def test_invalid_jsonl_keeps_existing_output_intact(tmp_path, record):
    source = tmp_path / "retrieval.jsonl"
    source.write_text(json.dumps(record) + "\n{incomplete", encoding="utf-8")
    destination = tmp_path / "retrieval.log"
    destination.write_text("Previous readable log", encoding="utf-8")
    with pytest.raises(ValueError, match="dòng 2"):
        render_log(source, destination)
    assert destination.read_text(encoding="utf-8") == "Previous readable log"
    assert {path.name for path in tmp_path.iterdir()} == {source.name, destination.name}


def test_cannot_overwrite_jsonl_source(tmp_path, record):
    source = tmp_path / "retrieval.jsonl"
    data = json.dumps(record)
    source.write_text(data, encoding="utf-8")
    with pytest.raises(ValueError, match="phải khác"):
        render_log(source, source)
    assert source.read_text(encoding="utf-8") == data


def test_scores_get_a_bar_and_empty_results_say_why(record):
    assert "0.999916  " + "█" * 20 in format_retrieval_record(record)
    record.update(documents=[], accepted=0)
    assert "cả 20 ứng viên đều có điểm dưới ngưỡng 0.1000" in format_retrieval_record(record)
    record.update(rerank_status="unavailable")
    assert "reranker lỗi" in format_retrieval_record(record)
    record.update(rerank_status="scored", candidates=0)
    assert "không trả về ứng viên nào" in format_retrieval_record(record)
