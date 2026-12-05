"""Human-readable retrieval logs, independent of models and database clients."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from textwrap import fill

_DISPLAY_TZ = timezone(timedelta(hours=7))
_WIDTH = 96
_METHODS = {
    "vector": "Ngữ nghĩa (vector)",
    "hybrid": "Ngữ nghĩa + từ khóa (hybrid)",
    "vector+hyde": "Ngữ nghĩa + truy vấn giả định (vector+hyde)",
    "hybrid+hyde": "Ngữ nghĩa + từ khóa + truy vấn giả định (hybrid+hyde)",
}
_RERANK_STATUSES = {
    "scored": "Đã chấm điểm (scored)",
    "disabled": "Đã tắt; các đoạn chưa được kiểm tra độ liên quan (disabled)",
    "unavailable": "Không thể chấm điểm (unavailable)",
}


def readable_log_path(path: Path) -> Path:
    """Use a sibling .log file without ever overwriting the JSONL input."""
    return path.with_suffix(".readable.log" if path.suffix == ".log" else ".log")


def _text(value: object, default: str = "—") -> str:
    # Keep user input within its field, including questions containing newlines.
    return " ".join(str(value).split()) if value is not None and value != "" else default


def _timestamp(value: str) -> str:
    try:
        stamp = datetime.fromisoformat(value)
    except ValueError:
        return _text(value)
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=UTC)
    return stamp.astimezone(_DISPLAY_TZ).strftime("%d/%m/%Y %H:%M:%S (UTC+07:00)")


def _bar(score: float, width: int = 20) -> str:
    filled = round(min(max(score, 0.0), 1.0) * width)
    return "█" * filled + "░" * (width - filled)


def _empty_reason(record: dict) -> str:
    """Why nothing was selected: the first question when an answer says "no data"."""
    status, candidates = record.get("rerank_status"), record.get("candidates", 0)
    if status == "unavailable":
        return "Lý do: không chấm được độ liên quan (reranker lỗi), nên không đoạn nào được chấp nhận."
    if not candidates:
        return "Lý do: kho tài liệu không trả về ứng viên nào cho truy vấn này."
    return f"Lý do: cả {candidates} ứng viên đều có điểm dưới ngưỡng {record.get('threshold', 0):.4f}."


def format_retrieval_record(record: dict) -> str:
    """Render one JSONL record as a distinct Vietnamese text block."""
    def field(label: str, value: object) -> str:
        return fill(_text(value), width=_WIDTH, initial_indent=f"{label:<17}: ",
                    subsequent_indent=" " * 19, break_long_words=False, break_on_hyphens=False)

    documents = record.get("documents") or []
    status = record.get("rerank_status", "")
    method = record.get("method", "")
    lines = [
        "=" * _WIDTH,
        f"TRUY XUẤT TÀI LIỆU | {_timestamp(record.get('ts', ''))}",
        "-" * _WIDTH,
        field("Câu hỏi", record.get("question")),
    ]
    if record.get("expanded_query"):
        lines.append(field("Truy vấn mở rộng", record["expanded_query"]))
    lines.extend([
        field("Mã yêu cầu", record.get("request_id")),
        field("Danh mục lọc", record.get("category") or "Không chỉ định"),
        field("Phương thức", _METHODS.get(method, method)),
        field("Xếp hạng lại", _RERANK_STATUSES.get(status, status)),
        field("Ngưỡng điểm", f"{record['threshold']:.4f}"),
        field("Thời gian xử lý", f"{record['seconds']:.3f} giây"),
        field("Kết quả", f"{record['accepted']} / {record['candidates']} đoạn được chọn"),
        "",
        f"TÀI LIỆU ĐƯỢC CHỌN ({len(documents)})",
    ])
    for index, doc in enumerate(documents, 1):
        score = doc.get("score")
        lines.extend([
            f"  [{index}] {_text(doc.get('service_name'), 'Chưa có tên dịch vụ')}",
            f"      Điểm  : {score:.6f}  {_bar(score)}" if score is not None else "      Điểm  : Chưa chấm điểm",
            f"      Nguồn : {_text(doc.get('source'))}",
            f"      ID    : {_text(doc.get('id'))}",
        ])
    if not documents:
        lines.extend(["  Không có đoạn tài liệu nào được chọn.", f"  {_empty_reason(record)}"])
    if record.get("notes"):
        lines.extend(["", "GHI CHÚ"])
        lines.extend(fill(_text(note), width=_WIDTH, initial_indent="  - ",
                          subsequent_indent="    ", break_long_words=False, break_on_hyphens=False)
                     for note in record["notes"])
    lines.extend(["", "Điểm thể hiện độ liên quan, không phải xác suất câu trả lời đúng.", "", ""])
    return "\n".join(lines)
