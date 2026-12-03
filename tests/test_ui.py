"""Streamlit UI: activity-log wording (pure functions) and an AppTest smoke test of the page."""

import json
import sys
import warnings
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

UI_DIR = Path(__file__).resolve().parents[1] / "ui"
sys.path.insert(0, str(UI_DIR))

from activity_log import entries_for_event, format_entry, grading_status, route_badge  # noqa: E402


# --------------------------------------------------------------------------- wording
def _texts(event):
    return [e["text"] for e in entries_for_event(event, 1.23)]


def test_supervisor_step_is_explained_in_plain_words():
    assert _texts({"type": "progress", "node": "supervisor", "detail": {"route": "calculator"}}) == \
        ["Đã hiểu yêu cầu: **Tính toán chi phí / cấu hình**"]
    out = _texts({"type": "progress", "node": "supervisor",
                  "detail": {"route": "document", "used_corrections": True}})
    assert len(out) == 2 and "góp ý" in out[1]


def test_tools_are_named_for_humans_not_by_function_name():
    out = _texts({"type": "progress", "node": "document",
                  "detail": {"tools": ["search_cloud_documents", "size_web_app_vm"], "found_data": False}})
    assert out[0] == "Đã dùng: kho tài liệu sản phẩm, công cụ ước tính cấu hình máy chủ"
    assert "Không tìm thấy" in out[1]
    assert "_" not in " ".join(out)


def test_agent_without_tools_means_it_will_ask_back():
    entry = entries_for_event({"type": "progress", "node": "calculator", "detail": {"tools": []}}, 0)[0]
    assert entry["level"] == "warn" and "hỏi lại" in entry["text"]


@pytest.mark.parametrize("verdict, level", [("pass", "ok"), ("retry", "warn"), ("warn", "warn"),
                                            ("unverified", "warn"), ("skipped", "info")])
def test_grader_verdicts(verdict, level):
    entry = entries_for_event({"type": "progress", "node": "grader", "detail": {"verdict": verdict}}, 0)[0]
    assert entry["level"] == level


def test_quality_score_and_finish_line():
    assert _texts({"type": "ragas", "faithfulness": 0.9, "answer_relevancy": 0.756}) == \
        ["Chấm điểm chất lượng: bám sát dữ liệu 90%, đúng trọng tâm 76%"]
    assert _texts({"type": "ragas", "faithfulness": None}) == []
    assert _texts({"type": "final", "total": 9.55}) == ["Hoàn tất sau 9,6 giây"]
    assert _texts({"type": "token", "text": "x"}) == []


def test_tool_is_announced_early_and_not_repeated():
    ctx = {}
    early = entries_for_event({"type": "progress", "node": "tool_call",
                               "detail": {"tool": "calculate_backup_and_cost", "agent": "calculator"}}, 1, ctx)
    assert early[0]["text"] == "Đang dùng: máy tính thời gian sao lưu & chi phí lưu trữ"
    again = entries_for_event({"type": "progress", "node": "tool_call",
                               "detail": {"tool": "calculate_backup_and_cost"}}, 2, ctx)
    done = entries_for_event({"type": "progress", "node": "calculator",
                              "detail": {"tools": ["calculate_backup_and_cost"], "found_data": True}}, 3, ctx)
    assert again == [] and done == []


def test_small_talk_gets_no_quality_score():
    ctx = {}
    entries_for_event({"type": "progress", "node": "supervisor", "detail": {"route": "general"}}, 0, ctx)
    assert entries_for_event({"type": "ragas", "answer_relevancy": 0.37}, 1, ctx) == []


def test_format_and_badge():
    line = format_entry({"t": 1.2, "text": "abc", "level": "info"})
    assert "+1,2s" in line and "abc" in line
    assert route_badge("document") == "Tra cứu tài liệu sản phẩm"
    assert route_badge("competitor") == route_badge(None) == "Không xác định"   # route removed


@pytest.mark.parametrize("verdicts, label", [
    (["pass"], "Verified"), (["retry", "pass"], "Self-Corrected"), (["retry", "warn"], "Warning"),
    (["unverified"], "Warning"), (["skipped"], None), ([], None), (None, None),
])
def test_grading_badge(verdicts, label):
    status = grading_status(verdicts)
    assert (status[0] if status else None) == label


def test_no_data_answer_is_not_labelled_verified():
    assert grading_status(["pass"], found_data=False)[0] == "Không có dữ liệu"
    assert grading_status(["pass"], found_data=True)[0] == "Verified"
    assert grading_status(["pass"], found_data=False, tool_failed=True)[0] == "Lỗi hệ thống tra cứu"


def test_unreachable_store_is_logged_as_a_system_error():
    out = entries_for_event({"type": "progress", "node": "document",
                             "detail": {"tools": ["search_cloud_documents"], "found_data": False,
                                        "tool_failed": True}}, 1)
    assert out[-1]["level"] == "error" and "lỗi hệ thống" in out[-1]["text"]
    assert not any("Không tìm thấy" in e["text"] for e in out)


# --------------------------------------------------------------------------- page smoke test
def _sse(*events):
    return [f"data: {json.dumps(e, ensure_ascii=False)}" for e in events]


STREAM = _sse(
    {"type": "progress", "node": "supervisor", "detail": {"route": "calculator", "used_corrections": False}},
    {"type": "progress", "node": "calculator",
     "detail": {"tools": ["calculate_backup_and_cost"], "found_data": True}},
    {"type": "ttft", "seconds": 1.1},
    {"type": "token", "text": "Mất khoảng "},
    {"type": "token", "text": "16,7 phút."},
    {"type": "progress", "node": "grader", "detail": {"verdict": "pass", "attempt": 1}},
    {"type": "ragas", "faithfulness": 1.0, "answer_relevancy": 0.8},
    {"type": "final", "route": "calculator", "response": "Mất khoảng 16,7 phút.", "total": 4.2,
     "ragas": {"faithfulness": 1.0, "answer_relevancy": 0.8}},
)


def _health(database="ok"):
    return MagicMock(ok=True, **{"json.return_value": {"status": "ok" if database == "ok" else "degraded",
                                                       "database": database}})


def _app():
    import streamlit as st
    from streamlit.testing.v1 import AppTest
    st.cache_data.clear()  # /health is cached for 15 s; each test sets its own backend state
    return AppTest.from_file(str(UI_DIR / "streamlit_app.py"), default_timeout=30)


def _conv(at):
    return at.session_state["conversations"][at.session_state["active_conversation_id"]]


def _fake_post(lines):
    resp = MagicMock(ok=True)
    resp.iter_lines.return_value = iter(lines)
    resp.__enter__.return_value = resp
    return MagicMock(return_value=resp)


def test_page_renders_without_backend():
    import requests
    with patch("requests.get", side_effect=requests.exceptions.ConnectionError("offline")), \
         warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        at = _app().run()
    assert not at.exception
    assert any("Không kết nối" in m.value and "status-error" in m.value for m in at.markdown)
    assert any("Nhật ký hệ thống" in m.value for m in at.markdown)


def test_asking_a_question_fills_chat_and_activity_log():
    with patch("requests.get", return_value=_health()), \
         patch("requests.post", _fake_post(STREAM)):
        at = _app().run()
        at.chat_input[0].set_value("Backup 10GB qua 100Mbps?").run()
    assert not at.exception
    assert _conv(at)["messages"][-1]["content"] == "Mất khoảng 16,7 phút."
    log = _conv(at)["activity"][-1]["entries"]
    texts = " | ".join(e["text"] for e in log)
    for expected in ("Đã nhận câu hỏi", "Tính toán chi phí", "máy tính thời gian sao lưu",
                     "Đang soạn câu trả lời", "số liệu khớp", "bám sát dữ liệu 100%", "Hoàn tất sau 4,2 giây"):
        assert expected in texts
    page = " ".join(m.value for m in at.markdown)
    assert "số liệu khớp" in page and "Mất khoảng 16,7 phút." in page
    assert _conv(at)["messages"][-1]["grading"] == ["pass"]
    assert "Verified" in page  # fact-check badge under the answer


def test_backend_error_is_shown_in_plain_words():
    with patch("requests.get", return_value=_health()), \
         patch("requests.post", _fake_post(_sse({"type": "error", "message": "x"}))):
        at = _app().run()
        at.chat_input[0].set_value("hi").run()
    last = _conv(at)["messages"][-1]
    assert last["is_error"] and "chưa trả lời được" in last["content"]
    assert _conv(at)["activity"][-1]["entries"][-1]["level"] == "error"


def test_answer_table_line_breaks_render_and_original_answer_is_retained():
    answer = "| Dịch vụ | Mô tả |\n| --- | --- |\n| RDS | **Nhanh**<br />• Sao lưu |"
    events = _sse({"type": "token", "text": answer},
                  {"type": "final", "route": "document", "response": answer, "total": 1.0})
    with patch("requests.get", return_value=_health()), \
         patch("requests.post", _fake_post(events)):
        at = _app().run()
        at.chat_input[0].set_value("Giải thích <br> và mô tả RDS").run()
        assert not at.exception
        # Re-render history as well as the just-completed response.
        at.run()
    assert not at.exception
    assert _conv(at)["messages"][-1]["content"] == answer
    rendered = [m for m in at.markdown if "| RDS |" in m.value]
    assert rendered and all(m.proto.allow_html for m in rendered)
    assert all("**Nhanh**<br>• Sao lưu" in m.value for m in rendered)
    question = next(m for m in at.markdown if m.value == "Giải thích <br> và mô tả RDS")
    assert question.proto.allow_html is False


def test_database_outage_is_shown_and_no_preset_questions_are_offered():
    with patch("requests.get", return_value=_health("unreachable")):
        at = _app().run()
    assert not at.exception
    assert any("Kho dữ liệu (Supabase) không truy cập được" in m.value and "status-warn" in m.value
               for m in at.markdown)
    assert not any("Hệ thống sẵn sàng" in m.value for m in at.markdown)  # one status, not two
    assert not any(b.key and b.key.startswith("example_") for b in at.button)
    assert not at.expander  # the "how to read the log" help is gone


def _ask(at, question):
    at.chat_input[0].set_value(question).run()
    assert not at.exception


def _click(at, key):
    at.button(key=key).click().run()
    assert not at.exception


def test_conversations_are_kept_separately_and_named_by_their_first_question():
    long_q = "Backup 10GB qua 100Mbps mất bao lâu và chi phí lưu trữ hàng tháng là bao nhiêu?"
    with patch("requests.get", return_value=_health()), patch("requests.post", _fake_post(STREAM)) as post:
        at = _app().run()
        first = at.session_state["active_conversation_id"]
        _click(at, "new_conv")  # still empty: reused, no blank duplicate
        assert len(at.session_state["conversations"]) == 1
        _ask(at, long_q)
        post.return_value.iter_lines.return_value = iter(STREAM)
        _ask(at, "Câu thứ hai")
        assert _conv(at)["title"] == long_q          # not renamed by later questions
        assert at.button(key=f"conv_{first}").proto.help == long_q

        _click(at, "new_conv")
        second = at.session_state["active_conversation_id"]
        assert second != first and _conv(at)["messages"] == [] and _conv(at)["title"] == "Cuộc trò chuyện mới"
        assert at.query_params["sid"] in (second, [second])
        post.return_value.iter_lines.return_value = iter(STREAM)
        _ask(at, "Hỏi trong cuộc mới")
        # the backend memory is per conversation
        assert post.call_args.kwargs["json"]["session_id"] == second

        _click(at, f"conv_{first}")
        assert at.session_state["active_conversation_id"] == first
        assert [m["content"] for m in _conv(at)["messages"] if m["role"] == "user"] == [long_q, "Câu thứ hai"]
        assert len(_conv(at)["activity"]) == 2
        at.run()  # plain rerun: nothing duplicated
        assert len(at.session_state["conversations"]) == 2 and len(_conv(at)["messages"]) == 4


def test_rename_keeps_messages_and_wins_over_auto_title():
    with patch("requests.get", return_value=_health()), patch("requests.post", _fake_post(STREAM)):
        at = _app().run()
        cid = at.session_state["active_conversation_id"]
        _click(at, f"rename_{cid}")
        at.text_input[0].input("   ")
        at.button[[b.label for b in at.button].index("Lưu")].click().run()   # blank name: ignored
        assert _conv(at)["title"] == "Cuộc trò chuyện mới" and at.session_state["renaming_id"] is None

        _click(at, f"rename_{cid}")
        at.text_input[0].input("Khách hàng ABC")
        at.button[[b.label for b in at.button].index("Hủy")].click().run()
        assert _conv(at)["title"] == "Cuộc trò chuyện mới"

        _click(at, f"rename_{cid}")
        at.text_input[0].input("Khách hàng ABC")
        at.button[[b.label for b in at.button].index("Lưu")].click().run()
        _ask(at, "Backup 10GB?")
    assert _conv(at)["title"] == "Khách hàng ABC" and _conv(at)["manually_renamed"]
    assert [m["role"] for m in _conv(at)["messages"]] == ["user", "assistant"]


def test_history_list_collapses_without_losing_conversations():
    with patch("requests.get", return_value=_health()):
        at = _app().run()
        cid = at.session_state["active_conversation_id"]
        _click(at, "toggle_history")
        assert not at.session_state["history_expanded"]
        assert not [b for b in at.button if b.key == f"conv_{cid}"]
        assert at.button(key="new_conv")  # "+" stays visible
        _click(at, "toggle_history")
        assert at.button(key=f"conv_{cid}") and len(at.session_state["conversations"]) == 1


def test_interrupted_answer_stays_in_its_own_conversation():
    import streamlit as st
    from streamlit.runtime.scriptrunner_utils.exceptions import RerunException

    def stream_then_interrupt():
        yield STREAM[0]
        raise RerunException(None)  # what Streamlit raises when the user clicks elsewhere mid-run

    resp = MagicMock(ok=True)
    resp.iter_lines.side_effect = lambda **_: stream_then_interrupt()
    resp.__enter__.return_value = resp
    with patch("requests.get", return_value=_health()), patch("requests.post", MagicMock(return_value=resp)):
        at = _app().run()
        _ask(at, "Câu bị ngắt")
    last = _conv(at)["messages"][-1]
    assert last["role"] == "assistant" and last["interrupted"] and last["query"] == "Câu bị ngắt"
    assert len(_conv(at)["activity"]) == 1
