"""
Chat page of the Streamlit UI (entry point: ui/streamlit_app.py).

Layout: header (title + live backend status), then a workspace row with the chat panel and
a resizable, collapsible "Nhật ký hệ thống" (system activity log) that explains, in plain
Vietnamese, what the assistant is doing for each question. The sidebar ("Gần đây") holds
several conversations, kept only in st.session_state for this browser session.

Talks to the FastAPI backend (/chat/stream SSE, /feedback, /health, /history). A downvote
opens a correction box; corrections are applied after a reviewer approves them.
"""

import html
import json
import re
import os
import time
import uuid
from datetime import datetime

import requests
import streamlit as st
from dotenv import load_dotenv

from activity_log import entries_for_event, format_entry, grading_status, route_badge
from answer_rendering import format_answer_markdown
from layout_controls import log_close_button, log_open_button
from lead_form import lead_dialog

load_dotenv()

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")
# Key sent as X-API-Key. Defaults to the first key in API_KEYS ("label:key" or bare key).
_first_key = (os.getenv("API_KEYS", "").split(",")[0].strip()).rpartition(":")[2]
API_KEY = os.getenv("PRESALES_API_KEY") or _first_key
HEADERS = {"X-API-Key": API_KEY} if API_KEY else {}

SCORECARD = [
    ("faithfulness", "Bám sát dữ liệu", "Câu trả lời dựa đúng vào dữ liệu tra cứu được (không bịa)."),
    ("answer_relevancy", "Đúng trọng tâm", "Câu trả lời đi thẳng vào câu hỏi."),
]
DEFAULT_TITLE = "Cuộc trò chuyện mới"

st.markdown(
    """
    <style>
      /* ---- page frame: header + one workspace row that fills the viewport ---- */
      .block-container { padding: 3.25rem 1.5rem 0.75rem; max-width: none; }
      .app-header { display: flex; align-items: center; justify-content: space-between; gap: .5rem 1rem;
                    flex-wrap: wrap; padding-bottom: .6rem; border-bottom: 1px solid rgba(128,128,128,.22); }
      .app-header h1 { font-size: clamp(1.35rem, 2.4vw, 1.9rem); margin: 0; padding: 0; line-height: 1.2; }
      .app-header p { margin: .15rem 0 0; opacity: .65; font-size: .9rem; }
      .status-pill { display: inline-flex; align-items: center; gap: .45rem; padding: .3rem .8rem;
                     border-radius: 999px; font-size: .85rem; font-weight: 600; white-space: nowrap;
                     border: 1px solid currentColor; }
      .status-box { display: flex; flex-direction: column; align-items: flex-end; gap: .15rem; max-width: 26rem; }
      .status-box small { font-size: .75rem; opacity: .7; text-align: right; line-height: 1.25; }
      .status-pill::before { content: ""; width: .55rem; height: .55rem; border-radius: 50%; background: currentColor; }
      .status-ok    { color: #3ccf7a; background: rgba(60,207,122,.1); }
      .status-warn  { color: #e6a700; background: rgba(230,167,0,.1); }
      .status-error { color: #ef5b5b; background: rgba(239,91,91,.1); }

      /* Streamlit wraps each keyed block in a stLayoutWrapper: that wrapper is the flex item */
      .st-key-workspace, [data-testid="stLayoutWrapper"]:has(> .st-key-workspace) { height: calc(100dvh - 11rem) !important; min-height: 420px; flex-wrap: nowrap;
                          align-items: stretch !important; overflow: hidden; }
      [data-testid="stLayoutWrapper"]:has(> .st-key-chat_panel) { flex: 1 1 0; min-width: 0; align-self: stretch; }
      [data-testid="stLayoutWrapper"]:has(> .st-key-log_panel) { flex: 0 0 var(--log-w, 34%); min-width: 260px;
                          max-width: calc(100% - 360px); align-self: stretch; }
      [data-testid="stLayoutWrapper"]:has(> .st-key-chat_messages),
      [data-testid="stLayoutWrapper"]:has(> .st-key-log_body) { flex: 1 1 0; min-height: 0; }
      .st-key-chat_messages, .st-key-log_body { height: 100% !important; }
      .st-key-chat_panel { padding-right: .75rem; }
      .st-key-chat_messages { overflow-x: hidden; }
      .st-key-chat_messages [data-testid="stChatMessageContent"] { min-width: 0; overflow-x: auto; }
      .st-key-log_panel { position: relative; padding: .5rem .25rem .5rem .75rem;
                          border-left: 1px solid rgba(128,128,128,.25); }
      /* the panel's left edge is the resize handle (drag logic: ui/layout_controls.py) */
      .st-key-log_panel::before { content: ""; position: absolute; top: 0; bottom: 0; left: -5px; width: 10px;
                                  cursor: col-resize; z-index: 5; }
      .st-key-log_panel:hover::before, html[data-log-resizing] .st-key-log_panel::before {
                                  background: linear-gradient(90deg, transparent 4px, #5b6cff 4px, #5b6cff 6px, transparent 6px); }
      html[data-log-resizing] { cursor: col-resize; user-select: none; }
      html[data-log-hidden] [data-testid="stLayoutWrapper"]:has(> .st-key-log_panel) { display: none; }
      .st-key-log_close { flex: 0 0 auto !important; width: auto !important; }
      html:not([data-log-hidden]) [data-log-action="open"] { display: none !important; }
      html[data-log-hidden] .st-key-chat_panel { padding-right: 3rem; }  /* gutter for the reopen button */
      .st-key-log_header { flex-wrap: nowrap; padding-bottom: .35rem; border-bottom: 1px solid rgba(128,128,128,.22); }
      .st-key-log_header h4 { padding: 0; margin: 0; font-size: 1.05rem; }

      .log-line { padding: 4px 8px; margin: 2px 0; border-left: 3px solid rgba(128,128,128,.35);
                  border-radius: 4px; font-size: 0.9rem; line-height: 1.35; }
      .log-ok    { border-left-color: #2e9e5b; }
      .log-warn  { border-left-color: #d99a00; }
      .log-error { border-left-color: #d64545; }
      .log-time  { font-family: ui-monospace, monospace; font-size: 0.75rem; opacity: .6; }
      .log-q     { font-weight: 600; margin: 4px 0 6px; }

      /* ---- sidebar: "Gần đây" conversation list ---- */
      .st-key-recent_header { flex-wrap: nowrap; }
      .st-key-recent_header p { font-weight: 700; font-size: 1.05rem; margin: 0; }
      .st-key-conv_list [data-testid="stHorizontalBlock"], .st-key-conv_list .stHorizontalBlock { flex-wrap: nowrap; }
      .st-key-conv_list button[kind] { justify-content: flex-start; }
      .st-key-conv_list button p { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; text-align: left; }
      [data-testid="stSidebar"] button[kind="primary"] { background: #5b6cff; border-color: #5b6cff; color: #fff; }
      [data-testid="stSidebar"] button[kind="primary"]:hover { background: #4a5af0; border-color: #4a5af0; }
      .st-key-conv_list button[kind="secondary"] { border-color: transparent; }
      .st-key-conv_list button[kind="secondary"]:hover { border-color: rgba(128,128,128,.4); }

      /* small screens: the log becomes an overlay drawer, no drag-resize */
      @media (max-width: 900px) {
        .st-key-workspace, [data-testid="stLayoutWrapper"]:has(> .st-key-workspace) { height: calc(100dvh - 11rem) !important; }
        .st-key-chat_panel { padding-right: 0; }
        [data-testid="stLayoutWrapper"]:has(> .st-key-log_panel) { position: fixed; top: 3.75rem; right: 0; bottom: 0;
                            z-index: 999990; width: min(92vw, 380px); min-width: 0; max-width: none; height: auto; }
        .st-key-log_panel { background: var(--app-bg); box-shadow: -8px 0 24px rgba(0,0,0,.35); }
        .st-key-log_panel::before { display: none; }
      }
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------------------------------- backend helpers
def _error_text(resp: requests.Response) -> str:
    """Plain-language message for a failed API call."""
    if resp.status_code == 401:
        return "Hệ thống từ chối khóa truy cập (kiểm tra PRESALES_API_KEY hoặc API_KEYS trong .env)."
    if resp.status_code == 429:
        return f"Bạn gửi hơi nhanh — vui lòng đợi {resp.headers.get('Retry-After', 'vài')} giây rồi thử lại."
    if resp.status_code == 422:
        return "Câu hỏi không hợp lệ (có thể đang trống hoặc dài quá 2000 ký tự)."
    return f"Hệ thống đang gặp lỗi (mã {resp.status_code}). Vui lòng thử lại sau."


@st.cache_data(ttl=15, show_spinner=False)
def backend_health() -> dict | None:
    """The backend's /health body ({"status", "database"}), or None if the API is unreachable."""
    try:
        # Above the backend's own 3 s database-check timeout, so a slow DB is not read as "API down".
        resp = requests.get(f"{API_BASE_URL}/health", timeout=5)
    except requests.exceptions.RequestException:
        return None
    if not resp.ok:
        return None
    try:
        return resp.json()
    except ValueError:
        return {}


def send_feedback(payload: dict) -> tuple[bool, str]:
    """POST /feedback; returns (ok, message to show)."""
    try:
        resp = requests.post(f"{API_BASE_URL}/feedback", json=payload, headers=HEADERS, timeout=30)
    except requests.exceptions.RequestException:
        return False, "Không kết nối được tới hệ thống."
    if not resp.ok:
        return False, _error_text(resp)
    return True, "Đã ghi nhận góp ý. Cảm ơn bạn!" if payload["is_positive"] else (
        "Đã ghi nhận chỉnh sửa — sẽ được áp dụng sau khi người duyệt xác nhận.")


def _restore_history(session_id: str) -> list[dict]:
    """Messages saved by the backend for this conversation (empty if none or unreachable)."""
    try:
        resp = requests.get(f"{API_BASE_URL}/history", params={"session_id": session_id},
                            headers=HEADERS, timeout=10)
        messages = resp.json().get("messages", []) if resp.ok else []
    except (requests.exceptions.RequestException, ValueError):
        return []
    restored, last_question = [], ""
    for m in messages:
        if m["role"] == "user":
            last_question = m["content"]
            restored.append({"role": "user", "content": m["content"]})
        else:  # restored answers: no feedback buttons (their scores/route weren't saved)
            restored.append({"role": "assistant", "content": m["content"], "query": last_question,
                             "restored": True})
    return restored


# --------------------------------------------------------------------------- conversations
# ss.conversations: {id: {title, messages, activity, created_at, updated_at, manually_renamed}}.
# The id is also the backend session_id (its conversation memory) and the URL's ?sid=.
# messages: {role, content, query, route, total, ragas, feedback_given, is_error, interrupted}
# activity: the system-log items of that conversation, {question, time, entries}.
ss = st.session_state
ss.setdefault("conversations", {})
ss.setdefault("history_expanded", True)
ss.setdefault("renaming_id", None)


def _one_line(text: str) -> str:
    return " ".join(text.split())


def _add_conversation(cid: str, messages: list[dict]) -> None:
    first = next((m["content"] for m in messages if m["role"] == "user"), "")
    now = time.time()
    ss.conversations[cid] = {"title": _one_line(first) or DEFAULT_TITLE, "messages": messages,
                             "activity": [], "created_at": now, "updated_at": now,
                             "manually_renamed": False}
    select_conversation(cid)


def select_conversation(cid: str) -> None:
    ss.active_conversation_id, ss.renaming_id = cid, None
    st.query_params["sid"] = cid


def new_conversation() -> None:
    if ss.conversations[ss.active_conversation_id]["messages"]:
        _add_conversation(str(uuid.uuid4()), [])
    else:  # the current one is still empty: reuse it instead of piling up blank conversations
        ss.renaming_id = None


def start_rename(cid: str) -> None:
    ss.renaming_id = cid


def toggle_history() -> None:
    ss.history_expanded = not ss.history_expanded


# Reloading the page keeps the active conversation: its id is in the URL and the backend has it.
if "active_conversation_id" not in ss:
    sid = st.query_params.get("sid", "")
    if re.fullmatch(r"[A-Za-z0-9_.:-]{1,100}", sid):
        _add_conversation(sid, _restore_history(sid))
    else:
        _add_conversation(str(uuid.uuid4()), [])

conv = ss.conversations[ss.active_conversation_id]


def _md_escape(text: str) -> str:
    """Button labels are Markdown: show the user's text literally."""
    return re.sub(r"([\\`*_{}\[\]<>()#+\-.!|$~:])", r"\\\1", text)


# --------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("### :material/cloud: Chat Presales")
    with st.container(horizontal=True, vertical_alignment="center", gap="small", key="recent_header"):
        st.markdown("Gần đây", width="stretch")
        st.button("", icon=":material/add:", key="new_conv", type="primary",
                  help="Cuộc trò chuyện mới", on_click=new_conversation)
        st.button("", key="toggle_history", on_click=toggle_history,
                  icon=":material/chevron_left:" if ss.history_expanded else ":material/expand_more:",
                  help="Thu gọn danh sách" if ss.history_expanded else "Mở danh sách")

    if st.button("Liên hệ / Đặt lịch tư vấn", icon=":material/event:", width="stretch"):
        lead_dialog(API_BASE_URL, HEADERS, session_id=ss.active_conversation_id)

    if ss.history_expanded:
        with st.container(height=420, border=False, key="conv_list"):
            ordered = sorted(ss.conversations.items(), key=lambda kv: kv[1]["updated_at"], reverse=True)
            for cid, item in ordered:
                if ss.renaming_id == cid:
                    with st.form(key=f"rename_form_{cid}", border=False):
                        name = st.text_input("Tên cuộc trò chuyện", value=item["title"], max_chars=80,
                                             label_visibility="collapsed")
                        save_col, cancel_col = st.columns(2)
                        # Enter in the text box submits with the first button (Lưu).
                        saved = save_col.form_submit_button("Lưu", type="primary", width="stretch")
                        cancelled = cancel_col.form_submit_button("Hủy", width="stretch")
                    if saved or cancelled:
                        if saved and _one_line(name):
                            item.update(title=_one_line(name), manually_renamed=True)
                        ss.renaming_id = None
                        st.rerun()
                    continue
                with st.container(horizontal=True, vertical_alignment="center", gap="small"):
                    st.button(_md_escape(item["title"]), key=f"conv_{cid}", help=item["title"],
                              type="primary" if cid == ss.active_conversation_id else "secondary",
                              on_click=select_conversation, args=(cid,), width="stretch")
                    st.button("", icon=":material/edit:", key=f"rename_{cid}", type="tertiary",
                              help="Đổi tên", on_click=start_rename, args=(cid,))


# --------------------------------------------------------------------------- header
health = backend_health()
if health is None:
    status = ("error", "Không kết nối được tới hệ thống", f"Kiểm tra backend tại {API_BASE_URL}")
elif health.get("database") == "unreachable":
    status = ("warn", "Kho dữ liệu (Supabase) không truy cập được",
              "Các câu hỏi cần tra cứu tài liệu sẽ báo lỗi. Tính toán chi phí / cấu hình vẫn dùng được.")
else:
    status = ("ok", "Hệ thống sẵn sàng", "")
level, label, detail = status
st.markdown(
    f"<div class='app-header'><div><h1>Trợ lý Cloud Presales</h1>"
    f"<p>Tính chi phí & cấu hình · Tra cứu tài liệu SLA · Bảo mật · Tính năng dịch vụ</p></div>"
    f"<div class='status-box'><span class='status-pill status-{level}' role='status'>{html.escape(label)}</span>"
    f"{f'<small>{html.escape(detail)}</small>' if detail else ''}</div></div>",
    unsafe_allow_html=True,
)

# --------------------------------------------------------------------------- workspace
with st.container(horizontal=True, gap=None, key="workspace"):
    with st.container(key="chat_panel"):
        chat_col = st.container(height=600, border=False, key="chat_messages")
        question = st.chat_input("Nhập câu hỏi…")
    with st.container(key="log_panel", gap="small"):
        with st.container(horizontal=True, vertical_alignment="center", key="log_header"):
            st.markdown("#### Nhật ký hệ thống", width="stretch")
            log_close_button()
        with st.container(height=600, border=False, key="log_body"):
            log_area = st.empty()
log_open_button()


def render_log() -> None:
    """Draw the active conversation's log: the latest question first, earlier ones folded."""
    items = list(reversed(conv["activity"]))
    with log_area.container():
        if not items:
            st.caption("Nhật ký sẽ hiện ở đây khi bạn đặt câu hỏi: hệ thống hiểu yêu cầu thế nào, "
                       "dùng công cụ gì, kiểm tra số liệu ra sao và mất bao lâu.")
            return
        for i, item in enumerate(items):
            lines = "".join(
                f"<div class='log-line log-{e['level']}'>{format_entry(e)}</div>" for e in item["entries"]
            ) or "<div class='log-line'> Đang xử lý…</div>"
            header = f"{item['time']} — {item['question'][:60]}{'…' if len(item['question']) > 60 else ''}"
            if i == 0:
                st.markdown(f"<div class='log-q'>{html.escape(header)}</div>{lines}", unsafe_allow_html=True)
            else:
                with st.expander(header):
                    st.markdown(lines, unsafe_allow_html=True)


def render_scorecard(ragas: dict | None, route: str | None = None) -> None:
    if not ragas or route in ("general", "lead"):  # no tool data to score against
        return
    parts = [f"{label} **{ragas[key]:.0%}**" for key, label, _ in SCORECARD
             if isinstance(ragas.get(key), (int, float))]
    if parts:
        st.caption(" · ".join(parts),
                   help=" ".join(f"{label}: {help_}" for _, label, help_ in SCORECARD))


render_log()

history = conv["messages"]
cid = ss.active_conversation_id  # widget keys per conversation: no state leaks between them
with chat_col:
    if not history:
        st.info("Xin chào! Hãy đặt câu hỏi ở ô bên dưới.")

    for idx, msg in enumerate(history):
        with st.chat_message(msg["role"]):
            if msg["role"] == "assistant":
                st.markdown(format_answer_markdown(msg["content"]), unsafe_allow_html=True)
            else:
                st.markdown(msg["content"])
            if msg["role"] != "assistant":
                continue
            if msg.get("restored"):
                st.caption("Tin nhắn trước đó trong cuộc trò chuyện")
                continue
            if msg.get("interrupted"):
                st.caption("Câu trả lời bị dừng giữa chừng vì bạn đã thao tác khác trong lúc hệ thống "
                           "đang xử lý. Hãy gửi lại câu hỏi nếu cần.")
                continue
            if not msg.get("is_error"):
                meta = [route_badge(msg.get("route"))]
                if isinstance(msg.get("total"), (int, float)):
                    meta.append(f"{msg['total']:.1f} giây".replace(".", ","))
                status = grading_status(msg.get("grading"), msg.get("found_data"), msg.get("tool_failed", False))
                if status:
                    label, color = status
                    st.badge(label, color=color)
                st.caption(" · ".join(meta))
                render_scorecard(msg.get("ragas"), msg.get("route"))
                if msg.get("form") and st.button("Mở form đã điền sẵn", icon=":material/edit_note:",
                                                 key=f"lead_{cid}_{idx}", type="primary"):
                    lead_dialog(API_BASE_URL, HEADERS, prefill=msg["form"], session_id=cid)

            if msg.get("is_error"):
                continue
            if msg.get("feedback_given"):
                st.caption(msg.get("feedback_message", "Đã ghi nhận góp ý."))
                continue
            up = down = st.container(horizontal=True, gap="small")  # 👍 👎 side by side
            if up.button("👍", key=f"up_{cid}_{idx}"):
                ok, text = send_feedback({"query": msg["query"], "response": msg["content"],
                                          "is_positive": True, "correction": None})
                if ok:
                    msg.update(feedback_given=True, feedback_message=text)
                    st.rerun()
                st.error(text)
            if down.button("👎", key=f"down_{cid}_{idx}"):
                ss[f"show_fix_{cid}_{idx}"] = True
            if ss.get(f"show_fix_{cid}_{idx}"):
                fix = st.text_area("Thông tin đúng là gì? Hệ thống sẽ ghi nhớ sau khi được duyệt.",
                                   key=f"fix_{cid}_{idx}")
                if st.button("Gửi chỉnh sửa", key=f"send_fix_{cid}_{idx}", disabled=not fix.strip()):
                    ok, text = send_feedback({"query": msg["query"], "response": msg["content"],
                                              "is_positive": False, "correction": fix})
                    if ok:
                        msg.update(feedback_given=True, feedback_message=text)
                        st.rerun()
                    st.error(text)

if question:
    if not conv["manually_renamed"] and not any(m["role"] == "user" for m in history):
        conv["title"] = _one_line(question)  # the first question names the conversation, once
    history.append({"role": "user", "content": question})
    live = {"question": question, "time": datetime.now().strftime("%H:%M:%S"),
            "entries": [{"t": 0.0, "text": "Đã nhận câu hỏi", "level": "info"}]}
    conv["activity"].append(live)
    # Saved before streaming: if this run is interrupted (e.g. the user switches conversation),
    # the question and the partial answer stay in this conversation, marked as interrupted.
    reply = {"role": "assistant", "content": "", "query": question, "is_error": True, "interrupted": True}
    history.append(reply)
    conv["updated_at"] = time.time()
    render_log()
    meta: dict = {}

    with chat_col:
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            answer_box = st.empty()
            answer_box.markdown("_Đang xử lý…_")
            t0 = time.perf_counter()
            shown = ""
            log_ctx: dict = {}  # route + tools already announced, for the activity log
            grading: list[str] = []  # grader verdicts in order: "retry" then "pass" = self-corrected
            try:
                with requests.post(f"{API_BASE_URL}/chat/stream",
                                   json={"query": question, "session_id": cid},
                                   headers=HEADERS, stream=True, timeout=180) as resp:
                    if not resp.ok:
                        meta["error"] = _error_text(resp)
                    else:
                        for line in resp.iter_lines(decode_unicode=True):
                            if not line or not line.startswith("data:"):
                                continue
                            event = json.loads(line[5:].strip())
                            etype = event.get("type")
                            detail = event.get("detail") or {}
                            if etype == "progress" and event.get("node") == "grader":
                                grading.append(detail.get("verdict"))
                            elif etype == "progress" and "found_data" in detail:
                                meta["found_data"] = detail["found_data"]  # the last specialist run wins
                                meta["tool_failed"] = detail.get("tool_failed", False)
                            new_entries = entries_for_event(event, time.perf_counter() - t0, log_ctx)
                            if new_entries:
                                live["entries"] += new_entries
                                render_log()
                            if etype == "token":
                                shown += event["text"]
                                reply["content"] = shown
                                answer_box.markdown(format_answer_markdown(shown + "▌"), unsafe_allow_html=True)
                            elif etype == "reset":
                                shown = ""
                                answer_box.markdown("_Đang soạn lại câu trả lời cho chính xác hơn…_")
                            elif etype == "error":
                                meta["error"] = "Xin lỗi, hệ thống chưa trả lời được. Vui lòng thử lại."
                            elif etype == "final":
                                meta.update(route=event.get("route"), total=event.get("total"),
                                            final=event.get("response"), ragas=event.get("ragas"),
                                            form=event.get("form"))
            except requests.exceptions.RequestException:
                meta["error"] = "Không kết nối được tới hệ thống. Vui lòng kiểm tra backend."

            if meta.get("error") and not any(e["level"] == "error" for e in live["entries"]):
                live["entries"].append({"t": round(time.perf_counter() - t0, 1), "text": meta["error"], "level": "error"})
            # The final text is authoritative: the fact-checker may have added a warning.
            answer_box.markdown(format_answer_markdown(meta.get("error") or meta.get("final") or shown),
                                unsafe_allow_html=True)

    reply.update({
        "content": meta.get("error") or meta.get("final") or shown,
        "route": meta.get("route"),
        "total": meta.get("total"),
        "ragas": meta.get("ragas"),
        "form": meta.get("form"),
        "grading": grading,
        "found_data": meta.get("found_data"),
        "tool_failed": meta.get("tool_failed", False),
        "feedback_given": False,
        "is_error": bool(meta.get("error")),
        "interrupted": False,
    })
    conv["updated_at"] = time.time()
    st.rerun()
