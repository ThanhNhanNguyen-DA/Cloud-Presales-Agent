"""
Contact / consultation booking and configuration-request form (POST /leads).

Opened from the sidebar (empty) or under a Lead Agent answer (pre-filled with what the user
said in the chat). `lead_payload` is pure so it can be unit-tested; `lead_dialog` draws it.
"""

from __future__ import annotations

import re
from datetime import date, datetime, time

import requests
import streamlit as st

KINDS = {"contact": "Liên hệ / Đặt lịch tư vấn", "config": "Nhu cầu cấu hình"}
APP_TYPES = ["java", "nodejs", "php", "python"]
STORAGE_CLASSES = ["Standard", "Cool", "Archive"]
NUMBER_FIELDS = ("ccu", "data_volume_gb", "bandwidth_mbps", "db_size_gb",
                 "monthly_growth_rate_percent", "months", "required_iops")


def parse_time(text: str | None) -> tuple[date | None, time | None]:
    """Best effort for the agent's 'YYYY-MM-DD HH:MM'; anything else is left for the user."""
    match = re.search(r"(\d{4}-\d{2}-\d{2})(?:[ T](\d{1,2}:\d{2}))?", text or "")
    if not match:
        return None, None
    try:
        day = date.fromisoformat(match.group(1))
        at = time.fromisoformat(match.group(2).zfill(5)) if match.group(2) else None
    except ValueError:
        return None, None
    return day, at


def lead_payload(kind: str, values: dict, session_id: str | None = None) -> dict:
    """Form values -> /leads body: empty fields dropped, 0 means 'not given' for numbers."""
    def text(key):
        return (values.get(key) or "").strip() or None

    day, at = values.get("day"), values.get("at")
    when = datetime.combine(day, at or time(9, 0)).isoformat() if day else None
    payload = {"kind": kind, "name": text("name") or "", "company": text("company"), "email": text("email"),
               "phone": text("phone"), "note": text("note"), "preferred_time": when, "session_id": session_id}
    if kind == "config":
        req = {k: values[k] for k in NUMBER_FIELDS if values.get(k)}
        for key in ("app_type", "storage_class", "budget"):
            if text(key):
                req[key] = text(key)
        payload["requirements"] = req
    return {k: v for k, v in payload.items() if v is not None}


@st.dialog("Gửi yêu cầu tư vấn", width="large")
def lead_dialog(api_base_url: str, headers: dict, kind: str = "contact", prefill: dict | None = None,
                session_id: str | None = None) -> None:
    prefill = prefill or {}
    kind = st.segmented_control("Loại yêu cầu", list(KINDS), format_func=KINDS.get,
                                default=prefill.get("kind", kind)) or "contact"
    day, at = parse_time(prefill.get("preferred_time"))
    with st.form("lead_form", border=False):
        c1, c2 = st.columns(2)
        values = {
            "name": c1.text_input("Họ tên *", value=prefill.get("name", ""), max_chars=200),
            "company": c2.text_input("Công ty", value=prefill.get("company", ""), max_chars=200),
            "email": c1.text_input("Email", value=prefill.get("email", ""), max_chars=254),
            "phone": c2.text_input("Số điện thoại", value=prefill.get("phone", ""), max_chars=20),
        }
        if kind == "contact":
            values["day"] = c1.date_input("Ngày hẹn tư vấn", value=day, min_value=date.today())
            values["at"] = c2.time_input("Giờ hẹn", value=at or time(9, 0), step=1800)
        else:
            def num(col, label, key, step=1.0):
                return col.number_input(label, min_value=0.0, step=step, value=float(prefill.get(key) or 0))
            app = prefill.get("app_type")
            values["app_type"] = c1.selectbox("Nền tảng ứng dụng", APP_TYPES,
                                              index=APP_TYPES.index(app) if app in APP_TYPES else None)
            values["ccu"] = int(num(c2, "Số người dùng đồng thời", "ccu", 10))
            values["data_volume_gb"] = num(c1, "Dữ liệu cần sao lưu (GB)", "data_volume_gb", 10)
            values["bandwidth_mbps"] = num(c2, "Băng thông (Mbps)", "bandwidth_mbps", 10)
            sc = prefill.get("storage_class")
            values["storage_class"] = c1.selectbox("Lớp lưu trữ", STORAGE_CLASSES,
                                                   index=STORAGE_CLASSES.index(sc) if sc in STORAGE_CLASSES else 0)
            values["db_size_gb"] = num(c2, "Database hiện tại (GB)", "db_size_gb", 10)
            values["monthly_growth_rate_percent"] = num(c1, "Tăng trưởng DB (%/tháng)", "monthly_growth_rate_percent")
            values["months"] = int(num(c2, "Dự phóng (tháng)", "months"))
            values["required_iops"] = int(num(c1, "IOPS cần", "required_iops", 100))
            values["budget"] = c2.text_input("Ngân sách dự kiến", max_chars=200)
        values["note"] = st.text_area("Ghi chú", value=prefill.get("note", ""), max_chars=2000)
        submitted = st.form_submit_button("Gửi yêu cầu", type="primary")
    if not submitted:
        return
    if not values["name"].strip() or not (values["email"].strip() or values["phone"].strip()):
        st.error("Vui lòng nhập họ tên và email hoặc số điện thoại.")
        return
    try:
        resp = requests.post(f"{api_base_url}/leads", json=lead_payload(kind, values, session_id),
                             headers=headers, timeout=30)
    except requests.exceptions.RequestException:
        st.error("Không kết nối được tới hệ thống. Vui lòng thử lại.")
        return
    if resp.status_code != 200:
        detail = resp.json().get("detail") if "json" in resp.headers.get("content-type", "") else None
        st.error(f"Chưa gửi được yêu cầu: {detail if isinstance(detail, str) else 'kiểm tra lại các trường.'}")
        return
    st.success("Đã gửi yêu cầu. Bộ phận Presales sẽ liên hệ với bạn sớm.")
    sizing = resp.json().get("sizing")
    if sizing:
        st.markdown("**Ước tính sơ bộ theo nhu cầu của bạn** (cần Presales xác nhận trước khi báo giá):")
        st.json(sizing)
