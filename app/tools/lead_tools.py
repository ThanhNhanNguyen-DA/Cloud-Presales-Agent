"""
Sales leads: contact / consultation booking and configuration requests.

* `prefill_form` — the Lead Agent's only tool. It returns the fields the user already gave
  in the chat; it never writes anything. The user reviews and submits the form in the UI.
* `sizing_for` — runs the existing calculator tools on a configuration request, so the
  submitted form gets concrete figures without an LLM.
* `save_lead` — inserts a validated lead (POST /leads) into `cloud_leads` (migration 007).
"""

from __future__ import annotations

from typing import Literal

from langchain_core.tools import tool

from app.db.supabase_client import supabase
from app.tools.presales_tools import calculate_backup_and_cost, size_database_storage, size_web_app_vm


@tool
def prefill_form(
    kind: Literal["contact", "config"],
    name: str | None = None,
    company: str | None = None,
    email: str | None = None,
    phone: str | None = None,
    preferred_time: str | None = None,
    note: str | None = None,
    app_type: str | None = None,
    ccu: int | None = None,
    data_volume_gb: float | None = None,
    bandwidth_mbps: float | None = None,
    storage_class: str | None = None,
    db_size_gb: float | None = None,
    monthly_growth_rate_percent: float | None = None,
    months: int | None = None,
    required_iops: int | None = None,
) -> dict:
    """
    Opens a form for the user, pre-filled with what they ALREADY said in the conversation.
    Nothing is saved: the user checks the fields and submits the form themselves.

    Args:
        kind: 'contact' = contact request / book a consultation; 'config' = configuration
            (infrastructure needs) request.
        name, company, email, phone: contact details exactly as the user wrote them; leave
            empty if not given. Never invent them.
        preferred_time: requested consultation time as the user said it (e.g. '2026-12-01 14:00').
        note: short summary of what the customer needs.
        app_type: application runtime: java, nodejs, php or python.
        ccu: concurrent users.
        data_volume_gb, bandwidth_mbps, storage_class: backup / storage needs.
        db_size_gb, monthly_growth_rate_percent, months, required_iops: database needs.
    """
    fields = {k: v for k, v in locals().items() if v not in (None, "")}
    return {"form": fields}


def sizing_for(req: dict) -> dict:
    """Run every calculator tool whose required inputs are present in the request."""
    result = {}
    if req.get("ccu"):
        result["vm"] = size_web_app_vm.invoke({"ccu": req["ccu"], "app_type": req.get("app_type") or "java"})
    if req.get("data_volume_gb") and req.get("bandwidth_mbps"):
        result["backup"] = calculate_backup_and_cost.invoke({
            "data_volume_gb": req["data_volume_gb"], "bandwidth_mbps": req["bandwidth_mbps"],
            "storage_class": req.get("storage_class") or "Standard"})
    db = ("db_size_gb", "monthly_growth_rate_percent", "months", "required_iops")
    if all(req.get(k) is not None for k in db):
        result["database"] = size_database_storage.invoke({
            "current_size_gb": req["db_size_gb"], "monthly_growth_rate_percent": req["monthly_growth_rate_percent"],
            "months": req["months"], "required_iops": req["required_iops"]})
    return result


def save_lead(row: dict) -> str:
    """Insert one lead; returns its id."""
    data = supabase.table("cloud_leads").insert(row).execute().data or [{}]
    return str(data[0].get("id") or "")
