/** Contact / consultation booking and configuration-request form (POST /leads). */
export type LeadKind = "contact" | "config";
export const NUMBER_FIELDS = ["ccu", "data_volume_gb", "bandwidth_mbps", "db_size_gb",
  "monthly_growth_rate_percent", "months", "required_iops"];

/** Best effort for the agent's 'YYYY-MM-DD HH:MM'; anything else is left for the user. */
export function parseTime(text?: string | null): { day: string; at: string } {
  const match = /(\d{4}-\d{2}-\d{2})(?:[ T](\d{1,2}:\d{2}))?/.exec(text ?? "");
  const day = match?.[1] ?? "";
  const at = match?.[2]?.padStart(5, "0") ?? "";
  const date = new Date(`${day}T${at || "00:00"}:00Z`);
  const valid = !Number.isNaN(date.getTime()) && date.toISOString().startsWith(day); // rejects 2026-02-30
  return day && valid ? { day, at } : { day: "", at: "" };
}

/** Form values -> /leads body: empty fields dropped, 0 means "not given" for numbers. */
export function leadPayload(kind: LeadKind, values: Record<string, string>, sessionId: string) {
  const payload: Record<string, unknown> = { kind, session_id: sessionId };
  const copy = (target: Record<string, unknown>, keys: string[]) => {
    for (const key of keys) if (values[key]?.trim()) target[key] = values[key].trim();
  };
  copy(payload, ["name", "company", "email", "phone", "note"]);
  if (kind === "contact") {
    if (values.day) payload.preferred_time = `${values.day}T${values.at || "09:00"}:00`;
    return payload;
  }
  const requirements: Record<string, unknown> = {};
  for (const key of NUMBER_FIELDS) if (Number(values[key])) requirements[key] = Number(values[key]);
  copy(requirements, ["app_type", "storage_class", "budget"]);
  return { ...payload, requirements };
}
