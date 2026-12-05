import type { ChatMessage } from "./types.ts";

export const OFFLINE = "Không kết nối được tới hệ thống. Vui lòng kiểm tra backend.";

export function errorText(resp: Response): string {
  switch (resp.status) {
    case 401: return "Hệ thống từ chối khóa truy cập (kiểm tra PRESALES_API_KEY hoặc API_KEYS trong .env).";
    case 422: return "Nội dung không hợp lệ (có thể đang trống hoặc dài quá 2000 ký tự).";
    case 429: return `Anh/chị gửi hơi nhanh — vui lòng đợi ${resp.headers.get("Retry-After") ?? "vài"} giây rồi thử lại.`;
    case 503: return OFFLINE;
    default: return `Hệ thống đang gặp lỗi (mã ${resp.status}). Vui lòng thử lại sau.`;
  }
}

export const post = (path: string, body: unknown) =>
  fetch(`/api/${path}`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });

/** null = API unreachable. 5 s is above the backend's own 3 s database check. */
export async function fetchHealth(): Promise<{ database?: string } | null> {
  try {
    const resp = await fetch("/api/health", { signal: AbortSignal.timeout(5000) });
    return resp.ok ? await resp.json() : null;
  } catch {
    return null;
  }
}

/** Messages the backend saved for this conversation; empty if none or unreachable. */
export async function fetchHistory(sid: string): Promise<ChatMessage[]> {
  try {
    const resp = await fetch(`/api/history?session_id=${encodeURIComponent(sid)}`, { signal: AbortSignal.timeout(10000) });
    if (!resp.ok) return [];
    const { messages } = (await resp.json()) as { messages: { role: "user" | "assistant"; content: string }[] };
    return messages.map(({ role, content }, i) => ({
      id: `restored-${i}`, role, parts: [{ type: "text", text: content }], metadata: { restored: true },
    }));
  } catch {
    return [];
  }
}

/** Returns the thank-you text; throws an Error whose message can be shown to the user. */
export async function sendFeedback(query: string, response: string, correction: string | null): Promise<string> {
  const resp = await post("feedback", { query, response, is_positive: correction === null, correction })
    .catch(() => { throw new Error(OFFLINE); });
  if (!resp.ok) throw new Error(errorText(resp));
  return correction === null ? "Đã ghi nhận góp ý. Cảm ơn anh/chị!"
    : "Đã ghi nhận chỉnh sửa — sẽ được áp dụng sau khi người duyệt xác nhận.";
}
