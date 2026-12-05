/** Turns the backend's stream events into short, plain-Vietnamese lines for "Nhật ký hệ thống". */
import type { Level, LogEntry, StreamEvent } from "./types.ts";

const ROUTE_LABELS = new Map([
  ["calculator", "Tính toán chi phí / cấu hình"],
  ["document", "Tra cứu tài liệu sản phẩm"],
  ["general", "Trò chuyện chung"],
  ["lead", "Liên hệ / đặt lịch tư vấn"],
]);
const TOOL_LABELS = new Map([
  ["calculate_backup_and_cost", "máy tính thời gian sao lưu & chi phí lưu trữ"],
  ["size_web_app_vm", "công cụ ước tính cấu hình máy chủ"],
  ["size_database_storage", "công cụ ước tính dung lượng database"],
  ["search_cloud_documents", "kho tài liệu sản phẩm"],
  ["prefill_form", "form liên hệ / nhu cầu cấu hình"],
]);
// "retry" is left out on purpose: users don't see that a draft was rewritten.
const VERDICTS = new Map<string | undefined, [string, Level]>([
  ["pass", ["Đã kiểm tra: số liệu khớp với dữ liệu gốc", "ok"]],
  ["skipped", ["Không có số liệu cần đối chiếu", "info"]],
  ["warn", ["Vẫn còn chênh lệch — câu trả lời có kèm cảnh báo, nên kiểm tra lại", "warn"]],
  ["unverified", ["Không tự kiểm tra được — nên kiểm tra lại số liệu", "warn"]],
]);

export const routeBadge = (route?: string | null) => ROUTE_LABELS.get(route ?? "") ?? "Không xác định";
export const seconds = (n: number) => n.toFixed(1).replace(".", ",");
export const percent = (n: number) => `${Math.round(n * 100)}%`;
const toolLabel = (name: string) => TOOL_LABELS.get(name) ?? name;

/** Per question: the route, and the tools already announced (so none is reported twice). */
export type LogContext = { route?: string; tools: Set<string> };
export const newLogContext = (): LogContext => ({ tools: new Set() });

export function entriesForEvent(event: StreamEvent, t: number, ctx = newLogContext()): LogEntry[] {
  const entry = (text: string, level: Level = "info"): LogEntry => ({ t: Math.max(0, t), text, level });
  const d = event.detail ?? {};
  switch (event.type) {
    case "ttft":
      return [entry("Đang hiển thị câu trả lời")];
    case "ragas": {
      if (ctx.route === "general") return []; // small talk: there is no data to score against
      const parts: string[] = [];
      if (typeof event.faithfulness === "number") parts.push(`bám sát dữ liệu ${percent(event.faithfulness)}`);
      if (typeof event.answer_relevancy === "number") parts.push(`đúng trọng tâm ${percent(event.answer_relevancy)}`);
      return parts.length ? [entry("Chấm điểm chất lượng: " + parts.join(", "))] : [];
    }
    case "final":
      return [entry(typeof event.total === "number" ? `Hoàn tất sau ${seconds(event.total)} giây` : "Hoàn tất", "ok")];
    case "error":
      return [entry("Có lỗi khi trả lời — vui lòng thử lại", "error")];
    case "progress":
      break;
    default:
      return [];
  }
  switch (event.node) {
    case "tool_call": {
      const label = toolLabel(d.tool ?? "công cụ");
      if (ctx.tools.has(label)) return [];
      ctx.tools.add(label);
      return [entry(`Đang dùng: ${label}`)];
    }
    case "cache":
      return [entry("Câu hỏi này đã được trả lời trước đó — dùng lại kết quả đã kiểm tra, không tốn lượt gọi AI", "ok")];
    case "supervisor": {
      ctx.route = d.route;
      const out = [entry(`Đã hiểu yêu cầu: ${routeBadge(d.route)}`)];
      if (d.used_corrections) out.push(entry("Áp dụng góp ý đã được duyệt trước đây"));
      return out;
    }
    case "calculator":
    case "document": {
      if (!d.tools?.length) return [entry("Chưa đủ thông tin để tính / tra cứu — sẽ hỏi lại anh/chị", "warn")];
      const fresh = [...new Set(d.tools.map(toolLabel))].filter((label) => !ctx.tools.has(label));
      fresh.forEach((label) => ctx.tools.add(label));
      const out = fresh.length ? [entry(`Đã dùng: ${fresh.join(", ")}`)] : [];
      if (d.tool_failed) {
        out.push(entry("Không truy cập được kho dữ liệu (lỗi hệ thống, không phải là không có thông tin)", "error"));
      } else if (d.found_data === false) {
        out.push(entry("Không tìm thấy dữ liệu phù hợp trong hệ thống", "warn"));
      }
      return out;
    }
    case "general":
      return [entry("Trả lời trực tiếp, không cần tra cứu")];
    case "grader": {
      const verdict = VERDICTS.get(d.verdict);
      return verdict ? [entry(...verdict)] : [];
    }
    default:
      return [];
  }
}

/**
 * Fact-check badge under an answer; null when nothing was checked. A "pass" with no data found
 * only means nothing was invented, and a failed lookup must not look like "no information".
 */
export function gradingStatus(verdicts: string[] = [], foundData?: boolean | null, toolFailed = false):
  { label: string; tone: "ok" | "warn" | "error" | "muted" } | null {
  if (toolFailed) return { label: "Lỗi hệ thống tra cứu", tone: "error" };
  const last = verdicts.at(-1);
  if (!last || last === "skipped") return null;
  if (last !== "pass") return { label: "Warning", tone: "warn" }; // the answer carries a caveat
  if (foundData === false) return { label: "Không có dữ liệu", tone: "muted" };
  return { label: "Verified", tone: "ok" };
}
