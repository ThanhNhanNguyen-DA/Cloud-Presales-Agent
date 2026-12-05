import { seconds } from "@/lib/activityLog";
import type { LogEntry } from "@/lib/types";

type Item = { id: string; question: string; time: string; entries: LogEntry[] };
const BORDER = { info: "border-border", ok: "border-green-600", warn: "border-amber-500", error: "border-red-600" };

/** The latest question first, earlier ones folded. */
export function ActivityLog({ items, busy }: { items: Item[]; busy: boolean }) {
  return (
    <div className="min-h-0 flex-1 space-y-2 overflow-y-auto text-sm">
      {!items.length && (
        <p className="text-muted-foreground">
          Nhật ký sẽ hiện ở đây khi anh/chị đặt câu hỏi: hệ thống hiểu yêu cầu thế nào, dùng công cụ gì, kiểm tra số liệu ra sao và mất bao lâu.
        </p>
      )}
      {items.map((item, i) => (
        <details key={item.id} open={i === 0}>
          <summary className="cursor-pointer truncate py-1 font-medium" title={item.question}>{item.time} — {item.question}</summary>
          <ul className="space-y-1">
            {!item.entries.length && i === 0 && busy && <li className="text-muted-foreground">Đang xử lý…</li>}
            {item.entries.map((e, j) => (
              <li key={j} className={`border-l-2 py-0.5 pl-2 ${BORDER[e.level]}`}>
                <span className="font-mono text-xs text-muted-foreground">+{seconds(e.t)}s</span> {e.text}
              </li>
            ))}
          </ul>
        </details>
      ))}
    </div>
  );
}
