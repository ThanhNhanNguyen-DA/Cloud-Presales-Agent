/** Translates our FastAPI stream events into Vercel AI SDK message chunks. */
import type { InferUIMessageChunk } from "ai";
import { entriesForEvent, newLogContext } from "./activityLog.ts";
import type { ChatMessage, LogEntry, StreamEvent } from "./types.ts";

type Chunk = InferUIMessageChunk<ChatMessage>;
const FAILED = "Xin lỗi, hệ thống chưa trả lời được. Vui lòng thử lại.";

export async function* toUIChunks(events: AsyncIterable<StreamEvent>): AsyncGenerator<Chunk> {
  const started = performance.now();
  const elapsed = () => (performance.now() - started) / 1000;
  const log = (data: LogEntry): Chunk => ({ type: "data-log", data });
  const ctx = newLogContext();
  const grading: string[] = [];
  let foundData: boolean | null | undefined;
  let toolFailed = false;
  let drafts = 0; // each draft is its own text part; the page shows only the latest
  let open = false;
  let finished = false;
  const closeText = function* (): Generator<Chunk> {
    if (open) yield { type: "text-end", id: `draft-${drafts}` };
    open = false;
  };

  yield { type: "start" };
  yield log({ t: 0, text: "Đã nhận câu hỏi", level: "info" });
  try {
    for await (const event of events) {
      const d = event.detail ?? {};
      if (event.type === "progress" && event.node === "grader" && d.verdict) grading.push(d.verdict);
      if (event.type === "progress" && "found_data" in d) {
        foundData = d.found_data; // the last specialist run wins
        toolFailed = d.tool_failed ?? false;
      }
      for (const entry of entriesForEvent(event, elapsed(), ctx)) yield log(entry);
      if (event.type === "token" && event.text) {
        if (!open) {
          open = true;
          yield { type: "text-start", id: `draft-${++drafts}` };
        }
        // Checked answers arrive in one piece: type them out word by word, in 1.5 s at most.
        const words = event.text.match(/\s*\S+\s*/g) ?? [event.text];
        for (const [i, delta] of words.entries()) {
          if (i) await new Promise((resolve) => setTimeout(resolve, Math.min(20, 1500 / words.length)));
          yield { type: "text-delta", id: `draft-${drafts}`, delta };
        }
      } else if (event.type === "reset") {
        yield* closeText();
      } else if (event.type === "error") {
        break;
      } else if (event.type === "final") {
        finished = true;
        yield* closeText();
        yield {
          type: "data-final",
          data: {
            response: event.response ?? "", route: event.route, total: event.total, ragas: event.ragas,
            form: event.form, sources: event.sources ?? [], grading, foundData, toolFailed,
          },
        };
      }
    }
  } catch (error) {
    console.error("Chat stream interrupted:", error);
  }
  yield* closeText();
  if (!finished) yield { type: "error", errorText: FAILED }; // also when the backend dies mid-answer
  yield { type: "finish" };
}
