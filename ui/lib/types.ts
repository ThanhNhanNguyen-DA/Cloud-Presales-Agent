import type { UIMessage } from "ai";

export type Level = "info" | "ok" | "warn" | "error";
export type LogEntry = { t: number; text: string; level: Level };
export type Ragas = { faithfulness?: number | null; answer_relevancy?: number | null };
export type Prefill = Record<string, string | number | null | undefined>;
export type Source = { service: string; category: string; source: string; section: string | null };

/** One `data:` event of POST /chat/stream (documented in app/main.py). */
export type StreamEvent = {
  type: string;
  node?: string;
  detail?: {
    route?: string; used_corrections?: boolean; tool?: string; tools?: string[];
    found_data?: boolean | null; tool_failed?: boolean; verdict?: string;
  };
  text?: string;
  route?: string | null;
  response?: string | null;
  total?: number;
  ragas?: Ragas | null;
  form?: Prefill | null;
  sources?: Source[];
} & Ragas;

/** The finished answer. `response` is authoritative: the fact-checker may have added a warning. */
export type Final = {
  response: string; route?: string | null; total?: number; ragas?: Ragas | null; form?: Prefill | null;
  sources: Source[]; grading: string[]; foundData?: boolean | null; toolFailed?: boolean;
};
export type ChatMessage = UIMessage<
  { time?: string; restored?: boolean; feedback?: string },
  { log: LogEntry; final: Final }
>;
