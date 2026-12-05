import type { ChatMessage, Final, LogEntry } from "./types.ts";

export function finalOf(message: ChatMessage): Final | undefined {
  return message.parts.find((p) => p.type === "data-final")?.data;
}
/** The answer to show: the final text, else the latest draft. */
export function textOf(message: ChatMessage): string {
  return finalOf(message)?.response || (message.parts.findLast((p) => p.type === "text")?.text ?? "");
}
export function logOf(message?: ChatMessage): LogEntry[] {
  return message?.parts.flatMap((p) => (p.type === "data-log" ? [p.data] : [])) ?? [];
}
