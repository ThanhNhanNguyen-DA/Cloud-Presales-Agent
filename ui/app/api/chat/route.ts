import { createUIMessageStream, createUIMessageStreamResponse } from "ai";
import { errorText, OFFLINE } from "@/lib/api";
import { callBackend, isJson } from "@/lib/backend";
import { toUIChunks } from "@/lib/chatStream";
import { readEvents } from "@/lib/sse";
import type { ChatMessage } from "@/lib/types";

/** FastAPI /chat/stream -> Vercel AI SDK stream. Errors are plain text: useChat shows them as is. */
export async function POST(request: Request) {
  if (!isJson(request)) return new Response("JSON only", { status: 415 });
  const body = await request.text();
  let upstream: Response;
  try {
    // request.signal: when the user stops or leaves, the backend stops working too
    upstream = await callBackend("chat/stream", { method: "POST", body, signal: request.signal });
  } catch {
    return new Response(OFFLINE, { status: 503 });
  }
  if (!upstream.ok || !upstream.body) return new Response(errorText(upstream), { status: upstream.ok ? 502 : upstream.status });
  const events = readEvents(upstream.body);
  return createUIMessageStreamResponse({
    stream: createUIMessageStream<ChatMessage>({
      execute: async ({ writer }) => {
        for await (const chunk of toUIChunks(events)) writer.write(chunk);
      },
    }),
    headers: { "Cache-Control": "no-cache, no-transform" }, // gzip would hold back tokens
  });
}
