"use client";

import { useState } from "react";
import { FileText, NotebookPen, ThumbsDown, ThumbsUp } from "lucide-react";
import Markdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { gradingStatus, percent, routeBadge, seconds } from "@/lib/activityLog";
import { sendFeedback } from "@/lib/api";
import { remarkBr } from "@/lib/markdown";
import { finalOf, textOf } from "@/lib/messages";
import type { ChatMessage, Final, Prefill, Source } from "@/lib/types";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Textarea } from "@/components/ui/textarea";

const TONE = {
  ok: "text-green-700 dark:text-green-400",
  warn: "text-amber-700 dark:text-amber-400", error: "text-red-600 dark:text-red-400", muted: "text-muted-foreground",
};

type Props = {
  message: ChatMessage; query: string; streaming: boolean; failed: boolean;
  onLead: (prefill: Prefill) => void; onFeedback: (text: string) => void;
};

export function AssistantMessage({ message, query, streaming, failed, onLead, onFeedback }: Props) {
  const final = finalOf(message);
  const text = textOf(message);
  return (
    <article className="space-y-3">
      <div className="answer">
        <Markdown remarkPlugins={[remarkGfm, remarkBr]}
          components={{ a: ({ node: _, ...props }) => <a {...props} target="_blank" rel="noopener noreferrer" /> }}>
          {text}
        </Markdown>
      </div>
      {streaming && <p className="animate-pulse text-sm text-muted-foreground">{text ? "Đang hoàn tất…" : "Đang soạn và kiểm tra câu trả lời…"}</p>}
      {message.metadata?.restored && <p className="text-xs text-muted-foreground">Tin nhắn trước đó trong cuộc trò chuyện</p>}
      {!final && !streaming && !failed && !message.metadata?.restored && (
        <p className="text-xs text-muted-foreground">Câu trả lời bị dừng giữa chừng. Hãy gửi lại câu hỏi nếu cần.</p>
      )}
      {final && (
        <>
          {final.sources.length > 0 && <Sources sources={final.sources} />}
          <Meta final={final} />
          {final.form && (
            <Button onClick={() => onLead(final.form!)}><NotebookPen aria-hidden /> Mở form đã điền sẵn</Button>
          )}
          <Feedback given={message.metadata?.feedback} query={query} response={text} onGiven={onFeedback} />
        </>
      )}
    </article>
  );
}

function Sources({ sources }: { sources: Source[] }) {
  return (
    <details className="rounded-lg border p-3 text-sm">
      <summary className="cursor-pointer font-medium">Tài liệu đã tra cứu ({sources.length})</summary>
      <ul className="mt-2 space-y-2">
        {sources.map((s, i) => (
          <li key={i} className="flex gap-2">
            <FileText className="mt-0.5 size-4 shrink-0" aria-hidden />
            <div className="min-w-0 wrap-anywhere">
              <span className="font-medium">{s.service}</span> · {s.category}{s.section && ` · ${s.section}`}
              <div className="text-muted-foreground">
                {/^https?:\/\//.test(s.source)
                  ? <a className="underline" href={s.source} target="_blank" rel="noopener noreferrer">{s.source}</a> : s.source}
              </div>
            </div>
          </li>
        ))}
      </ul>
    </details>
  );
}

function Meta({ final }: { final: Final }) {
  const status = gradingStatus(final.grading, final.foundData, final.toolFailed);
  const parts = [routeBadge(final.route)];
  if (typeof final.total === "number") parts.push(`${seconds(final.total)} giây`);
  if (final.route !== "general" && final.route !== "lead") { // no tool data to score against otherwise
    if (typeof final.ragas?.faithfulness === "number") parts.push(`Bám sát dữ liệu ${percent(final.ragas.faithfulness)}`);
    if (typeof final.ragas?.answer_relevancy === "number") parts.push(`Đúng trọng tâm ${percent(final.ragas.answer_relevancy)}`);
  }
  return (
    <div className="flex flex-wrap items-center gap-2 text-xs text-muted-foreground">
      {status && <Badge variant="outline" className={TONE[status.tone]}>{status.label}</Badge>}
      <span>{parts.join(" · ")}</span>
    </div>
  );
}

function Feedback({ given, query, response, onGiven }: {
  given?: string; query: string; response: string; onGiven: (text: string) => void;
}) {
  const [fixing, setFixing] = useState(false);
  const [fix, setFix] = useState("");
  const [sending, setSending] = useState(false);
  const [error, setError] = useState("");
  if (given) return <p role="status" className="text-xs text-muted-foreground">{given}</p>;

  async function send(correction: string | null) {
    setSending(true);
    setError("");
    try {
      onGiven(await sendFeedback(query, response, correction));
    } catch (e) {
      setError((e as Error).message);
    }
    setSending(false);
  }
  return (
    <div className="space-y-2">
      <Button variant="ghost" size="icon-sm" aria-label="Câu trả lời tốt" disabled={sending} onClick={() => send(null)}><ThumbsUp aria-hidden /></Button>
      <Button variant="ghost" size="icon-sm" aria-label="Câu trả lời chưa đúng" aria-expanded={fixing} disabled={sending}
        onClick={() => setFixing(!fixing)}><ThumbsDown aria-hidden /></Button>
      {fixing && (
        <form className="space-y-2" onSubmit={(e) => { e.preventDefault(); void send(fix); }}>
          <label className="block space-y-1 text-sm">
            <span>Thông tin đúng là gì? Hệ thống sẽ ghi nhớ sau khi được duyệt.</span>
            <Textarea value={fix} maxLength={2000} onChange={(e) => setFix(e.target.value)} />
          </label>
          <Button size="sm" type="submit" disabled={sending || !fix.trim()}>Gửi chỉnh sửa</Button>
        </form>
      )}
      {error && <p role="alert" className="text-sm text-destructive">{error}</p>}
    </div>
  );
}
