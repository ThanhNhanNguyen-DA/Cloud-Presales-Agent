"use client";

import { useEffect, useRef, useState } from "react";
import { useChat, type Chat } from "@ai-sdk/react";
import { ArrowUp, PanelRight, Square } from "lucide-react";
import { BRAND_OWNER } from "@/lib/brand";
import { logOf, textOf } from "@/lib/messages";
import type { ChatMessage, Prefill } from "@/lib/types";
import { useIsMobile } from "@/hooks/use-mobile";
import { ActivityLog } from "@/components/activity-log";
import { AssistantMessage } from "@/components/assistant-message";
import { HealthStatus } from "@/components/health-status";
import { Button } from "@/components/ui/button";
import { ResizableHandle, ResizablePanel, ResizablePanelGroup } from "@/components/ui/resizable";
import { Sheet, SheetContent, SheetDescription, SheetHeader, SheetTitle } from "@/components/ui/sheet";
import { SidebarTrigger } from "@/components/ui/sidebar";
import { Textarea } from "@/components/ui/textarea";

type Props = { chat: Chat<ChatMessage>; onAsk: (question: string) => void; onLead: (prefill: Prefill) => void };

export function ChatView({ chat, onAsk, onLead }: Props) {
  const { messages, sendMessage, setMessages, status, stop, error } = useChat({ chat });
  const [input, setInput] = useState("");
  const [logOpen, setLogOpen] = useState<boolean>(); // unset: open on desktop, closed on mobile
  const isMobile = useIsMobile();
  const showLog = logOpen ?? !isMobile;
  const busy = status === "submitted" || status === "streaming";
  const scroller = useRef<HTMLDivElement>(null);
  const stick = useRef(true); // follow the answer unless the user scrolled up

  useEffect(() => {
    if (stick.current) scroller.current?.scrollTo({ top: scroller.current.scrollHeight });
  }, [messages, status]);

  function ask() {
    const question = input.trim();
    if (!question || busy) return;
    onAsk(question);
    setInput("");
    stick.current = true;
    void sendMessage({ text: question, metadata: { time: new Date().toLocaleTimeString("vi-VN") } });
  }

  const activity = messages.flatMap((m, i) => {
    if (m.role !== "user" || !m.metadata?.time) return [];
    const reply = messages[i + 1]?.role === "assistant" ? messages[i + 1] : undefined;
    return [{ id: m.id, question: textOf(m), time: m.metadata.time, entries: logOf(reply) }];
  }).reverse();
  const log = <ActivityLog items={activity} busy={busy} />;

  const chatPanel = (
    <div className="flex h-full min-w-0 flex-col">
      <div ref={scroller} className="min-h-0 flex-1 overflow-y-auto" role="log" aria-label="Cuộc trò chuyện" aria-busy={busy}
        onScroll={(e) => {
          const el = e.currentTarget;
          stick.current = el.scrollHeight - el.scrollTop - el.clientHeight < 80;
        }}>
        <div className="mx-auto max-w-3xl space-y-6 p-4">
          {!messages.length && (
            <p className="pt-[20vh] text-center text-lg text-muted-foreground">
              Xin chào anh/chị! Tôi là trợ lý tư vấn của nhóm dịch vụ Cloud, CMC Telecom, thuộc Tập đoàn CMC.
              Anh/chị vui lòng đặt câu hỏi ở ô bên dưới.
            </p>
          )}
          {messages.map((m, i) => m.role === "user" ? (
            <p key={m.id} className="ml-auto w-fit max-w-[85%] rounded-2xl bg-muted px-4 py-2 whitespace-pre-wrap wrap-anywhere">{textOf(m)}</p>
          ) : (
            <AssistantMessage key={m.id} message={m} query={messages[i - 1] ? textOf(messages[i - 1]) : ""}
              streaming={busy && i === messages.length - 1} failed={!!error && i === messages.length - 1} onLead={onLead}
              onFeedback={(feedback) => setMessages((all) =>
                all.map((x) => (x.id === m.id ? { ...x, metadata: { ...x.metadata, feedback } } : x)))} />
          ))}
          {status === "submitted" && <p className="animate-pulse text-muted-foreground">Đang xử lý…</p>}
          {error && <p role="alert" className="rounded-lg border border-destructive/40 p-3 text-sm text-destructive">{error.message}</p>}
        </div>
      </div>
      <form className="mx-auto flex w-full max-w-3xl items-end gap-2 p-4" onSubmit={(e) => { e.preventDefault(); ask(); }}>
        <Textarea aria-label="Câu hỏi" placeholder="Nhập câu hỏi…" value={input} maxLength={2000} rows={1} autoFocus
          className="max-h-48 min-h-11 resize-none rounded-2xl px-4 py-2.5"
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={(e) => {
            // isComposing: Enter that confirms a Vietnamese IME word must not send
            if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) { e.preventDefault(); ask(); }
          }} />
        {busy
          ? <Button type="button" size="icon-lg" className="size-11 rounded-full" aria-label="Dừng trả lời" onClick={() => void stop()}><Square aria-hidden /></Button>
          : <Button type="submit" size="icon-lg" className="size-11 rounded-full" aria-label="Gửi" disabled={!input.trim()}><ArrowUp aria-hidden /></Button>}
      </form>
    </div>
  );

  return (
    <>
      <header className="flex flex-wrap items-center gap-3 border-b px-4 py-3">
        <SidebarTrigger aria-label="Ẩn / hiện thanh bên" />
        <div className="min-w-0 flex-1">
          <h1 className="text-lg font-semibold">Tư vấn dịch vụ Cloud CMC Telecom</h1>
          <p className="text-sm text-muted-foreground">{BRAND_OWNER}</p>
        </div>
        <HealthStatus />
        <Button variant="outline" size="icon" aria-label="Nhật ký hệ thống" title="Nhật ký hệ thống" aria-expanded={showLog}
          onClick={() => setLogOpen(!showLog)}><PanelRight aria-hidden /></Button>
      </header>
      <div className="min-h-0 flex-1">
        <ResizablePanelGroup orientation="horizontal">
          <ResizablePanel id="chat" minSize={360}>{chatPanel}</ResizablePanel>
          {!isMobile && showLog && (
            <>
              <ResizableHandle withHandle />
              <ResizablePanel id="log" defaultSize="30%" minSize={260}>
                <aside className="flex h-full flex-col p-4" aria-label="Nhật ký hệ thống">
                  <h2 className="pb-3 font-semibold">Nhật ký hệ thống</h2>
                  {log}
                </aside>
              </ResizablePanel>
            </>
          )}
        </ResizablePanelGroup>
      </div>
      <Sheet open={isMobile && showLog} onOpenChange={setLogOpen}>
        <SheetContent className="p-4">
          <SheetHeader className="p-0">
            <SheetTitle>Nhật ký hệ thống</SheetTitle>
            <SheetDescription className="sr-only">Các bước hệ thống đã làm cho từng câu hỏi</SheetDescription>
          </SheetHeader>
          {log}
        </SheetContent>
      </Sheet>
    </>
  );
}
