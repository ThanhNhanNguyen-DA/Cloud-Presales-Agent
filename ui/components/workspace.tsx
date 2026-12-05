"use client";

import { useEffect, useRef, useState } from "react";
import { Chat } from "@ai-sdk/react";
import { DefaultChatTransport } from "ai";
import { fetchHistory } from "@/lib/api";
import { textOf } from "@/lib/messages";
import type { ChatMessage, Prefill } from "@/lib/types";
import { ChatView } from "@/components/chat-view";
import { ConversationSidebar } from "@/components/conversation-sidebar";
import { LeadDialog } from "@/components/lead-dialog";
import { SidebarInset, SidebarProvider } from "@/components/ui/sidebar";

/** `id` is also the backend session_id and the URL's ?sid=, so a reload restores the conversation. */
export type Conversation = { id: string; title: string; renamed: boolean; updatedAt: number; chat: Chat<ChatMessage> };

const oneLine = (text: string) => text.trim().replace(/\s+/g, " ");
// crypto.randomUUID only exists on https/localhost
const newId = () => Array.from(crypto.getRandomValues(new Uint8Array(16)), (b) => b.toString(16).padStart(2, "0")).join("");

function createConversation(id: string, messages: ChatMessage[] = []): Conversation {
  const transport = new DefaultChatTransport<ChatMessage>({
    api: "/api/chat",
    // only the new question is sent: the backend keeps the conversation's history
    prepareSendMessagesRequest: ({ messages }) => ({ body: { query: textOf(messages.at(-1)!), session_id: id } }),
  });
  const first = messages.find((m) => m.role === "user");
  return {
    id, renamed: false, updatedAt: Date.now(),
    title: (first && oneLine(textOf(first))) || "Cuộc trò chuyện mới",
    chat: new Chat<ChatMessage>({ id, messages, transport }),
  };
}

export function Workspace() {
  const [conversations, setConversations] = useState<Conversation[]>([]);
  const [activeId, setActiveId] = useState("");
  const [lead, setLead] = useState<{ open: boolean; key: number; prefill?: Prefill }>({ open: false, key: 0 });
  const started = useRef(false);
  const active = conversations.find((c) => c.id === activeId);

  function select(id: string) {
    setActiveId(id);
    history.replaceState(null, "", `?sid=${encodeURIComponent(id)}`);
  }
  function add(conversation: Conversation) {
    setConversations((all) => [...all, conversation]);
    select(conversation.id);
  }
  function update(id: string, change: Partial<Conversation>) {
    setConversations((all) => all.map((c) => (c.id === id ? { ...c, ...change } : c)));
  }

  useEffect(() => {
    if (started.current) return;
    started.current = true;
    const sid = new URLSearchParams(location.search).get("sid") ?? "";
    if (/^[A-Za-z0-9_.:-]{1,100}$/.test(sid)) fetchHistory(sid).then((messages) => add(createConversation(sid, messages)));
    else add(createConversation(newId()));
  });

  function startNew() {
    // an empty conversation is reused instead of piling up blank ones
    if (active?.chat.messages.length) add(createConversation(newId()));
  }
  function onAsk(question: string) {
    if (!active) return;
    const isFirst = !active.renamed && !active.chat.messages.some((m) => m.role === "user");
    update(active.id, { updatedAt: Date.now(), ...(isFirst && { title: oneLine(question) }) });
  }
  const openLead = (prefill?: Prefill) => setLead(({ key }) => ({ open: true, key: key + 1, prefill }));

  return (
    <SidebarProvider>
      <ConversationSidebar
        conversations={conversations} activeId={activeId} onSelect={select} onNew={startNew} onLead={() => openLead()}
        onRename={(id, name) => { if (oneLine(name)) update(id, { title: oneLine(name), renamed: true }); }}
      />
      <SidebarInset className="h-dvh min-w-0 overflow-hidden">
        {active ? <ChatView key={active.id} chat={active.chat} onAsk={onAsk} onLead={openLead} />
          : <p className="m-auto text-muted-foreground" role="status">Đang tải…</p>}
      </SidebarInset>
      <LeadDialog key={lead.key} open={lead.open} prefill={lead.prefill} sessionId={activeId}
        onOpenChange={(open) => setLead((l) => ({ ...l, open }))} />
    </SidebarProvider>
  );
}
