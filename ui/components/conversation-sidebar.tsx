"use client";

import { useState } from "react";
import { CalendarDays, ChevronDown, Cloud, Pencil, Plus } from "lucide-react";
import type { Conversation } from "@/components/workspace";
import { Button } from "@/components/ui/button";
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from "@/components/ui/collapsible";
import { Input } from "@/components/ui/input";
import {
  Sidebar, SidebarContent, SidebarGroup, SidebarHeader, SidebarMenu, SidebarMenuAction, SidebarMenuButton,
  SidebarMenuItem, useSidebar,
} from "@/components/ui/sidebar";

type Props = {
  conversations: Conversation[]; activeId: string; onSelect: (id: string) => void; onNew: () => void;
  onLead: () => void; onRename: (id: string, name: string) => void;
};

export function ConversationSidebar({ conversations, activeId, onSelect, onNew, onLead, onRename }: Props) {
  const [renaming, setRenaming] = useState("");
  const { setOpenMobile } = useSidebar();
  const closeAfter = (action: () => void) => () => { setRenaming(""); action(); setOpenMobile(false); };

  return (
    <Sidebar>
      <SidebarHeader className="gap-3 p-4">
        <div className="flex items-center gap-2 font-semibold"><Cloud className="size-5" aria-hidden /> CMC Telecom Cloud</div>
        <Button onClick={closeAfter(onNew)}><Plus aria-hidden /> Cuộc trò chuyện mới</Button>
        <Button variant="outline" onClick={closeAfter(onLead)}><CalendarDays aria-hidden /> Liên hệ / Đặt lịch tư vấn</Button>
      </SidebarHeader>
      <SidebarContent>
        <Collapsible defaultOpen asChild>
          <SidebarGroup>
            <CollapsibleTrigger className="group flex items-center justify-between rounded-md px-2 py-1 text-sm font-medium">
              Gần đây <ChevronDown className="size-4 transition-transform group-data-[state=closed]:-rotate-90" aria-hidden />
            </CollapsibleTrigger>
            <CollapsibleContent>
              <SidebarMenu>
                {conversations.toSorted((a, b) => b.updatedAt - a.updatedAt).map((c) => (
                  <SidebarMenuItem key={c.id}>
                    {renaming === c.id ? (
                      <form className="space-y-2 p-1" onKeyDown={(e) => { if (e.key === "Escape") setRenaming(""); }}
                        onSubmit={(e) => {
                          e.preventDefault();
                          onRename(c.id, String(new FormData(e.currentTarget).get("name")));
                          setRenaming("");
                        }}>
                        <Input name="name" aria-label="Tên cuộc trò chuyện" defaultValue={c.title} maxLength={80} autoFocus />
                        <div className="flex gap-2">
                          <Button size="sm" type="submit">Lưu</Button>
                          <Button size="sm" type="button" variant="ghost" onClick={() => setRenaming("")}>Hủy</Button>
                        </div>
                      </form>
                    ) : (
                      <>
                        <SidebarMenuButton isActive={c.id === activeId} title={c.title} onClick={closeAfter(() => onSelect(c.id))}>
                          <span>{c.title}</span>
                        </SidebarMenuButton>
                        <SidebarMenuAction aria-label={`Đổi tên: ${c.title}`} title="Đổi tên" onClick={() => setRenaming(c.id)}>
                          <Pencil aria-hidden />
                        </SidebarMenuAction>
                      </>
                    )}
                  </SidebarMenuItem>
                ))}
              </SidebarMenu>
            </CollapsibleContent>
          </SidebarGroup>
        </Collapsible>
      </SidebarContent>
    </Sidebar>
  );
}
