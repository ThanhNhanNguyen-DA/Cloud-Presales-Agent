"use client";

import { useState } from "react";
import { errorText, OFFLINE, post } from "@/lib/api";
import { leadPayload, parseTime, type LeadKind } from "@/lib/lead";
import type { Prefill } from "@/lib/types";
import { Button } from "@/components/ui/button";
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Textarea } from "@/components/ui/textarea";
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group";

const APP_TYPES = ["java", "nodejs", "php", "python"];
const STORAGE_CLASSES = ["Standard", "Cool", "Archive"];

type Props = { open: boolean; prefill?: Prefill; sessionId: string; onOpenChange: (open: boolean) => void };

/** Remounted (new key) each time it is opened, so every opening starts from `prefill`. */
export function LeadDialog({ open, prefill = {}, sessionId, onOpenChange }: Props) {
  const [kind, setKind] = useState<LeadKind>(prefill.kind === "config" ? "config" : "contact");
  const [sending, setSending] = useState(false);
  const [error, setError] = useState("");
  const [done, setDone] = useState<{ sizing?: unknown }>();
  const slot = parseTime(prefill.preferred_time as string | undefined);
  const today = new Date().toLocaleDateString("sv"); // local YYYY-MM-DD

  async function submit(e: React.SubmitEvent<HTMLFormElement>) {
    e.preventDefault();
    const values = Object.fromEntries(new FormData(e.currentTarget)) as Record<string, string>;
    if (!values.name.trim() || !(values.email.trim() || values.phone.trim())) {
      setError("Vui lòng nhập họ tên và email hoặc số điện thoại.");
      return;
    }
    setSending(true);
    setError("");
    try {
      const resp = await post("leads", leadPayload(kind, values, sessionId));
      if (resp.ok) setDone(await resp.json());
      else setError(resp.status === 422 ? "Chưa gửi được yêu cầu: kiểm tra lại các trường." : errorText(resp));
    } catch {
      setError(OFFLINE);
    }
    setSending(false);
  }

  const field = (name: string, label: string, props: React.ComponentProps<typeof Input> = {}) => (
    <div className="space-y-1.5">
      <Label htmlFor={`lead-${name}`}>{label}</Label>
      <Input id={`lead-${name}`} name={name} defaultValue={prefill[name] ?? ""} {...props} />
    </div>
  );
  const number = (name: string, label: string, step: number | "any" = "any") =>
    field(name, label, { type: "number", min: 0, step });
  const select = (name: string, label: string, options: string[], fallback?: string) => (
    <div className="space-y-1.5">
      <Label htmlFor={`lead-${name}`}>{label}</Label>
      <Select name={name} defaultValue={options.find((o) => o === prefill[name]) ?? fallback}>
        <SelectTrigger id={`lead-${name}`} className="w-full"><SelectValue placeholder="Chọn" /></SelectTrigger>
        <SelectContent>{options.map((o) => <SelectItem key={o} value={o}>{o}</SelectItem>)}</SelectContent>
      </Select>
    </div>
  );

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="max-h-[90dvh] overflow-y-auto sm:max-w-2xl">
        <DialogHeader>
          <DialogTitle>Gửi yêu cầu tư vấn</DialogTitle>
          <DialogDescription>Cần họ tên, kèm email hoặc số điện thoại.</DialogDescription>
        </DialogHeader>
        {done ? (
          <div className="space-y-3" role="status">
            <p>Đã gửi yêu cầu. Nhóm dịch vụ Cloud của CMC Telecom sẽ liên hệ với anh/chị.</p>
            {!!done.sizing && (
              <>
                <p><strong>Ước tính sơ bộ theo nhu cầu của anh/chị</strong> (cần Presales xác nhận trước khi báo giá):</p>
                <pre className="overflow-x-auto rounded-lg bg-muted p-3 text-xs">{JSON.stringify(done.sizing, null, 2)}</pre>
              </>
            )}
          </div>
        ) : (
          <form className="space-y-4" onSubmit={submit}>
            <ToggleGroup type="single" variant="outline" aria-label="Loại yêu cầu" value={kind}
              onValueChange={(v) => { if (v) setKind(v as LeadKind); }}>
              <ToggleGroupItem value="contact">Liên hệ / Đặt lịch tư vấn</ToggleGroupItem>
              <ToggleGroupItem value="config">Nhu cầu cấu hình</ToggleGroupItem>
            </ToggleGroup>
            <div className="grid gap-4 sm:grid-cols-2">
              {field("name", "Họ tên *", { required: true, maxLength: 200 })}
              {field("company", "Công ty", { maxLength: 200 })}
              {field("email", "Email", { type: "email", maxLength: 254 })}
              {field("phone", "Số điện thoại", { type: "tel", maxLength: 20 })}
              {kind === "contact" ? (
                <>
                  {field("day", "Ngày hẹn tư vấn", { type: "date", min: today, defaultValue: slot.day })}
                  {field("at", "Giờ hẹn", { type: "time", defaultValue: slot.at || "09:00" })}
                </>
              ) : (
                <>
                  {select("app_type", "Nền tảng ứng dụng", APP_TYPES)}
                  {number("ccu", "Số người dùng đồng thời", 1)}
                  {number("data_volume_gb", "Dữ liệu cần sao lưu (GB)")}
                  {number("bandwidth_mbps", "Băng thông (Mbps)")}
                  {select("storage_class", "Lớp lưu trữ", STORAGE_CLASSES, "Standard")}
                  {number("db_size_gb", "Database hiện tại (GB)")}
                  {number("monthly_growth_rate_percent", "Tăng trưởng DB (%/tháng)")}
                  {number("months", "Dự phóng (tháng)", 1)}
                  {number("required_iops", "IOPS cần", 1)}
                  {field("budget", "Ngân sách dự kiến", { maxLength: 200 })}
                </>
              )}
            </div>
            <div className="space-y-1.5">
              <Label htmlFor="lead-note">Ghi chú</Label>
              <Textarea id="lead-note" name="note" maxLength={2000} defaultValue={prefill.note ?? ""} />
            </div>
            {error && <p role="alert" className="text-sm text-destructive">{error}</p>}
            <Button type="submit" disabled={sending}>{sending ? "Đang gửi…" : "Gửi yêu cầu"}</Button>
          </form>
        )}
      </DialogContent>
    </Dialog>
  );
}
