"use client";

import { useEffect, useState } from "react";
import { fetchHealth } from "@/lib/api";

export function HealthStatus() {
  const [health, setHealth] = useState<{ database?: string } | null>();
  useEffect(() => {
    const check = () => void fetchHealth().then(setHealth);
    check();
    const timer = setInterval(check, 15000);
    return () => clearInterval(timer);
  }, []);
  if (health === undefined) return null;

  const [tone, label, detail] = health === null
    ? ["text-red-600 dark:text-red-400", "Không kết nối được tới hệ thống", "Kiểm tra backend"]
    : health.database === "unreachable"
      ? ["text-amber-700 dark:text-amber-400", "Kho dữ liệu (Supabase) không truy cập được",
        "Các câu hỏi cần tra cứu tài liệu sẽ báo lỗi. Tính toán chi phí / cấu hình vẫn dùng được."]
      : ["text-green-700 dark:text-green-400", "Hệ thống sẵn sàng", ""];
  return (
    <div role="status" className={`max-w-sm text-sm ${tone}`}>
      <span className="flex items-center gap-2 font-medium"><span className="size-2 shrink-0 rounded-full bg-current" />{label}</span>
      {detail && <small className="text-muted-foreground">{detail}</small>}
    </div>
  );
}
