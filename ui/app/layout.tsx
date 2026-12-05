import type { Metadata } from "next";
import { BRAND_OWNER } from "@/lib/brand";
import { TooltipProvider } from "@/components/ui/tooltip";
import "./globals.css";

export const metadata: Metadata = { title: "Tư vấn Cloud - CMC Telecom", description: BRAND_OWNER };

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="vi">
      <body>
        <TooltipProvider>{children}</TooltipProvider>
      </body>
    </html>
  );
}
