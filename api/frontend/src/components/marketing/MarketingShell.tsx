"use client";

import dynamic from "next/dynamic";
import { usePathname } from "next/navigation";
import { Navbar } from "@/components/marketing/navbar";
import { MarketingChatWidget } from "@/components/marketing/MarketingChatWidget";
import { MarketingMotion } from "@/components/marketing/motion";
import { useTheme } from "@/lib/theme";

const Footer = dynamic(
  () => import("@/components/marketing/footer").then((mod) => mod.Footer),
  { loading: () => <div className="min-h-[12rem]" aria-hidden /> },
);

const NO_CHAT_PATHS = new Set(["/privacy", "/terms"]);

/**
 * The AI chat belongs to the marketing pages. Legal pages and people's public
 * profiles (`/@handle`, served from `/u/handle`) have none (owner, 2026-12-09).
 */
export function marketingChatShown(pathname: string | null): boolean {
  if (!pathname) return true;
  if (NO_CHAT_PATHS.has(pathname)) return false;
  return !(pathname.startsWith("/@") || pathname.startsWith("/%40") || pathname.startsWith("/u/"));
}

export function MarketingShell({ children }: { children: React.ReactNode }) {
  const pathname = usePathname();
  const { theme } = useTheme();
  const showChat = marketingChatShown(pathname);

  return (
    <MarketingMotion>
      <div className="marketing-site" data-theme={theme}>
        <Navbar />
        <main className="min-h-screen">{children}</main>
        <Footer />
        {showChat ? <MarketingChatWidget /> : null}
      </div>
    </MarketingMotion>
  );
}
