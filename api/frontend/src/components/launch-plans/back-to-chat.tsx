"use client";

/**
 * Takes the person back to the chat that sent them here.
 *
 * The approval page opens in its own tab, from ChatGPT, Claude or a terminal.
 * After approving, people were left on it with no way back and lost track of
 * the chat tab. A tab a chat app opened can close itself; one that can't (the
 * person typed the address, or the browser keeps it) says where to go instead.
 */
import { useState } from "react";
import { MessageSquare } from "lucide-react";
import { useLocale } from "@/lib/locale";

export function BackToChat({ label }: { label?: string }) {
  const { t } = useLocale();
  const [stayed, setStayed] = useState(false);
  return (
    <div className="flex flex-col items-center gap-2">
      <button
        type="button"
        data-testid="back-to-chat"
        onClick={() => {
          window.close();
          // Still here: the browser didn't let this tab close itself.
          window.setTimeout(() => setStayed(true), 400);
        }}
        className="inline-flex h-11 w-full items-center justify-center gap-2 rounded-md border border-border px-4 text-sm font-medium text-text-primary hover:bg-surface-hover focus-visible:outline focus-visible:outline-2 focus-visible:outline-accent-cyan"
      >
        <MessageSquare className="h-4 w-4" aria-hidden />
        {label ?? t("dash.launch_plan.close_tab")}
      </button>
      {stayed && (
        <p role="status" className="text-sm text-text-secondary">
          {t("dash.launch_plan.close_tab_hint")}
        </p>
      )}
    </div>
  );
}
