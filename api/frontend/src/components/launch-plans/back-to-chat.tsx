"use client";

/**
 * Takes the person back to the chat that sent them here.
 *
 * The approval page opens in its own tab, from ChatGPT, Claude or a terminal.
 * After approving, people were left on it with no way back and lost track of
 * the chat tab. A tab a chat app opened can close itself; one that can't (the
 * person typed the address, or the browser keeps it) says where to go instead.
 *
 * A phone is different: a page there can't close itself or switch apps, so
 * the button did nothing (owner, 2026-12-09). On a phone, unless a script of
 * the chat's own opened this page, it says how to get back instead.
 */
import { useState, useSyncExternalStore } from "react";
import { MessageSquare } from "lucide-react";
import { useLocale } from "@/lib/locale";

type Phone = "ios" | "android" | null;

/** Which phone this is, if any. iPadOS reports itself as a Mac with touch. */
export function phoneOf(userAgent: string, maxTouchPoints = 0): Phone {
  if (/iPhone|iPad|iPod/i.test(userAgent)) return "ios";
  if (/Macintosh/i.test(userAgent) && maxTouchPoints > 1) return "ios";
  if (/Android/i.test(userAgent)) return "android";
  return null;
}

const neverChanges = () => () => {};

/** This browser's phone, unless a chat's own script opened the tab (that tab can close). */
function thisPhone(): Phone {
  if (window.opener) return null;
  return phoneOf(navigator.userAgent, navigator.maxTouchPoints || 0);
}

export function BackToChat({ label }: { label?: string }) {
  const { t } = useLocale();
  const [stayed, setStayed] = useState(false);
  // The server render has no navigator, so it shows the button.
  const phone = useSyncExternalStore(neverChanges, thisPhone, () => null);

  if (phone) {
    return (
      <p
        data-testid="back-to-chat-phone"
        className="flex items-start justify-center gap-2 text-sm text-text-secondary"
      >
        <MessageSquare className="mt-0.5 h-4 w-4 shrink-0" aria-hidden />
        <span>{t(phone === "ios" ? "dash.launch_plan.back_to_chat_ios" : "dash.launch_plan.back_to_chat_android")}</span>
      </p>
    );
  }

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
