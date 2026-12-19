"use client";

/**
 * When a machine has a problem the host can fix from the site, or ask about,
 * Xcel AI says so without taking over the page: the sparkle button bounces,
 * flashes red and keeps a red dot, and a word bubble ("GPU offline") points
 * at it from anywhere in the dashboard. The chat opens only when the host
 * clicks the button or the bubble, with the question already typed in.
 * Closing the bubble hides it for that problem on that machine until the
 * problem clears and comes back.
 */
import { useCallback, useEffect, useState } from "react";
import { usePathname, useRouter } from "next/navigation";
import { CircleAlert, X } from "lucide-react";
import { useAuth } from "@/lib/auth";
import { useLocale } from "@/lib/locale";
import { hostingEnabled } from "@/lib/hosting";
import { AI_PREFILL_EVENT, openAiWithPrompt, setAiPrefill } from "@/lib/ai-prefill";
import { alertKey, assistantAlertShown, dismissAlert, pruneDismissed } from "@/lib/host-panel";
import { AiSparkIcon } from "@/components/ui/ai-spark-icon";
import { cn } from "@/lib/utils";
import { useHostSummary } from "./use-host-summary";
import "./assistant-alert.css";

function storage(): Storage | null {
  try {
    return typeof window === "undefined" ? null : window.localStorage;
  } catch {
    return null;
  }
}

export interface AssistantAlertState {
  /** The alert is on: flash the button, show the bubble. */
  active: boolean;
  /** Changes with the problem, so the bounce and flash play again for a new one. */
  key: string | null;
  bubble: string;
  /** Open the chat with the question typed in (from a click). */
  open: () => void;
  dismiss: () => void;
}

export function useAssistantAlert({ panelOpen }: { panelOpen: boolean }): AssistantAlertState {
  const { user } = useAuth();
  const { displayLocale } = useLocale();
  const pathname = usePathname();
  const router = useRouter();
  const enabled = hostingEnabled(user);
  const { summary } = useHostSummary({ enabled, locale: displayLocale });
  const key = alertKey(summary?.worst);
  // Closing the bubble re-renders; the dismissal itself lives in storage.
  const [, setVersion] = useState(0);
  // A problem that is gone forgets its dismissal, so it can alert again.
  useEffect(() => {
    const store = storage();
    if (store && summary) pruneDismissed(store, key);
  }, [summary, key]);
  // The summary is null until the first poll (and on the server), so this
  // reads storage only in the browser.
  const active = summary ? assistantAlertShown(summary, storage()) : false;

  const dismiss = useCallback(() => {
    const store = storage();
    if (store) dismissAlert(store, key);
    setVersion((v) => v + 1);
  }, [key]);

  const open = useCallback(() => {
    const prompt = summary?.assistant?.prompt;
    if (prompt) {
      if (pathname === "/dashboard/ai") {
        setAiPrefill(prompt);
        window.dispatchEvent(new CustomEvent(AI_PREFILL_EVENT));
      } else if (window.matchMedia?.("(min-width: 768px)").matches === false) {
        // A phone has no side panel: the full-page chat takes the question.
        setAiPrefill(prompt);
        router.push("/dashboard/ai");
      } else {
        openAiWithPrompt(prompt);
      }
    }
    dismiss();
  }, [summary, pathname, router, dismiss]);

  return {
    active: active && !panelOpen,
    key,
    bubble: summary?.assistant?.bubble || summary?.worst?.short || "",
    open,
    dismiss,
  };
}

/** The bounce, the red flash and the red dot, inside the sparkle button. */
export function AssistantAlertMarks({ alert }: { alert: AssistantAlertState }) {
  if (!alert.active) return null;
  return (
    <>
      <span key={`${alert.key}-flash`} className="hpx-ai-flash" aria-hidden />
      <span className="hpx-ai-badge" aria-hidden />
    </>
  );
}

/** The sparkle icon, bouncing when a new alert arrives. */
export function AssistantSparkIcon({ alert, className }: { alert: AssistantAlertState; className?: string }) {
  if (!alert.active) return <AiSparkIcon className={className} />;
  return (
    <span key={`${alert.key}-bounce`} className="hpx-ai-bounce">
      <AiSparkIcon className={className} />
    </span>
  );
}

/** The word bubble beside the sparkle button (desktop) or under the top bar (phone). */
export function AssistantBubble({ alert, mobile = false }: { alert: AssistantAlertState; mobile?: boolean }) {
  const { t } = useLocale();
  if (!alert.active || !alert.bubble) return null;
  return (
    <div
      key={alert.key}
      className={cn(
        "hpx-ai-bubble z-40 flex items-center gap-1 rounded-xl border border-accent-red/45 bg-[var(--popover-solid,#0b1220)] py-1 pl-2.5 pr-1 text-sm shadow-lg",
        mobile ? "hpx-ai-bubble-mobile fixed right-3 top-16 md:hidden" : "absolute bottom-5 right-full mr-3 whitespace-nowrap",
      )}
      data-testid="assistant-bubble"
    >
      <button
        type="button"
        onClick={alert.open}
        className="flex items-center gap-1.5 font-medium text-accent-red"
        aria-label={t("dash.hostpanel.bubble_open", { problem: alert.bubble })}
      >
        <CircleAlert className="h-4 w-4 shrink-0" aria-hidden />
        <span>{alert.bubble}</span>
        <span className="font-normal text-text-secondary">{t("dash.hostpanel.bubble_ask")}</span>
      </button>
      <button
        type="button"
        onClick={alert.dismiss}
        className="rounded-md p-1 text-text-muted hover:bg-surface-hover hover:text-text-primary"
        aria-label={t("dash.hostpanel.bubble_dismiss")}
      >
        <X className="h-3.5 w-3.5" aria-hidden />
      </button>
    </div>
  );
}
