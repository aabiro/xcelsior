"use client";

import { useEffect, useState } from "react";
import { CheckCircle, CircleAlert, Loader2 } from "lucide-react";
import { checkUsername, type UsernameCheck, type UsernameReason } from "@/lib/api";
import { useLocale } from "@/lib/locale";
import { cn } from "@/lib/utils";

/** Where a public profile lives: `xcelsior.ca/@handle`. */
export const PROFILE_HOST = "xcelsior.ca";

/** Typing pauses this long before the handle is checked. */
const CHECK_DELAY_MS = 350;

export type UsernameCheckState =
  | { status: "idle" }
  | { status: "checking" }
  | { status: "available"; result: UsernameCheck }
  | { status: "unavailable"; result: UsernameCheck }
  | { status: "error" };

type Answer = { value: string; result?: UsernameCheck; failed?: boolean };

/**
 * The server's verdict on a handle as it is typed: debounced, and only the
 * answer for the text now in the field counts. The rules are the server's
 * (`core/usernames.py`); nothing here repeats them.
 */
export function useUsernameCheck(raw: string, { enabled = true }: { enabled?: boolean } = {}): UsernameCheckState {
  const value = raw.trim();
  const [answer, setAnswer] = useState<Answer | null>(null);

  useEffect(() => {
    if (!enabled || !value) return;
    const controller = new AbortController();
    const timer = setTimeout(() => {
      checkUsername(value, { signal: controller.signal })
        .then((result) => setAnswer({ value, result }))
        .catch(() => {
          if (!controller.signal.aborted) setAnswer({ value, failed: true });
        });
    }, CHECK_DELAY_MS);
    return () => {
      clearTimeout(timer);
      controller.abort();
    };
  }, [value, enabled]);

  if (!enabled || !value) return { status: "idle" };
  if (!answer || answer.value !== value) return { status: "checking" };
  if (answer.failed || !answer.result) return { status: "error" };
  return answer.result.available
    ? { status: "available", result: answer.result }
    : { status: "unavailable", result: answer.result };
}

/** The translated sentence for a refusal reason. */
export function useUsernameReasonText() {
  const { t } = useLocale();
  return (reason: UsernameReason | null): string => {
    switch (reason) {
      case "length":
        return t("auth.username.reason_length");
      case "characters":
        return t("auth.username.reason_characters");
      case "reserved":
        return t("auth.username.reason_reserved");
      case "taken":
        return t("auth.username.reason_taken");
      case "cooldown":
        return t("auth.username.reason_cooldown");
      default:
        return t("auth.username.check_failed");
    }
  };
}

/**
 * What the check said, under the field: available with the profile address,
 * or why not with free alternatives to click.
 */
export function UsernameHint({
  state,
  onPick,
  id,
  className,
}: {
  state: UsernameCheckState;
  onPick: (handle: string) => void;
  id?: string;
  className?: string;
}) {
  const { t } = useLocale();
  const reasonText = useUsernameReasonText();
  if (state.status === "idle") return null;
  return (
    <div id={id} aria-live="polite" data-state={state.status} className={cn("space-y-2 text-xs", className)}>
      {state.status === "checking" ? (
        <p className="flex items-center gap-1.5 text-text-muted">
          <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden />
          {t("auth.username.checking")}
        </p>
      ) : null}
      {state.status === "available" ? (
        <p className="flex flex-wrap items-center gap-1.5 text-emerald">
          <CheckCircle className="h-3.5 w-3.5 shrink-0" aria-hidden />
          <span>{t("auth.username.available")}</span>
          <span className="text-text-muted">
            {t("auth.username.preview", { url: `${PROFILE_HOST}/@${state.result.canonical}` })}
          </span>
        </p>
      ) : null}
      {state.status === "unavailable" ? (
        <>
          <p className="flex items-start gap-1.5 text-accent-red">
            <CircleAlert className="mt-px h-3.5 w-3.5 shrink-0" aria-hidden />
            <span>{reasonText(state.result.reason)}</span>
          </p>
          {state.result.suggestions.length ? (
            <div className="flex flex-wrap items-center gap-2">
              <span className="text-text-muted">{t("auth.username.suggestions")}</span>
              {state.result.suggestions.map((suggestion) => (
                <button
                  key={suggestion}
                  type="button"
                  onClick={() => onPick(suggestion)}
                  className="rounded-full border border-border px-2.5 py-1 font-medium text-accent-cyan transition-colors hover:border-accent-cyan/40 hover:bg-accent-cyan/10"
                >
                  @{suggestion}
                </button>
              ))}
            </div>
          ) : null}
        </>
      ) : null}
      {state.status === "error" ? (
        <p className="flex items-center gap-1.5 text-text-muted">
          <CircleAlert className="h-3.5 w-3.5 shrink-0" aria-hidden />
          {t("auth.username.check_failed")}
        </p>
      ) : null}
    </div>
  );
}
