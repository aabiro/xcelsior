"use client";

import { useState, useSyncExternalStore } from "react";
import { AtSign, X } from "lucide-react";
import { toast } from "sonner";
import { useAuth } from "@/lib/auth";
import { useLocale } from "@/lib/locale";
import { UsernameClaimForm } from "@/components/profile/UsernameClaimForm";

const DISMISS_EVENT = "xcelsior:claim-handle-dismissed";

function dismissKey(userId: string) {
  return `xcelsior.claim-handle.dismissed.${userId}`;
}

function readDismissed(key: string): boolean {
  try {
    return window.localStorage.getItem(key) === "1";
  } catch {
    return false;
  }
}

function subscribe(onChange: () => void) {
  window.addEventListener("storage", onChange);
  window.addEventListener(DISMISS_EVENT, onChange);
  return () => {
    window.removeEventListener("storage", onChange);
    window.removeEventListener(DISMISS_EVENT, onChange);
  };
}

/**
 * Asks an account that has no handle yet to claim one, in place.
 *
 * Renders nothing once the account has a handle, or after "Not now" (kept per
 * account in this browser; storage that refuses still hides it for the visit).
 * The server render shows nothing, so a dismissed card never flashes.
 */
export default function ClaimHandleCard() {
  const { user, refreshUser } = useAuth();
  const { t } = useLocale();
  const key = dismissKey(user?.user_id ?? "");
  const stored = useSyncExternalStore(
    subscribe,
    () => readDismissed(key),
    () => true,
  );
  const [hiddenNow, setHiddenNow] = useState(false);

  if (!user || user.username || stored || hiddenNow) return null;

  function dismiss() {
    setHiddenNow(true);
    try {
      window.localStorage.setItem(key, "1");
      window.dispatchEvent(new Event(DISMISS_EVENT));
    } catch {
      /* private window or blocked storage: hidden for this visit only */
    }
  }

  return (
    <section
      aria-labelledby="claim-handle-title"
      className="relative rounded-2xl border border-accent-cyan/25 bg-accent-cyan/5 p-5"
    >
      <button
        type="button"
        onClick={dismiss}
        aria-label={t("auth.username.dismiss")}
        title={t("auth.username.dismiss")}
        className="absolute right-3 top-3 flex h-8 w-8 items-center justify-center rounded-lg text-text-muted transition-colors hover:bg-surface-hover hover:text-text-primary"
      >
        <X className="h-4 w-4" aria-hidden />
      </button>
      <div className="flex items-start gap-3 pr-8">
        <span className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg border border-accent-cyan/30 bg-accent-cyan/10 text-accent-cyan">
          <AtSign className="h-4 w-4" aria-hidden />
        </span>
        <div className="min-w-0">
          <h2 id="claim-handle-title" className="text-sm font-semibold text-text-primary">
            {t("auth.username.claim_title")}
          </h2>
          <p className="mt-1 text-sm leading-relaxed text-text-secondary">{t("auth.username.claim_desc")}</p>
        </div>
      </div>
      <div className="mt-4">
        <UsernameClaimForm
          inputId="claim-handle-username"
          initial={user.username_suggestion ?? ""}
          submitLabel={t("auth.username.claim_button")}
          busyLabel={t("auth.username.claiming")}
          onClaimed={async (handle) => {
            toast.success(t("auth.username.claimed", { handle }));
            await refreshUser();
          }}
        />
      </div>
    </section>
  );
}
