"use client";

/**
 * Which account is about to answer an agent, and a way to change it first.
 *
 * An approval link opens in whatever account the browser is signed in to. The
 * owner approved from their phone, where GitHub sign-in had picked their other
 * account (2026-12-10). This line sits above Approve, says who is signed in,
 * and switches account in one step, back to the same page.
 */
import { useState } from "react";
import { Loader2, UserRound, UserRoundCog } from "lucide-react";
import { useAuth } from "@/lib/auth";
import { useLocale } from "@/lib/locale";

export function ApprovingAs({ returnTo }: { returnTo: string }) {
  const { t } = useLocale();
  const { user, logout } = useAuth();
  const [switching, setSwitching] = useState(false);
  const account = user?.email || user?.name || "";
  if (!account) return null;

  const switchAccount = async () => {
    setSwitching(true);
    await logout(returnTo);
  };

  return (
    <div
      data-testid="approving-as"
      className="flex flex-wrap items-center justify-between gap-x-4 gap-y-2 rounded-xl border border-border/60 bg-surface/40 px-4 py-2.5 text-sm"
    >
      <span className="flex min-w-0 items-center gap-2 text-text-secondary">
        <UserRound className="h-4 w-4 shrink-0 text-text-muted" aria-hidden />
        <span className="min-w-0 truncate">
          {t("dash.approval.signed_in_as")} <strong className="font-medium text-text-primary">{account}</strong>
        </span>
      </span>
      <button
        type="button"
        onClick={() => void switchAccount()}
        disabled={switching}
        data-testid="approving-as-switch"
        className="inline-flex items-center gap-1.5 font-medium text-accent-cyan hover:underline disabled:opacity-60"
      >
        {switching ? <Loader2 className="h-4 w-4 animate-spin" aria-hidden /> : <UserRoundCog className="h-4 w-4" aria-hidden />}
        {t("dash.launch_plan.switch_account")}
      </button>
    </div>
  );
}
