"use client";

/**
 * A plan link opened in an account the plan isn't in.
 *
 * The owner opened an agent's approval link on their phone, signed in with
 * GitHub, and landed in their other account; the page said only that the link
 * didn't match, and getting to the right account meant finding Sign out in
 * Settings and starting again (2026-12-09). This says which account is signed
 * in and switches in one step, back to the same plan. It never says whose
 * account the plan is in: anyone can hold a link.
 */
import { useState } from "react";
import Link from "next/link";
import { ArrowLeft, Loader2, UserRoundCog } from "lucide-react";
import { Button } from "@/components/ui/button";
import { useAuth } from "@/lib/auth";
import { useLocale } from "@/lib/locale";

export function PlanInAnotherAccount({ planId }: { planId: string }) {
  const { t } = useLocale();
  const { user, logout } = useAuth();
  const [switching, setSwitching] = useState(false);
  const account = user?.email || user?.name || "";

  const switchAccount = async () => {
    setSwitching(true);
    await logout(`/dashboard/launch-plans/${encodeURIComponent(planId)}`);
  };

  return (
    <div data-testid="plan-other-account" className="rounded-2xl border border-border/70 p-6 sm:p-8">
      <UserRoundCog className="mb-3 h-7 w-7 text-accent-cyan" aria-hidden />
      <h1 className="text-xl font-semibold">{t("dash.launch_plan.other_account_title")}</h1>
      <p className="mt-2 text-sm text-text-secondary">
        {account
          ? t("dash.launch_plan.other_account_body", { account })
          : t("dash.launch_plan.other_account_body_unnamed")}
      </p>
      <p className="mt-2 text-xs text-text-muted">{t("dash.launch_plan.other_account_hint")}</p>
      <div className="mt-5 flex flex-col gap-3 sm:flex-row sm:items-center">
        <Button onClick={switchAccount} disabled={switching} className="h-11 gap-2">
          {switching ? <Loader2 className="h-4 w-4 animate-spin" aria-hidden /> : <UserRoundCog className="h-4 w-4" aria-hidden />}
          {t("dash.launch_plan.switch_account")}
        </Button>
        <Link
          href="/dashboard/mcp"
          className="inline-flex h-11 items-center justify-center rounded-md border border-border px-4 text-sm font-medium"
        >
          <ArrowLeft className="mr-2 h-4 w-4" aria-hidden />
          {t("dash.launch_plan.back_to_mcp")}
        </Link>
      </div>
    </div>
  );
}
