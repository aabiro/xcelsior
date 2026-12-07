"use client";

/**
 * "2 approvals waiting", linking to the list of plans, where agents are set up.
 *
 * Shown only when something is waiting: an empty or failed read says nothing,
 * because the MCP page is about connecting an agent, not about this count.
 */
import { useEffect, useState } from "react";
import Link from "next/link";
import { ArrowRight, ShieldCheck } from "lucide-react";
import { fetchLaunchPlans, PENDING_PLANS_LIMIT } from "@/lib/api";
import { useLocale } from "@/lib/locale";
import { cn } from "@/lib/utils";

export function PendingApprovalsLink({ className }: { className?: string }) {
  const { t } = useLocale();
  const [count, setCount] = useState(0);

  useEffect(() => {
    let cancelled = false;
    fetchLaunchPlans("pending", PENDING_PLANS_LIMIT)
      .then((list) => {
        if (!cancelled) setCount(list.plans.length);
      })
      .catch(() => {
        // Nothing to say: the list page reports its own errors.
      });
    return () => {
      cancelled = true;
    };
  }, []);

  if (count === 0) return null;
  const label =
    count === 1
      ? t("dash.launch_plans.waiting_one")
      : t("dash.launch_plans.waiting_other", {
          count: count >= PENDING_PLANS_LIMIT ? `${PENDING_PLANS_LIMIT}+` : count,
        });

  return (
    <Link
      href="/dashboard/launch-plans"
      data-testid="pending-approvals-link"
      className={cn(
        "inline-flex items-center gap-2 rounded-full border border-amber-500/40 bg-amber-500/10 px-3 py-1 text-sm font-medium text-amber-300 transition-colors hover:border-amber-400/70",
        className,
      )}
    >
      <ShieldCheck className="h-4 w-4" aria-hidden />
      {label}
      <ArrowRight className="h-3.5 w-3.5" aria-hidden />
    </Link>
  );
}
