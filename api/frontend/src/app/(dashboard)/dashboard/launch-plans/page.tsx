"use client";

/**
 * Every plan waiting for this person's approval, and the ones decided lately.
 *
 * This page used to say "a launch plan does not have a list": the only way to
 * a plan was the link an agent put in its chat. A plan that needed the owner
 * expired before the owner knew it existed. Each row now says what the plan
 * launches or raises, how much it may spend, when it expires, and opens the
 * plan's own page, where the approval happens.
 */
import { useCallback, useEffect, useState } from "react";
import Link from "next/link";
import {
  ArrowLeft,
  ArrowRight,
  CirclePlus,
  Clock3,
  Layers,
  Loader2,
  RefreshCw,
  Server,
  ShieldCheck,
  Workflow,
  type LucideIcon,
} from "lucide-react";
import { Button } from "@/components/ui/button";
import { fetchLaunchPlans, PENDING_PLANS_LIMIT, type LaunchPlanListRow } from "@/lib/api";
import {
  formatPlanMicros,
  planRunway,
  positiveMicros,
  relativeTime,
} from "@/features/launch-plans/plan-money";
import { useLocale, type Locale } from "@/lib/locale";

/** Recent plans read to find the decided ones, and how many of those are shown. */
const RECENT_READ = 30;
const RECENT_SHOWN = 10;

type Translate = (key: string, vars?: Record<string, string | number>) => string;

const KINDS: Record<string, { key: string; icon: LucideIcon }> = {
  create_instance: { key: "dash.launch_plans.kind_launch", icon: Server },
  extend_spend_cap: { key: "dash.launch_plans.kind_budget", icon: CirclePlus },
  create_image_sweep: { key: "dash.launch_plans.kind_sweep", icon: Layers },
  run_pipeline: { key: "dash.launch_plans.kind_pipeline", icon: Workflow },
};
const OTHER_KIND = { key: "dash.launch_plans.kind_other", icon: ShieldCheck };

const DECIDED_STATUS: Record<string, string> = {
  approved: "dash.launch_plans.status_approved",
  executing: "dash.launch_plans.status_executing",
  succeeded: "dash.launch_plans.status_succeeded",
  revoked: "dash.launch_plans.status_revoked",
  expired: "dash.launch_plans.status_expired",
  failed_retryable: "dash.launch_plans.status_failed",
  failed_terminal: "dash.launch_plans.status_failed",
};

function isDecided(row: LaunchPlanListRow): boolean {
  return !row.needs_person && (row.expired || !["quoted", "awaiting_approval"].includes(row.status));
}

/** What the plan may spend, said the way its own page says it. */
function amountLine(row: LaunchPlanListRow, locale: Locale, t: Translate): string {
  const money = (micros: number) => formatPlanMicros(micros, locale);
  switch (row.action_type) {
    case "create_instance": {
      const cap = positiveMicros(row.spend_cap?.max_spend_micros);
      if (!cap) return t("dash.launch_plans.no_limit", { rate: money(row.estimate_micros) });
      const limit = t("dash.launch_plans.limit", { amount: money(cap) });
      const runway = planRunway(row.spend_cap, locale);
      return runway ? `${limit} · ${t("dash.launch_plan.spend_limit_runway", runway)}` : limit;
    }
    case "extend_spend_cap":
      return t("dash.launch_plans.adds", { amount: money(row.estimate_micros) });
    case "create_image_sweep": {
      const cap = positiveMicros(row.spend_cap?.max_spend_micros);
      const total = positiveMicros(row.spend_cap?.total_max_spend_micros);
      if (!cap || !total) return t("dash.launch_plans.first_hour", { amount: money(row.estimate_micros) });
      return t("dash.launch_plans.sweep_limit", {
        amount: money(cap),
        members: String(row.spend_cap?.members ?? 1),
        total: money(total),
      });
    }
    case "run_pipeline":
      return t("dash.launch_plans.up_to", { amount: money(row.estimate_micros) });
    default:
      return t("dash.launch_plans.estimate", { amount: money(row.estimate_micros) });
  }
}

function PlanRow({ row, decided }: { row: LaunchPlanListRow; decided: boolean }) {
  const { locale, t } = useLocale();
  const kind = KINDS[row.action_type] ?? OTHER_KIND;
  const Icon = kind.icon;
  const when = decided
    ? relativeTime(row.decided_at ?? row.expires_at, locale)
    : t("dash.launch_plans.expires", { when: relativeTime(row.expires_at, locale) });
  const statusKey = decided ? DECIDED_STATUS[row.expired ? "expired" : row.status] : undefined;

  return (
    <li data-testid={decided ? "decided-plan" : "pending-plan"}>
      <Link
        href={row.approval_url}
        className="flex items-center gap-4 rounded-xl border border-border/60 bg-surface/40 p-4 transition-colors hover:border-accent-cyan/50"
      >
        <Icon
          className={decided ? "h-5 w-5 shrink-0 text-text-muted" : "h-5 w-5 shrink-0 text-accent-cyan"}
          aria-hidden
        />
        <div className="min-w-0 flex-1">
          <p className="text-xs uppercase tracking-wide text-text-muted">{t(kind.key)}</p>
          <p className="truncate font-medium">{row.display_name}</p>
          <p className="text-sm text-text-secondary">{amountLine(row, locale, t)}</p>
          <p className="mt-1 flex items-center gap-1.5 text-xs text-text-muted">
            <Clock3 className="h-3.5 w-3.5" aria-hidden />
            {when}
          </p>
        </div>
        {decided ? (
          <span className="shrink-0 rounded-full border border-border px-2.5 py-0.5 text-xs">
            {statusKey ? t(statusKey) : row.status.replaceAll("_", " ")}
          </span>
        ) : (
          <span className="inline-flex shrink-0 items-center gap-1 text-sm font-medium text-accent-cyan">
            {t("dash.launch_plans.review")}
            <ArrowRight className="h-4 w-4" aria-hidden />
          </span>
        )}
      </Link>
    </li>
  );
}

export default function LaunchPlansIndexPage() {
  const { t } = useLocale();
  const [pending, setPending] = useState<LaunchPlanListRow[] | null>(null);
  const [decided, setDecided] = useState<LaunchPlanListRow[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  const load = useCallback(async () => {
    setLoading(true);
    setError("");
    try {
      const [waiting, recent] = await Promise.all([
        fetchLaunchPlans("pending", PENDING_PLANS_LIMIT),
        fetchLaunchPlans("all", RECENT_READ),
      ]);
      setPending(waiting.plans);
      setDecided(recent.plans.filter(isDecided).slice(0, RECENT_SHOWN));
    } catch (cause) {
      setError(cause instanceof Error && cause.message ? cause.message : t("dash.launch_plans.error"));
    } finally {
      setLoading(false);
    }
  }, [t]);

  useEffect(() => {
    void load();
  }, [load]);

  return (
    <div className="mx-auto max-w-3xl space-y-6 py-8">
      <Link
        href="/dashboard/mcp"
        className="inline-flex items-center text-sm text-text-muted hover:text-text-primary"
      >
        <ArrowLeft className="mr-2 h-4 w-4" aria-hidden /> {t("dash.launch_plans.back")}
      </Link>

      <div className="flex items-start justify-between gap-4">
        <div>
          <div className="mb-2 flex items-center gap-2 text-sm text-accent-cyan">
            <ShieldCheck className="h-4 w-4" aria-hidden /> {t("dash.launch_plans.eyebrow")}
          </div>
          <h1 className="text-2xl font-semibold">{t("dash.launch_plans.title")}</h1>
          <p className="mt-2 text-sm text-text-secondary">{t("dash.launch_plans.intro")}</p>
        </div>
        <Button variant="outline" onClick={() => void load()} disabled={loading} className="gap-2">
          {loading ? (
            <Loader2 className="h-4 w-4 animate-spin" aria-hidden />
          ) : (
            <RefreshCw className="h-4 w-4" aria-hidden />
          )}
          {t("dash.launch_plans.refresh")}
        </Button>
      </div>

      {error && (
        <p role="alert" className="rounded-lg border border-red-500/30 bg-red-500/5 p-3 text-sm text-red-300">
          {error}
        </p>
      )}

      <section aria-labelledby="plans-waiting" className="space-y-3">
        <h2 id="plans-waiting" className="text-sm font-semibold text-text-secondary">
          {t("dash.launch_plans.waiting_title")}
        </h2>
        {pending === null ? (
          loading && (
            <p className="flex items-center gap-2 text-sm text-text-muted">
              <Loader2 className="h-4 w-4 animate-spin" aria-hidden /> {t("dash.launch_plans.loading")}
            </p>
          )
        ) : pending.length === 0 ? (
          <div data-testid="no-pending-plans" className="rounded-xl border border-border/60 p-6 text-sm">
            <p className="font-medium">{t("dash.launch_plans.none_waiting")}</p>
            <p className="mt-1 text-text-secondary">{t("dash.launch_plans.none_waiting_hint")}</p>
          </div>
        ) : (
          <ul className="space-y-3">
            {pending.map((row) => (
              <PlanRow key={row.plan_id} row={row} decided={false} />
            ))}
          </ul>
        )}
      </section>

      {decided.length > 0 && (
        <section aria-labelledby="plans-decided" className="space-y-3">
          <h2 id="plans-decided" className="text-sm font-semibold text-text-secondary">
            {t("dash.launch_plans.recent_title")}
          </h2>
          <ul className="space-y-3">
            {decided.map((row) => (
              <PlanRow key={row.plan_id} row={row} decided />
            ))}
          </ul>
        </section>
      )}
    </div>
  );
}
