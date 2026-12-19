"use client";

/**
 * The account's hosting figures: hours rented, what they earned, uptime,
 * jobs, and when the tier pays out. Money arrives as integer micros and is
 * shown with the dashboard's one formatter.
 */
import Link from "next/link";
import { CalendarClock, Clock, Lightbulb, TrendingUp, Wallet } from "lucide-react";
import { useLocale } from "@/lib/locale";
import { formatMicros } from "@/lib/format-units";
import { payoutText } from "@/features/profile/text";
import type { HostAccount } from "@/lib/host-panel";

function num(value: number | null | undefined, locale: string, digits = 1): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return "—";
  return value.toLocaleString(locale === "fr" ? "fr-CA" : "en-CA", { maximumFractionDigits: digits });
}

export function AccountCard({ account }: { account: HostAccount | null }) {
  const { t, displayLocale } = useLocale();
  if (!account) return null;
  const tierName = account.tier ? (t(`profile.tier.${account.tier.key}`) !== `profile.tier.${account.tier.key}` ? t(`profile.tier.${account.tier.key}`) : account.tier.name) : null;
  const tiles = [
    {
      key: "hours",
      icon: Clock,
      label: t("dash.hostpanel.acct_hours"),
      value: account.hours_served != null ? t("dash.hostpanel.hours", { n: num(account.hours_served, displayLocale) }) : "—",
      sub: account.hours_served_7d != null ? t("dash.hostpanel.acct_7d", { v: t("dash.hostpanel.hours", { n: num(account.hours_served_7d, displayLocale) }) }) : "",
    },
    {
      key: "earned",
      icon: Wallet,
      label: t("dash.hostpanel.acct_earned"),
      value: formatMicros(account.earned_micros),
      sub: account.earned_7d_micros != null ? t("dash.hostpanel.acct_7d", { v: formatMicros(account.earned_7d_micros) }) : "",
    },
    {
      key: "uptime",
      icon: TrendingUp,
      label: t("dash.hostpanel.acct_uptime"),
      value: account.uptime_30d_pct != null ? `${num(account.uptime_30d_pct, displayLocale)}${displayLocale === "fr" ? " %" : "%"}` : "—",
      sub: account.jobs_run != null ? t("dash.hostpanel.acct_jobs", { n: num(account.jobs_run, displayLocale, 0) }) : "",
    },
    {
      key: "payout",
      icon: CalendarClock,
      label: t("dash.hostpanel.acct_payout"),
      value: account.tier ? payoutText(t, account.tier.payout_weekdays, displayLocale) : "—",
      sub: tierName ? t("dash.hostpanel.acct_tier", { tier: tierName }) : "",
    },
  ];
  return (
    <section className="space-y-3 rounded-2xl border border-border bg-surface p-5" aria-label={t("dash.hostpanel.acct_title")} data-testid="account-card">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h3 className="text-sm font-semibold">{t("dash.hostpanel.acct_title")}</h3>
        <Link href="/dashboard/earnings" className="text-xs font-medium text-accent-cyan hover:underline">
          {t("dash.hostpanel.acct_earnings_link")}
        </Link>
      </div>
      <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
        {tiles.map(({ key, icon: Icon, label, value, sub }) => (
          <div key={key} className="rounded-xl border border-border/70 bg-navy/30 p-3.5" data-tile={key}>
            <p className="flex items-center gap-1.5 text-xs text-text-muted">
              <Icon className="h-3.5 w-3.5" aria-hidden />
              {label}
            </p>
            <p className="mt-1 text-lg font-semibold">{value}</p>
            {sub ? <p className="text-xs text-text-muted">{sub}</p> : null}
          </div>
        ))}
      </div>
      {account.balance_micros != null ? (
        <p className="text-sm text-text-secondary">{t("dash.hostpanel.acct_balance", { v: formatMicros(account.balance_micros) })}</p>
      ) : null}
    </section>
  );
}

export function TipsCard({ tips }: { tips: string[] }) {
  const { t } = useLocale();
  if (!tips.length) return null;
  return (
    <section className="rounded-2xl border border-border bg-surface p-5" aria-label={t("dash.hostpanel.tips")}>
      <h3 className="mb-2 flex items-center gap-2 text-sm font-semibold">
        <Lightbulb className="h-4 w-4 text-accent-gold" aria-hidden />
        {t("dash.hostpanel.tips")}
      </h3>
      <ul className="list-disc space-y-1.5 pl-5 text-sm text-text-secondary">
        {tips.map((tip) => (
          <li key={tip}>{tip}</li>
        ))}
      </ul>
    </section>
  );
}
