"use client";

import { useEffect, useState, useCallback } from "react";
import { Card, CardHeader, CardTitle, CardContent } from "@/components/ui/card";
import { StatCard } from "@/components/ui/stat-card";
import { Button } from "@/components/ui/button";
import { FadeIn, HoverCard } from "@/components/ui/motion";
import {
  Users, Server, Activity, DollarSign, RefreshCw, AlertTriangle, UserCheck, Terminal, KeyRound, Cable, Cpu,
  TrendingUp, TrendingDown,
} from "lucide-react";
import * as api from "@/lib/api";
import { useEventStream } from "@/hooks/useEventStream";
import {
  AreaChart, Area, BarChart, Bar, Legend,
  XAxis, YAxis, Tooltip, ResponsiveContainer, CartesianGrid,
} from "@/lib/recharts";
import { PeopleOnline } from "@/components/admin/people-online";
import { Measured, WindowDays, chartTooltipStyle, formatMoney, trendOf } from "@/components/admin/investor-figures";

const RANGE_PRESETS = [
  { label: "7d", days: 7 },
  { label: "14d", days: 14 },
  { label: "30d", days: 30 },
  { label: "60d", days: 60 },
  { label: "90d", days: 90 },
];

const ADOPTION = [
  { id: "worker", label: "Worker", icon: Cpu },
  { id: "cli", label: "CLI", icon: Terminal },
  { id: "api", label: "API", icon: KeyRound },
  { id: "mcp", label: "MCP", icon: Cable },
] as const;

export default function AdminOverviewPage() {
  const [data, setData] = useState<Awaited<ReturnType<typeof api.fetchAdminOverview>> | null>(null);
  const [loading, setLoading] = useState(true);
  const [failed, setFailed] = useState(false);
  const [days, setDays] = useState(30);

  const load = useCallback((opts?: { refresh?: boolean }) => {
    if (opts?.refresh) setLoading(true);
    api.fetchAdminOverview(days)
      .then((res) => { setData(res); setFailed(false); })
      .catch(() => setFailed(true))
      .finally(() => setLoading(false));
  }, [days]);

  useEffect(() => {
    let active = true;
    api.fetchAdminOverview(days)
      .then((res) => { if (active) { setData(res); setFailed(false); } })
      .catch(() => { if (active) setFailed(true); })
      .finally(() => { if (active) setLoading(false); });
    return () => { active = false; };
  }, [days]);

  useEventStream({
    eventTypes: ["job_status", "job_submitted", "host_registered", "host_removed", "user_registered"],
    onEvent: () => load({ refresh: true }),
  });

  const usage = data?.charged_usage;
  const signups = data?.series?.signups;
  const arpu = data?.series?.arpu;
  const month = data?.series?.revenue_mtd;
  const adoption = data?.series?.adoption;
  const revenueTrend = trendOf(data?.trends?.revenue_pct);
  const signupTrend = trendOf(data?.trends?.users_pct);

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between flex-wrap gap-3">
        <div>
          <h1 className="text-2xl font-bold">Admin Overview</h1>
          <p className="mt-1 max-w-2xl text-sm text-text-muted">
            Real customers only. Synthetic monitors and the demo account stay out of these figures.
          </p>
        </div>
        <div className="flex items-center gap-2">
          <WindowDays days={days} presets={RANGE_PRESETS} onChange={setDays} />
          <Button variant="outline" size="sm" onClick={() => load({ refresh: true })}>
            <RefreshCw className="h-3.5 w-3.5" /> Refresh
          </Button>
        </div>
      </div>

      <PeopleOnline />

      {loading ? (
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
          {[...Array(4)].map((_, i) => <div key={i} className="h-28 rounded-xl bg-surface skeleton-pulse" />)}
        </div>
      ) : failed || !data || !usage ? (
        <Card>
          <CardContent className="py-10 text-center text-sm text-text-muted">
            The overview could not be read.
          </CardContent>
        </Card>
      ) : (
        <>
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <Measured
              seriesId="real-customers"
              status={data.kpis.total_users == null ? "unavailable" : "ok"}
              label="Real customers"
              value={String(data.kpis.total_users ?? "")}
              note="Accounts that are not the demo account and not a synthetic monitor. This is the stock of accounts, not the change in signups."
              icon={Users}
              glow="cyan"
            />
            <Measured
              seriesId="charged-usage"
              status={usage.status}
              label={`Charged usage (${data.days}d)`}
              value={formatMoney(usage.cad)}
              note={[
                usage.status === "unavailable" ? "" : `${usage.billed_jobs ?? 0} billed jobs.`,
                usage.note,
                usage.previous?.change_pct == null ? usage.previous?.note : "",
              ].filter(Boolean).join(" ")}
              icon={DollarSign}
              glow="gold"
              {...(usage.status === "unavailable" ? {} : revenueTrend)}
            />
            <Measured
              seriesId="revenue-mtd"
              status={month?.status || "unavailable"}
              label="Charged usage, this month"
              value={formatMoney(month?.cad)}
              note={month?.note || "From the first of the month through the same moment as this window."}
              icon={DollarSign}
              glow="emerald"
            />
            <Measured
              seriesId="arpu"
              status={arpu?.status || "unavailable"}
              label="ARPU"
              value={arpu?.status === "ok" ? formatMoney(arpu.cad) : "—"}
              note={arpu?.status === "ok"
                ? `${arpu.denominator_count ?? 0} paying customers in this window.`
                : (arpu?.note || arpu?.definition)}
              icon={UserCheck}
              glow="violet"
            />
          </div>
          {data.definition ? <p className="text-xs leading-relaxed text-text-muted">{data.definition}</p> : null}
          {data.trends?.note ? <p className="text-xs leading-relaxed text-text-muted">{data.trends.note}</p> : null}

          <section data-series="adoption" data-status={adoption?.worker ? "ok" : (adoption?.status || "unavailable")} data-history={adoption?.history || "unknown"}>
            <h2 className="mb-2 text-sm font-semibold uppercase tracking-wider text-text-muted">Adoption in this window</h2>
            {adoption?.worker ? (
              <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
                {ADOPTION.map((item) => {
                  const surface = adoption[item.id];
                  return (
                    <Measured
                      key={item.id}
                      seriesId={`adoption-${item.id}`}
                      status={surface?.status || "unavailable"}
                      label={item.label}
                      value={surface?.accounts == null ? "—" : String(surface.accounts)}
                      note={surface?.status === "unavailable" ? surface.note : surface?.definition}
                      icon={item.icon}
                    />
                  );
                })}
              </div>
            ) : (
              <Measured
                seriesId="adoption-unavailable"
                status="unavailable"
                label="Adoption"
                value=""
                note={adoption?.note || "Adoption could not be read."}
              />
            )}
            <p className="mt-2 text-xs leading-relaxed text-text-muted">
              {adoption?.note || "Periods before these records existed are unknown, not zero."}
            </p>
          </section>

          <FadeIn>
            <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
              <HoverCard>
                <Card className="glow-card brand-top-accent" data-series="daily-revenue" data-status={data.daily_revenue == null ? "unavailable" : usage.status}>
                  <CardHeader><CardTitle className="text-sm">Charged usage by day</CardTitle></CardHeader>
                  <CardContent>
                    {data.daily_revenue == null ? (
                      <p className="py-8 text-center text-sm text-text-muted">Unavailable. Charged usage could not be read.</p>
                    ) : data.daily_revenue.length === 0 ? (
                      <p className="py-8 text-center text-sm text-text-muted">{usage.note || "No charged usage from real customers in this window."}</p>
                    ) : (
                      <div className="h-56">
                        <ResponsiveContainer width="100%" height="100%" minHeight={200} minWidth={0} debounce={1}>
                          <AreaChart data={data.daily_revenue}>
                            <defs>
                              <linearGradient id="revGrad" x1="0" y1="0" x2="0" y2="1">
                                <stop offset="5%" stopColor="#10b981" stopOpacity={0.3} />
                                <stop offset="95%" stopColor="#10b981" stopOpacity={0} />
                              </linearGradient>
                            </defs>
                            <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                            <XAxis dataKey="date" tick={{ fill: "#94a3b8", fontSize: 11 }} stroke="#475569" tickFormatter={(v: string) => String(v).slice(5)} />
                            <YAxis tick={{ fill: "#94a3b8", fontSize: 11 }} stroke="#475569" tickFormatter={(v: number) => `$${v}`} />
                            <Tooltip contentStyle={chartTooltipStyle} formatter={(v) => [formatMoney(Number(v)), "Charged usage"]} />
                            <Legend wrapperStyle={{ fontSize: 11 }} />
                            <Area type="monotone" dataKey="revenue" stroke="#10b981" fill="url(#revGrad)" strokeWidth={2} name="Charged usage" />
                          </AreaChart>
                        </ResponsiveContainer>
                      </div>
                    )}
                  </CardContent>
                </Card>
              </HoverCard>

              <HoverCard>
                <Card className="glow-card brand-top-accent" data-series="signups" data-status={signups?.status || "unavailable"} data-signup-change={signups?.status === "unavailable" ? "" : (signupTrend.trendValue ?? "")}>
                  <CardHeader>
                    <CardTitle className="flex items-center gap-2 text-sm">
                      <span>
                        Signups
                        {signups?.status !== "unavailable" && signups?.count != null ? ` · ${signups.count}` : ""}
                      </span>
                      {signups?.status !== "unavailable" && signupTrend.trendValue ? (
                        <span className={`inline-flex items-center gap-0.5 text-xs font-medium ${signupTrend.trend === "down" ? "text-accent-red" : "text-emerald"}`}>
                          {signupTrend.trend === "down" ? <TrendingDown className="h-3 w-3" /> : <TrendingUp className="h-3 w-3" />}
                          {signupTrend.trendValue}
                        </span>
                      ) : null}
                    </CardTitle>
                  </CardHeader>
                  <CardContent>
                    {data.daily_signups == null || signups?.status === "unavailable" ? (
                      <p className="py-8 text-center text-sm text-text-muted">{signups?.note || "Signups could not be read."}</p>
                    ) : data.daily_signups.length === 0 ? (
                      <p className="py-8 text-center text-sm text-text-muted">{signups?.note || "No real customers signed up in this window."}</p>
                    ) : (
                      <div className="h-56">
                        <ResponsiveContainer width="100%" height="100%" minHeight={200} minWidth={0} debounce={1}>
                          <BarChart data={data.daily_signups}>
                            <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                            <XAxis dataKey="date" tick={{ fill: "#94a3b8", fontSize: 11 }} stroke="#475569" tickFormatter={(v: string) => String(v).slice(5)} />
                            <YAxis tick={{ fill: "#94a3b8", fontSize: 11 }} stroke="#475569" allowDecimals={false} />
                            <Tooltip contentStyle={chartTooltipStyle} />
                            <Legend wrapperStyle={{ fontSize: 11 }} />
                            <Bar dataKey="signups" fill="#8b5cf6" radius={[4, 4, 0, 0]} name="Signups" />
                          </BarChart>
                        </ResponsiveContainer>
                      </div>
                    )}
                    {signups?.definition ? <p className="mt-2 text-xs text-text-muted">{signups.definition}</p> : null}
                  </CardContent>
                </Card>
              </HoverCard>
            </div>
          </FadeIn>

          <section>
            <h2 className="mb-2 text-sm font-semibold uppercase tracking-wider text-text-muted">Fleet</h2>
            <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
              <StatCard label="Active hosts" value={String(data.kpis.active_hosts)} icon={Server} glow="violet" />
              <StatCard label="Running jobs" value={String(data.kpis.running_jobs)} icon={Activity} glow="emerald" />
              <Measured
                seriesId="fleet-failure-rate"
                status={data.kpis.job_failure_rate == null ? "unavailable" : "ok"}
                label="Fleet failure rate"
                value={data.kpis.job_failure_rate == null ? "" : `${data.kpis.job_failure_rate}%`}
                note="Share of finished fleet jobs that failed. Includes jobs with no owner. This is not a customer figure."
                icon={AlertTriangle}
              />
            </div>
          </section>

          <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
            <a href="/dashboard/admin/users" className="rounded-xl border border-border bg-surface px-4 py-3 text-sm hover:border-accent-cyan">
              <span className="font-medium">Who and where</span>
              <span className="mt-1 block text-xs text-text-muted">Geography, host versus renter, paying, and the directory.</span>
            </a>
            <a href="/dashboard/admin/revenue" className="rounded-xl border border-border bg-surface px-4 py-3 text-sm hover:border-accent-cyan">
              <span className="font-medium">Revenue mix</span>
              <span className="mt-1 block text-xs text-text-muted">Products, deposits, host location, and top customers.</span>
            </a>
            <a href="/dashboard/admin/unit-economics" className="rounded-xl border border-border bg-surface px-4 py-3 text-sm hover:border-accent-cyan">
              <span className="font-medium">Journey and settlement</span>
              <span className="mt-1 block text-xs text-text-muted">Signup path, marketplace fee, and serverless comparison.</span>
            </a>
          </div>
        </>
      )}
    </div>
  );
}
