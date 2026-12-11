"use client";

import { useEffect, useState, useCallback } from "react";
import { Card, CardHeader, CardTitle, CardContent } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { FadeIn } from "@/components/ui/motion";
import { Scale, RefreshCw, DollarSign, Users, Zap } from "lucide-react";
import * as api from "@/lib/api";
import { toast } from "sonner";
import {
  Bar, ComposedChart, Legend, XAxis, YAxis, Tooltip, ResponsiveContainer, CartesianGrid,
} from "@/lib/recharts";
import { Measured, WindowDays, chartTooltipStyle, formatMoney } from "@/components/admin/investor-figures";

const RANGES = [
  { label: "30d", days: 30 },
  { label: "60d", days: 60 },
  { label: "90d", days: 90 },
];

export default function AdminUnitEconomicsPage() {
  const [data, setData] = useState<Awaited<ReturnType<typeof api.fetchAdminUnitEconomics>> | null>(null);
  const [loading, setLoading] = useState(true);
  const [days, setDays] = useState(30);

  const load = useCallback((refresh?: boolean) => {
    if (refresh) setLoading(true);
    api.fetchAdminUnitEconomics(days)
      .then(setData)
      .catch(() => toast.error("Failed to load unit economics"))
      .finally(() => setLoading(false));
  }, [days]);

  useEffect(() => {
    let active = true;
    api.fetchAdminUnitEconomics(days)
      .then((res) => { if (active) setData(res); })
      .catch(() => { if (active) toast.error("Failed to load unit economics"); })
      .finally(() => { if (active) setLoading(false); });
    return () => { active = false; };
  }, [days]);

  const usage = data?.charged_usage;
  const market = data?.marketplace;
  const serverless = data?.serverless;
  const journey = data?.journey;
  const liquidity = data?.liquidity;
  const weekly = data?.weekly;
  const bands = Array.isArray(data?.serverless_by_model_size) ? data.serverless_by_model_size : null;
  const bandsFailed = !!data && !Array.isArray(data.serverless_by_model_size);
  const signupCount = journey?.stages?.[0]?.count ?? 0;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <div className="flex items-center gap-2">
            <Scale className="h-5 w-5 text-accent-cyan" />
            <h1 className="text-xl font-bold">Unit economics</h1>
          </div>
          <p className="mt-1 max-w-2xl text-sm text-text-muted">
            Charged usage is the customer total. Marketplace settlement and serverless cycles are separate readings of that same activity.
          </p>
        </div>
        <div className="flex items-center gap-2">
          <WindowDays days={days} presets={RANGES} onChange={setDays} />
          <Button size="sm" variant="outline" onClick={() => load(true)}>
            <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} /> Refresh
          </Button>
        </div>
      </div>

      {loading ? (
        <div className="h-28 rounded-xl bg-surface skeleton-pulse" />
      ) : !data || !usage ? (
        <Card><CardContent className="py-10 text-center text-sm text-text-muted">Unit economics could not be read.</CardContent></Card>
      ) : (
        <>
          <Measured
            seriesId="charged-usage"
            status={usage.status}
            label={`Charged usage (${data.days}d)`}
            value={formatMoney(usage.cad)}
            note={usage.note || data.definition}
            icon={DollarSign}
            glow="gold"
          />

          <section data-series="marketplace" data-status={market?.status || "unavailable"}>
            <h2 className="mb-2 text-sm font-semibold uppercase tracking-wider text-text-muted">Marketplace settlement</h2>
            {market?.status === "unavailable" ? (
              <p className="text-sm text-text-muted">{market.note || "Unavailable"}</p>
            ) : (
              <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
                <Measured seriesId="marketplace-gross" status={market?.status || "empty"} label="Gross settled" value={formatMoney(market?.gross_cad)} icon={DollarSign} glow="cyan" />
                <Measured seriesId="marketplace-payout" status={market?.status || "empty"} label="Paid to providers" value={formatMoney(market?.provider_payout_cad)} icon={Users} glow="violet" />
                <Measured seriesId="marketplace-margin" status={market?.status || "empty"} label="Platform fee" value={formatMoney(market?.platform_margin_cad)} icon={Scale} glow="emerald" />
                <Measured
                  seriesId="marketplace-margin-pct"
                  status={market?.status || "empty"}
                  label="Platform fee share"
                  value={market?.margin_pct == null ? "—" : `${market.margin_pct.toFixed(1)}%`}
                  note={market?.margin_pct == null ? "No settled gross in this window, so there is no share." : undefined}
                />
              </div>
            )}
            {market?.definition ? <p className="mt-2 text-xs leading-relaxed text-text-muted">{market.definition}</p> : null}
          </section>

          <section data-series="serverless" data-status={serverless?.status || "unavailable"}>
            <h2 className="mb-2 text-sm font-semibold uppercase tracking-wider text-text-muted">Serverless comparison</h2>
            {serverless?.status === "unavailable" ? (
              <p className="text-sm text-text-muted">{serverless.note || "Unavailable"}</p>
            ) : (
              <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
                <Measured seriesId="serverless-revenue" status={serverless?.status || "empty"} label="Cycle amount" value={formatMoney(serverless?.revenue_cad)} icon={DollarSign} glow="cyan" />
                <Measured seriesId="serverless-tokens" status={serverless?.status || "empty"} label="Token cost" value={formatMoney(serverless?.token_revenue_cad)} note="A comparison with the GPU charge. Not extra revenue." icon={Zap} glow="violet" />
                <Measured seriesId="serverless-hours" status={serverless?.status || "empty"} label="GPU-hours" value={`${(serverless?.gpu_hours ?? 0).toFixed(1)}h`} />
                <Measured seriesId="serverless-cycles" status={serverless?.status || "empty"} label="Billed cycles" value={String(serverless?.billed_cycles ?? 0)} />
              </div>
            )}
            {serverless?.definition ? <p className="mt-2 text-xs leading-relaxed text-text-muted">{serverless.definition}</p> : null}
            {serverless?.note ? <p className="mt-1 text-xs text-text-muted">{serverless.note}</p> : null}
          </section>

          <section data-series="serverless-by-model-size" data-status={bandsFailed ? "unavailable" : (bands && bands.length ? "ok" : "empty")}>
            <h2 className="mb-2 text-sm font-semibold uppercase tracking-wider text-text-muted">Serverless by model size</h2>
            {bandsFailed ? (
              <p className="text-sm text-text-muted">{(data.serverless_by_model_size as { note?: string }).note || "Unavailable"}</p>
            ) : !bands?.length ? (
              <p className="text-sm text-text-muted">No serverless GPU cycles with a model size in this window.</p>
            ) : (
              <Card>
                <CardContent className="overflow-x-auto p-0">
                  <table className="w-full text-sm">
                    <thead>
                      <tr className="border-b border-border/60 text-left text-xs uppercase tracking-wider text-text-muted">
                        <th className="px-4 py-2">Model size</th>
                        <th className="px-4 py-2">GPU charge</th>
                        <th className="px-4 py-2">Token cost</th>
                        <th className="px-4 py-2">GPU-hours</th>
                        <th className="px-4 py-2">Cycles</th>
                      </tr>
                    </thead>
                    <tbody>
                      {bands.map((row) => (
                        <tr key={row.band} className="border-b border-border/30 last:border-0">
                          <td className="px-4 py-2 font-medium">{row.band}</td>
                          <td className="px-4 py-2 font-mono">{formatMoney(row.gpu_revenue_cad)}</td>
                          <td className="px-4 py-2 font-mono">{formatMoney(row.token_revenue_cad)}</td>
                          <td className="px-4 py-2">{(row.gpu_seconds / 3600).toFixed(1)}h</td>
                          <td className="px-4 py-2">{row.billed_cycles}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </CardContent>
              </Card>
            )}
          </section>

          <FadeIn>
            <Card data-series="journey" data-status={journey?.status || "unavailable"}>
              <CardHeader>
                <CardTitle className="flex items-center gap-2 text-base">
                  <Users className="h-4 w-4 text-accent-violet" /> Signup journey
                </CardTitle>
              </CardHeader>
              <CardContent className="space-y-4">
                {journey?.status === "unavailable" || !journey?.stages ? (
                  <p className="text-sm text-text-muted">{journey?.note || "Unavailable"}</p>
                ) : (
                  journey.stages.map((stage) => {
                    const width = signupCount > 0 ? Math.min(100, Math.round((stage.count / signupCount) * 100)) : 0;
                    return (
                      <div key={stage.id} data-stage={stage.id}>
                        <div className="mb-1 flex items-baseline justify-between gap-3">
                          <p className="text-sm font-medium">{stage.label}</p>
                          <p className="font-mono text-sm">{stage.count}</p>
                        </div>
                        <div className="h-2 overflow-hidden rounded-full bg-surface">
                          <div className="h-full bg-accent-cyan/80" style={{ width: `${width}%` }} />
                        </div>
                        <p className="mt-1 text-xs text-text-muted">{stage.definition}</p>
                        {stage.accounts.length > 0 ? (
                          <p className="mt-1 text-xs">
                            {stage.accounts.slice(0, 8).map((email) => (
                              <a key={email} className="mr-3 text-accent-cyan hover:underline" href={`/dashboard/admin/users?q=${encodeURIComponent(email)}`}>{email}</a>
                            ))}
                            {stage.accounts.length > 8 ? <span className="text-text-muted">+{stage.accounts.length - 8} more</span> : null}
                          </p>
                        ) : null}
                      </div>
                    );
                  })
                )}
                <p className="text-xs text-text-muted">
                  {journey?.note}{" "}
                  {journey?.status !== "unavailable" && journey?.activation_pct != null
                    ? `Billed / signed up: ${journey.activation_pct}%.`
                    : journey?.status === "empty" ? "Activation is omitted until someone signs up in this window." : ""}
                  {journey?.status !== "unavailable" && journey?.paid_pct != null ? ` Paid / signed up: ${journey.paid_pct}%.` : ""}
                </p>
              </CardContent>
            </Card>
          </FadeIn>

          <section data-series="liquidity" data-status={liquidity?.status || "unavailable"}>
            <h2 className="mb-2 text-sm font-semibold uppercase tracking-wider text-text-muted">Fleet supply</h2>
            {liquidity?.status === "unavailable" ? (
              <p className="text-sm text-text-muted">{liquidity.note || "Unavailable"}</p>
            ) : (
              <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
                <Measured
                  seriesId="liquidity-pct"
                  status={liquidity?.status || "empty"}
                  label="Assigned a host"
                  value={liquidity?.liquidity_pct == null ? "—" : `${liquidity.liquidity_pct.toFixed(1)}%`}
                  note={liquidity?.liquidity_pct == null ? (liquidity?.note || "No fleet jobs in this window.") : undefined}
                  icon={Zap}
                  glow="emerald"
                />
                <Measured seriesId="liquidity-fulfilled" status={liquidity?.status || "empty"} label="Jobs fulfilled" value={String(liquidity?.fulfilled ?? 0)} />
                <Measured seriesId="liquidity-requested" status={liquidity?.status || "empty"} label="Jobs requested" value={String(liquidity?.requested ?? 0)} />
              </div>
            )}
            {liquidity?.definition ? <p className="mt-2 text-xs leading-relaxed text-text-muted">{liquidity.definition}</p> : null}
          </section>

          <Card data-series="weekly" data-status={weekly?.status || "unavailable"}>
            <CardHeader>
              <CardTitle className="text-base">Charged usage by week</CardTitle>
            </CardHeader>
            <CardContent>
              {weekly?.definition ? <p className="mb-3 text-xs text-text-muted">{weekly.definition}</p> : null}
              {weekly?.status === "unavailable" || !weekly?.weeks ? (
                <p className="py-8 text-center text-sm text-text-muted">{weekly?.note || "Unavailable"}</p>
              ) : weekly.weeks.length === 0 ? (
                <p className="py-8 text-center text-sm text-text-muted">{weekly.note || "No charged usage from real customers in this window."}</p>
              ) : (
                <>
                  <p className="mb-2 text-xs text-text-muted">Charged usage uses the left axis. GPU-hours use the right axis. They are not the same unit.</p>
                  <ResponsiveContainer width="100%" height={240}>
                    <ComposedChart data={weekly.weeks}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                      <XAxis dataKey="week" tick={{ fontSize: 11, fill: "#94a3b8" }} />
                      <YAxis yAxisId="money" tick={{ fontSize: 11, fill: "#94a3b8" }} tickFormatter={(v: number) => `$${v}`} />
                      <YAxis yAxisId="hours" orientation="right" tick={{ fontSize: 11, fill: "#94a3b8" }} />
                      <Tooltip contentStyle={chartTooltipStyle} formatter={(v, name) => [name === "Charged usage" ? formatMoney(Number(v)) : `${v} h`, name]} />
                      <Legend wrapperStyle={{ fontSize: 11 }} />
                      <Bar yAxisId="money" dataKey="revenue" name="Charged usage" fill="#38bdf8" radius={[4, 4, 0, 0]} />
                      <Bar yAxisId="hours" dataKey="gpu_hours" name="GPU-hours" fill="#8b5cf6" radius={[4, 4, 0, 0]} />
                    </ComposedChart>
                  </ResponsiveContainer>
                </>
              )}
            </CardContent>
          </Card>
        </>
      )}
    </div>
  );
}
