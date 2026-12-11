"use client";

import { useEffect, useState, useCallback } from "react";
import { Card, CardHeader, CardTitle, CardContent } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { FadeIn, HoverCard } from "@/components/ui/motion";
import { DollarSign, RefreshCw, Download, MapPin, Wallet } from "lucide-react";
import * as api from "@/lib/api";
import { useEventStream } from "@/hooks/useEventStream";
import { toast } from "sonner";
import { ProviderPayoutsAdminCard } from "@/components/admin/provider-payouts-admin-card";
import {
  AreaChart, Area, BarChart, Bar, Legend,
  XAxis, YAxis, Tooltip, ResponsiveContainer, CartesianGrid,
} from "@/lib/recharts";
import { Measured, WindowDays, chartTooltipStyle, formatMoney, trendOf } from "@/components/admin/investor-figures";

const RANGE_PRESETS = [
  { label: "30d", days: 30 },
  { label: "60d", days: 60 },
  { label: "90d", days: 90 },
  { label: "YTD", days: 0 },
];

const PRODUCT_LABELS: Record<string, string> = {
  on_demand: "On-demand",
  spot: "Spot",
  reserved: "Reserved",
  serverless: "Serverless",
  storage: "Storage",
};

function selectedDays(days: number): number {
  if (days !== 0) return days;
  return Math.max(1, Math.ceil((Date.now() - new Date(new Date().getFullYear(), 0, 1).getTime()) / 86400000));
}

export default function AdminRevenuePage() {
  const [data, setData] = useState<Awaited<ReturnType<typeof api.fetchAdminRevenue>> | null>(null);
  const [loading, setLoading] = useState(true);
  const [failed, setFailed] = useState(false);
  const [days, setDays] = useState(90);

  const load = useCallback((opts?: { refresh?: boolean }) => {
    if (opts?.refresh) setLoading(true);
    api.fetchAdminRevenue(selectedDays(days))
      .then((res) => { setData(res); setFailed(false); })
      .catch(() => { setFailed(true); toast.error("Failed to load revenue data"); })
      .finally(() => setLoading(false));
  }, [days]);

  useEffect(() => {
    let active = true;
    api.fetchAdminRevenue(selectedDays(days))
      .then((res) => { if (active) { setData(res); setFailed(false); } })
      .catch(() => { if (active) { setFailed(true); toast.error("Failed to load revenue data"); } })
      .finally(() => { if (active) setLoading(false); });
    return () => { active = false; };
  }, [days]);

  useEventStream({
    eventTypes: ["payment_received", "job_completed"],
    onEvent: () => load({ refresh: true }),
  });

  const usage = data?.charged_usage;
  const previous = usage?.previous;
  const revenueTrend = trendOf(previous?.change_pct);

  const exportCsv = () => {
    if (!data?.daily?.length) {
      toast.error(data?.daily == null ? "Charged usage could not be read." : "No charged usage to export.");
      return;
    }
    const keys = ["date", "revenue", "jobs", "gpu_hours"] as const;
    const csv = [keys.join(","), ...data.daily.map((row) => keys.map((key) => `"${row[key]}"`).join(","))].join("\n");
    const blob = new Blob([csv], { type: "text/csv" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `xcelsior-revenue-${days || "ytd"}.csv`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const products = data?.product_mix?.products || [];
  const hostPlaces = data?.by_host_location?.places || [];
  const gpus = data?.by_gpu?.gpus || [];
  const customers = data?.top_customers?.customers || [];
  const providers = data?.top_providers?.providers || [];

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between flex-wrap gap-3">
        <div>
          <h1 className="text-2xl font-bold">Revenue</h1>
          <p className="mt-1 max-w-2xl text-sm text-text-muted">
            Charged usage for real customers. Deposits and admin credits are shown beside it, and they are not revenue.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <WindowDays
            days={days}
            presets={RANGE_PRESETS}
            onChange={setDays}
          />
          <Button variant="outline" size="sm" onClick={exportCsv}>
            <Download className="h-3.5 w-3.5" /> CSV
          </Button>
          <Button variant="outline" size="sm" onClick={() => load({ refresh: true })}>
            <RefreshCw className="h-3.5 w-3.5" /> Refresh
          </Button>
        </div>
      </div>

      {loading ? (
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
          {[...Array(4)].map((_, i) => <div key={i} className="h-28 rounded-xl bg-surface skeleton-pulse" />)}
        </div>
      ) : failed || !data || !usage ? (
        <Card><CardContent className="py-10 text-center text-sm text-text-muted">Revenue could not be read.</CardContent></Card>
      ) : (
        <>
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <Measured
              seriesId="charged-usage"
              status={usage.status}
              label={`Charged usage (${data.days}d)`}
              value={formatMoney(usage.cad)}
              note={usage.status === "unavailable" ? usage.note : `${usage.billed_jobs ?? 0} billed jobs. ${usage.note || ""}`.trim()}
              icon={DollarSign}
              glow="gold"
              {...(usage.status === "unavailable" ? {} : revenueTrend)}
            />
            <Measured
              seriesId="previous-window"
              status={previous?.status || "unavailable"}
              label="Previous window"
              value={formatMoney(previous?.cad)}
              note={previous?.change_pct == null
                ? (previous?.note || "No percent change. A zero previous window is not a 100% increase.")
                : `This window is ${previous.change_pct > 0 ? "+" : ""}${previous.change_pct}% compared with the previous window.`}
              icon={DollarSign}
            />
            <Measured
              seriesId="deposits"
              status={data.deposits?.status || "unavailable"}
              label="Wallet deposits"
              value={formatMoney(data.deposits?.cad)}
              note={[data.deposits?.definition, data.deposits?.note].filter(Boolean).join(" ") || "Not revenue."}
              icon={Wallet}
              glow="cyan"
            />
            <Measured
              seriesId="credits"
              status={data.credits?.status || "unavailable"}
              label="Admin credits"
              value={formatMoney(data.credits?.cad)}
              note={[data.credits?.definition, data.credits?.note].filter(Boolean).join(" ") || "Not revenue."}
              icon={Wallet}
              glow="violet"
            />
          </div>
          {data.definition ? <p className="text-xs leading-relaxed text-text-muted">{data.definition}</p> : null}

          <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
            <Card data-series="product-mix" data-status={data.product_mix?.status || "unavailable"}>
              <CardHeader><CardTitle className="text-sm">Product mix</CardTitle></CardHeader>
              <CardContent>
                {data.product_mix?.status === "unavailable" ? (
                  <p className="py-6 text-sm text-text-muted">{data.product_mix.note || "Unavailable"}</p>
                ) : (
                  <table className="w-full text-sm">
                    <thead>
                      <tr className="border-b border-border text-left text-text-secondary">
                        <th className="py-2 font-medium">Product</th>
                        <th className="py-2 text-right font-medium">Charged usage</th>
                        <th className="py-2 text-right font-medium">Jobs</th>
                      </tr>
                    </thead>
                    <tbody>
                      {products.map((row) => (
                        <tr key={row.product} className="border-b border-border/40">
                          <td className="py-2">{PRODUCT_LABELS[row.product] || row.label}</td>
                          <td className="py-2 text-right font-mono">{formatMoney(row.revenue)}</td>
                          <td className="py-2 text-right font-mono">{row.jobs}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                )}
                <p className="mt-2 text-xs text-text-muted">
                  {data.product_mix?.definition || "On-demand, spot, reserved, serverless, and storage. These lines are the charged-usage total, not a margin."}
                </p>
                {data.spot_share ? (
                  <p className="mt-1 text-xs text-text-muted" data-series="spot-share" data-status={data.spot_share.status}>
                    Spot share: {data.spot_share.status === "unavailable"
                      ? "Unavailable"
                      : data.spot_share.pct == null
                        ? (data.spot_share.note || "—")
                        : `${data.spot_share.pct}%`}. {data.spot_share.definition || ""}
                  </p>
                ) : null}
              </CardContent>
            </Card>

            <HoverCard>
              <Card className="glow-card brand-top-accent" data-series="daily-revenue" data-status={data.daily == null ? "unavailable" : (usage.status || "empty")}>
                <CardHeader><CardTitle className="text-sm">Charged usage by day</CardTitle></CardHeader>
                <CardContent>
                  {data.daily == null ? (
                    <p className="py-8 text-center text-sm text-text-muted">Unavailable</p>
                  ) : data.daily.length === 0 ? (
                    <p className="py-8 text-center text-sm text-text-muted">{usage.note || "No charged usage from real customers in this window."}</p>
                  ) : (
                    <div className="h-64">
                      <ResponsiveContainer width="100%" height="100%" minHeight={200} minWidth={0} debounce={1}>
                        <AreaChart data={data.daily}>
                          <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                          <XAxis dataKey="date" tick={{ fill: "#94a3b8", fontSize: 11 }} stroke="#475569" tickFormatter={(v: string) => String(v).slice(5)} />
                          <YAxis tick={{ fill: "#94a3b8", fontSize: 11 }} stroke="#475569" tickFormatter={(v: number) => `$${v}`} />
                          <Tooltip contentStyle={chartTooltipStyle} formatter={(v) => [formatMoney(Number(v)), "Charged usage"]} />
                          <Legend wrapperStyle={{ fontSize: 11 }} />
                          <Area type="monotone" dataKey="revenue" stroke="#10b981" fill="#10b98122" strokeWidth={2} name="Charged usage" />
                        </AreaChart>
                      </ResponsiveContainer>
                    </div>
                  )}
                </CardContent>
              </Card>
            </HoverCard>
          </div>

          <FadeIn>
            <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
              <Card data-series="host-location" data-status={data.by_host_location?.status || "unavailable"}>
                <CardHeader>
                  <CardTitle className="flex items-center gap-2 text-sm">
                    <MapPin className="h-4 w-4" /> Host location
                  </CardTitle>
                </CardHeader>
                <CardContent>
                  <p className="mb-3 text-xs text-text-muted">
                    {data.by_host_location?.note || "Host location is where the machine ran, not where the customer is."}
                  </p>
                  {data.by_host_location?.status === "unavailable" ? (
                    <p className="text-sm text-text-muted">Unavailable</p>
                  ) : hostPlaces.length === 0 ? (
                    <p className="text-sm text-text-muted">No host location on charged usage in this window.</p>
                  ) : (
                    <div className="h-56">
                      <ResponsiveContainer width="100%" height="100%" minHeight={180} minWidth={0} debounce={1}>
                        <BarChart data={hostPlaces} layout="vertical">
                          <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                          <XAxis type="number" tick={{ fill: "#94a3b8", fontSize: 11 }} stroke="#475569" tickFormatter={(v: number) => `$${v}`} />
                          <YAxis type="category" dataKey="label" tick={{ fill: "#94a3b8", fontSize: 11 }} stroke="#475569" width={120} />
                          <Tooltip contentStyle={chartTooltipStyle} formatter={(v) => [formatMoney(Number(v)), "Charged usage"]} />
                          <Bar dataKey="revenue" fill="#38bdf8" radius={[0, 4, 4, 0]} name="Charged usage" />
                        </BarChart>
                      </ResponsiveContainer>
                    </div>
                  )}
                </CardContent>
              </Card>

              <Card data-series="gpu-mix" data-status={data.by_gpu?.status || "unavailable"}>
                <CardHeader><CardTitle className="text-sm">Charged usage by GPU</CardTitle></CardHeader>
                <CardContent>
                  {data.by_gpu?.status === "unavailable" ? (
                    <p className="text-sm text-text-muted">{data.by_gpu.note || "Unavailable"}</p>
                  ) : gpus.length === 0 ? (
                    <p className="text-sm text-text-muted">{data.by_gpu?.note || "No GPU charged usage in this window."}</p>
                  ) : (
                    <table className="w-full text-sm">
                      <tbody>
                        {gpus.map((row) => (
                          <tr key={row.gpu_model} className="border-b border-border/40">
                            <td className="py-2">{row.gpu_model}</td>
                            <td className="py-2 text-right font-mono">{formatMoney(row.revenue)}</td>
                            <td className="py-2 text-right font-mono text-text-muted">{row.jobs} jobs</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  )}
                  <p className="mt-2 text-xs text-text-muted">Storage is not in this split. It is in the product mix.</p>
                </CardContent>
              </Card>
            </div>
          </FadeIn>

          <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
            <Card data-series="top-customers" data-status={data.top_customers?.status || "unavailable"}>
              <CardHeader><CardTitle className="text-sm">Top customers</CardTitle></CardHeader>
              <CardContent>
                <p className="mb-3 text-xs text-text-muted">{data.top_customers?.definition}</p>
                {data.top_customers?.status === "unavailable" ? (
                  <p className="text-sm text-text-muted">{data.top_customers.note || "Unavailable"}</p>
                ) : customers.length === 0 ? (
                  <p className="text-sm text-text-muted">{data.top_customers?.note || "No real customer was charged in this window."}</p>
                ) : (
                  <table className="w-full text-sm">
                    <thead>
                      <tr className="border-b border-border text-text-secondary">
                        <th className="py-2 text-left font-medium">Customer</th>
                        <th className="py-2 text-left font-medium">Place</th>
                        <th className="py-2 text-right font-medium">Charged</th>
                        <th className="py-2 text-right font-medium">Jobs</th>
                      </tr>
                    </thead>
                    <tbody>
                      {customers.map((customer, index) => (
                        <tr key={customer.email} className="border-b border-border/40">
                          <td className="py-2">
                            <span className="mr-2 text-text-muted">{index + 1}</span>
                            <a className="hover:text-accent-cyan" href={`/dashboard/admin/users?q=${encodeURIComponent(customer.email)}`}>{customer.email}</a>
                          </td>
                          <td className="py-2 text-text-muted">{customer.label || "Unknown, Unknown"}</td>
                          <td className="py-2 text-right font-mono">{formatMoney(customer.total_spend)}</td>
                          <td className="py-2 text-right font-mono">{customer.billed_jobs}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                )}
              </CardContent>
            </Card>

            <Card data-series="top-providers" data-status={data.top_providers?.status || "unavailable"}>
              <CardHeader><CardTitle className="text-sm">Provider settlement</CardTitle></CardHeader>
              <CardContent>
                <p className="mb-3 text-xs text-text-muted">
                  {data.top_providers?.definition || "Provider settlement is not customer revenue."}
                </p>
                {data.top_providers?.status === "unavailable" ? (
                  <p className="text-sm text-text-muted">{data.top_providers.note || "Unavailable"}</p>
                ) : providers.length === 0 ? (
                  <p className="text-sm text-text-muted">{data.top_providers?.note || "No provider settlement in this window."}</p>
                ) : (
                  <table className="w-full text-sm">
                    <thead>
                      <tr className="border-b border-border text-text-secondary">
                        <th className="py-2 text-left font-medium">Provider</th>
                        <th className="py-2 text-right font-medium">Earnings</th>
                        <th className="py-2 text-right font-medium">Jobs</th>
                      </tr>
                    </thead>
                    <tbody>
                      {providers.map((provider) => (
                        <tr key={provider.provider_id} className="border-b border-border/40">
                          <td className="py-2">{provider.provider_id}</td>
                          <td className="py-2 text-right font-mono">{formatMoney(provider.earnings)}</td>
                          <td className="py-2 text-right font-mono">{provider.jobs}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                )}
              </CardContent>
            </Card>
          </div>
        </>
      )}

      <ProviderPayoutsAdminCard />
      <p className="text-xs text-text-muted">Provider payouts are operator controls. They are not part of customer revenue.</p>
    </div>
  );
}
