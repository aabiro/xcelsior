"use client";

import { useEffect, useMemo } from "react";
import Link from "next/link";
import { AuthAwareLink } from "@/components/marketing/auth-aware-link";
import { useFeatureFlagEnabled } from "posthog-js/react";
import { useMounted } from "@/hooks/useMounted";
import { phCapture, posthogEnabled } from "@/lib/posthog-client";
import { SITE_ASSETS, siteIcon } from "@/lib/brand-assets";
import { useLocale } from "@/lib/locale";
import { gpuTierBadge, marketingGpuLabel } from "@/lib/marketing-gpu";
import { formatHourlyRate } from "@/lib/hourly-rate";

interface GpuRow {
  model: string;
  vram: number;
  onDemand: number;
}

const plans = [
  {
    icon: "bolt",
    title: "pricing.tier_ondemand_title",
    desc: "pricing.tier_ondemand_desc",
    price: "pricing.tier_ondemand_from",
    unit: "pricing.tier_ondemand_unit",
    features: ["pricing.tier_ondemand_i1", "pricing.tier_ondemand_i2", "pricing.tier_ondemand_i3", "pricing.tier_ondemand_i4"],
    featured: true,
  },
  // One plan. Reserved rentals are not on sale yet: every GPU model has one
  // published on-demand rate, and once a run starts no host and no other
  // customer can take its GPU away.
] as const;

function ThemeIcon({ name }: { name: string }) {
  return (
    <>
      {/* eslint-disable-next-line @next/next/no-img-element */}
      <img src={siteIcon(name, "dark")} className="site-theme-dark" alt="" aria-hidden />
      {/* eslint-disable-next-line @next/next/no-img-element */}
      <img src={siteIcon(name, "light")} className="site-theme-light" alt="" aria-hidden />
    </>
  );
}

function SectionMarker({ code, label }: { code: string; label: string }) {
  return (
    <div className="site-marker">
      <span className="site-marker-code">[ {code} ]</span>
      <span className="site-marker-line" />
      <h2 className="site-marker-label">{label}</h2>
    </div>
  );
}

export function PricingContent({ gpus, readAt = null }: { gpus: GpuRow[]; readAt?: string | null }) {
  useEffect(() => {
    phCapture("pricing_page_viewed", { gpu_count: gpus.length });
  }, [gpus.length]);

  return posthogEnabled ? <PricingExperiment gpus={gpus} readAt={readAt} /> : <RateCard gpus={gpus} tiered={false} readAt={readAt} />;
}

function PricingExperiment({ gpus, readAt }: { gpus: GpuRow[]; readAt: string | null }) {
  const mounted = useMounted();
  const enabled = useFeatureFlagEnabled("pricing-gpu-tiers");
  return <RateCard gpus={gpus} tiered={mounted && enabled === true} readAt={readAt} />;
}

/**
 * The day the rates were read, in UTC so the server and the browser print the
 * same text and hydration matches.
 */
function readDay(readAt: string, locale: string): string {
  return new Date(readAt).toLocaleDateString(locale, { year: "numeric", month: "long", day: "numeric", timeZone: "UTC" });
}

function RateCard({ gpus, tiered, readAt }: { gpus: GpuRow[]; tiered: boolean; readAt: string | null }) {
  const { t, locale } = useLocale();
  const trackLaunch = (placement: "hero" | "plan" | "footer") =>
    phCapture("pricing_launch_clicked", { placement, tiered });

  const minimum = (values: (number | null)[]) => {
    const known = values.filter((value): value is number => value !== null);
    return known.length ? Math.min(...known) : null;
  };
  const rateLabel = (value: number | null) => value === null ? "—" : formatHourlyRate(value);
  // The from-price is the cheapest row this page lists, never a fixed figure.
  const onDemandFrom = minimum(gpus.map((gpu) => gpu.onDemand));
  const fromPrices: Record<string, number | null> = { "pricing.tier_ondemand_from": onDemandFrom };
  const rows = useMemo(
    () => [...gpus].sort((a, b) => a.onDemand - b.onDemand || a.model.localeCompare(b.model)),
    [gpus],
  );
  const bestGpu = rows[0];
  // Both variants show the exact same published rates. Grouping changes only the table.
  const groups = new Map<string, GpuRow[]>();
  for (const row of rows) {
    const tier = tiered ? gpuTierBadge(row.model) : "all";
    if (!groups.has(tier)) groups.set(tier, []);
    groups.get(tier)!.push(row);
  }

  return (
    <>
      <section className="site-hero">
        <div className="site-grid-bg" aria-hidden />
        <div className="site-container">
          <div className="site-rails site-hero-rails">
            <div style={{ animation: "heroUp .7s ease both" }}>
              <div className="site-pill">
                <span className="site-live-dot" />
                <span>{t("pricing.badge")}</span>
              </div>
              <h1 className="site-hero-title">
                <span className="site-gradient-text">{t("pricing.title")}</span>
              </h1>
              <p className="site-hero-copy">{t("pricing.subtitle")}</p>
              <div className="site-hero-actions">
                <AuthAwareLink intent="launch" onClick={() => trackLaunch("hero")} className="site-button site-button-primary">
                  {t("pricing.cta_start")}
                </AuthAwareLink>
                <Link href="#rates" className="site-button site-button-ghost">
                  {t("pricing.see_rates")}
                </Link>
              </div>
            </div>

            <div className="site-telemetry-wrap" aria-label="Live pricing preview">
              <div className="site-telemetry-card">
                <div className="site-telemetry-head">
                  <div className="site-telemetry-model">
                    <span className="site-telemetry-mark">
                      {/* eslint-disable-next-line @next/next/no-img-element */}
                      <img src={SITE_ASSETS.iconGradient} style={{ width: 20, height: 20 }} alt="" aria-hidden />
                    </span>
                    <div>
                      <div className="site-mono" style={{ color: "var(--text)", fontSize: 13, fontWeight: 600 }}>
                        {bestGpu ? marketingGpuLabel(bestGpu.model) : t("pricing.rates_unavailable")}
                      </div>
                      <div className="site-mono" style={{ color: "var(--text-4)", fontSize: 11 }}>
                        {bestGpu ? `${bestGpu.vram} GB VRAM` : "—"}
                      </div>
                    </div>
                  </div>
                  <span className="site-live-badge">
                    <span className="site-live-dot" />
                    {gpus.length ? "Live" : "—"}
                  </span>
                </div>

                {[
                  [t("pricing.col_ondemand"), `${rateLabel(onDemandFrom)}/hr`, onDemandFrom === null ? "0%" : "100%"],
                ].map(([label, value, width]) => (
                  <div key={label} className="site-meter">
                    <div className="site-meter-label">
                      <span style={{ color: "var(--text-4)" }}>{label}</span>
                      <span style={{ color: "var(--text-2)" }}>{value}</span>
                    </div>
                    <div className="site-meter-track">
                      <div className="site-meter-bar" style={{ width }} />
                    </div>
                  </div>
                ))}

                <div className="site-telemetry-price">
                  <span className="site-mono" style={{ color: "var(--text-4)", fontSize: 11, textTransform: "uppercase" }}>
                    {t("pricing.col_ondemand")}
                  </span>
                  <strong style={{ color: "var(--text)", fontSize: 25 }}>{rateLabel(onDemandFrom)}/hr</strong>
                </div>
              </div>
            </div>
          </div>

        </div>
      </section>

      <div className="site-container">
        <section className="site-rails site-section" style={{ paddingBottom: 0 }}>
          <SectionMarker code="01" label={t("pricing.title")} />
          <p className="site-section-copy">{t("pricing.subtitle")}</p>
          {readAt && (
            <p className="site-section-copy" style={{ color: "var(--text-4)" }}>
              {t("pricing.rates_read_on")} <time dateTime={readAt}>{readDay(readAt, locale)}</time>
            </p>
          )}
          <div className="site-pricing-cards site-section-flush">
            {plans.map((plan) => (
              <article key={plan.title} className={`site-plan-card ${plan.featured ? "site-plan-card-featured" : ""}`}>
                <div className="site-icon-box">
                  <ThemeIcon name={plan.icon} />
                </div>
                <h3 className="site-card-title">{t(plan.title)}</h3>
                <p className="site-card-copy">{t(plan.desc)}</p>
                <div className="site-plan-price">
                  <strong>{fromPrices[plan.price] != null ? t(plan.price, { price: formatHourlyRate(fromPrices[plan.price]!) }) : "—"}</strong>
                  <span style={{ color: "var(--text-4)" }}>{t(plan.unit)}</span>
                </div>
                <div className="site-plan-items">
                  {plan.features.map((feature) => (
                    <p key={feature} className="site-product-point">
                      <span style={{ color: "var(--green)" }}>+</span>
                      <span>{t(feature)}</span>
                    </p>
                  ))}
                </div>
                <AuthAwareLink intent="launch" onClick={() => trackLaunch("plan")} className={`site-button ${plan.featured ? "site-button-primary" : "site-button-ghost"}`} style={{ marginTop: "auto", padding: "13px 18px" }}>
                  {t("pricing.cta_start")}
                </AuthAwareLink>
              </article>
            ))}
          </div>
        </section>

        <section id="rates" className="site-rails site-section">
          <SectionMarker code="02" label={t("pricing.fleet_title")} />
          <p className="site-section-copy">{t("pricing.fleet_desc")}</p>
          <div className="site-table-wrap" style={{ marginTop: 36 }}>
            <table className="site-table" style={{ minWidth: 0 }} aria-label={t("pricing.table_label")}>
              <thead>
                <tr>
                  <th>{t("pricing.col_gpu")}</th>
                  <th>{t("pricing.col_vram")}</th>
                  <th>{t("pricing.col_ondemand")}</th>
                </tr>
              </thead>
              {!rows.length && <tbody><tr><td colSpan={3}>{t("pricing.rates_unavailable")}</td></tr></tbody>}
              {Array.from(groups, ([tier, models]) => (
                <tbody key={tier}>
                  {tiered && (
                    <tr>
                      <th scope="rowgroup" colSpan={3}>{t(`pricing.gpu_group_${tier}`)}</th>
                    </tr>
                  )}
                  {models.map((gpu) => (
                    <tr key={gpu.model}>
                      <td className="site-table-feature">
                        <span className="site-fleet-dot" style={{ color: tierColor(gpuTierBadge(gpu.model)) }} />
                        {marketingGpuLabel(gpu.model)}
                      </td>
                      <td>{gpu.vram} GB</td>
                      <td className="site-table-x">{formatHourlyRate(gpu.onDemand)}</td>
                    </tr>
                  ))}
                </tbody>
              ))}
            </table>
          </div>
        </section>

        <section className="site-rails site-cta">
          {/* eslint-disable-next-line @next/next/no-img-element */}
          <img src={SITE_ASSETS.iconGradient} className="site-cta-mark" alt="" aria-hidden />
          <h2 className="site-cta-title">{t("pricing.cta_start")}</h2>
          <AuthAwareLink intent="launch" onClick={() => trackLaunch("footer")} className="site-button site-button-primary" style={{ padding: "15px 28px" }}>
            {t("pricing.cta_start")}
          </AuthAwareLink>
        </section>
      </div>
    </>
  );
}

function tierColor(tier: ReturnType<typeof gpuTierBadge>) {
  switch (tier) {
    case "flagship":
      return "var(--gold)";
    case "datacenter":
      return "var(--cyan)";
    case "pro":
      return "var(--violet)";
    default:
      return "var(--green)";
  }
}
