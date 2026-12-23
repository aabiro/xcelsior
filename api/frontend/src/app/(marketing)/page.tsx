"use client";

import { ArrowRight } from "lucide-react";
import Link from "next/link";
import { AuthAwareLink } from "@/components/marketing/auth-aware-link";
import { SITE_ASSETS, siteIcon } from "@/lib/brand-assets";
import { SITE_DESCRIPTION } from "@/lib/site-copy";
import { useLocale } from "@/lib/locale";
import { formatFromPrice, useLiveMarket } from "@/lib/live-market";
import { formatEpochDate } from "@/lib/format-units";

const kpis = [
  ["home.stat_price_kicker", "home.stat_price"],
  ["home.stat_agents_kicker", "home.stat_agents"],
  ["home.stat_ai_kicker", "home.stat_ai"],
] as const;

const values = [
  ["01", "home.val_agents_title", "home.val_agents_desc"],
  ["02", "home.val_pricing_title", "home.val_pricing_desc"],
] as const;

const features = [
  ["gpu", "home.feat_marketplace_title", "home.feat_marketplace_desc"],
  ["shield-check", "home.feat_trust_title", "home.feat_trust_desc"],
  ["activity", "home.feat_telemetry_title", "home.feat_telemetry_desc"],
  ["bolt", "home.feat_serverless_title", "home.feat_serverless_desc"],
  ["dollar", "home.feat_kept_title", "home.feat_kept_desc"],
  ["sparkle", "home.feat_ai_title", "home.feat_ai_desc"],
] as const;

// What Xcelsior offers, stated on its own. No competitor is named or priced
// here: a public comparison is a claim that has to hold for every rival at
// every moment (billing rules, "Legal limits on price claims").
const glanceRows = [
  ["home.cmp_agents", "home.cmp_agents_x"],
  ["home.cmp_kept", "home.cmp_kept_x"],
  ["home.cmp_verification", "home.cmp_verification_x"],
  ["home.cmp_ai", "home.cmp_ai_x"],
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

// The service this page describes, for search engines. Rates are not repeated
// here: the pricing page carries each GPU model's offer from the rate card.
const serviceJsonLd = {
  "@context": "https://schema.org",
  "@type": "Service",
  name: "Xcelsior GPU rental",
  serviceType: "GPU rental marketplace",
  description: SITE_DESCRIPTION,
  url: "https://xcelsior.ca",
  provider: { "@id": "https://xcelsior.ca/#organization" },
};

function SectionMarker({ code, label }: { code: string; label: string }) {
  return (
    <div className="site-marker">
      <span className="site-marker-code">[ {code} ]</span>
      <span className="site-marker-line" />
      <h2 className="site-marker-label">{label}</h2>
    </div>
  );
}

export default function HomePage() {
  const { t, locale } = useLocale();
  // From live supply, never a fixed price. The hero card shows the cheapest
  // GPU on a verified host (any host when none is verified); the price KPI
  // is the cheapest GPU a renter can launch now.
  const market = useLiveMarket();
  const live = market.state === "ready" ? market.featured : null;
  const priceKpi =
    market.state === "ready"
      ? t("home.stat_price", { price: formatFromPrice(market.cheapest.pricePerHour) })
      : t("home.stat_price_fallback");

  return (
    <>
      <script type="application/ld+json" dangerouslySetInnerHTML={{ __html: JSON.stringify(serviceJsonLd) }} />
      <section className="site-hero">
        <div className="site-grid-bg" aria-hidden />
        <div className="site-container">
          <div className="site-rails site-hero-rails">
            <div style={{ animation: "heroUp .7s ease both" }}>
              <div className="site-pill">
                <span className="site-live-dot" />
                <span>{t("home.badge")}</span>
              </div>
              <h1 className="site-hero-title">
                {t("home.hero_line1")}
                <br />
                {t("home.hero_line2")} <span className="site-gradient-text">{t("home.hero_accent")}</span>
              </h1>
              <p className="site-hero-copy">{t("home.hero_desc")}</p>
              <div className="site-hero-actions">
                <AuthAwareLink intent="launch" className="site-button site-button-primary">
                  {t("home.cta_start")}
                </AuthAwareLink>
                <Link href="/pricing" className="site-button site-button-ghost">
                  {t("home.cta_pricing")}
                </Link>
              </div>
            </div>

            <div className="site-telemetry-wrap" aria-label="Live GPU market preview">
              <div className="site-telemetry-card">
                <div className="site-telemetry-head">
                  <div className="site-telemetry-model">
                    <span className="site-telemetry-mark">
                      {/* eslint-disable-next-line @next/next/no-img-element */}
                      <img src={SITE_ASSETS.iconGradient} style={{ width: 20, height: 20 }} alt="" aria-hidden />
                    </span>
                    <div>
                      <div className="site-mono" style={{ color: "var(--text)", fontSize: 13, fontWeight: 600 }} data-testid="live-gpu-model">
                        {live ? live.gpuModel : market.state === "loading" ? t("home.live_loading") : t("home.live_none")}
                      </div>
                      <div className="site-mono" style={{ color: "var(--text-4)", fontSize: 11 }}>
                        {live ? `${live.vramGb} GB VRAM` : "\u00a0"}
                      </div>
                    </div>
                  </div>
                  {live && (
                    <span className="site-live-badge">
                      <span className="site-live-dot" />
                      Live
                    </span>
                  )}
                </div>

                {live && (
                  [
                    [t("home.live_available"), t("home.live_available_value", { count: live.available }), live.available > 0 ? "100%" : "0%"],
                    [
                      t("home.live_verified"),
                      t("home.live_verified_value", { verified: live.verifiedHosts, hosts: live.hosts }),
                      live.hosts ? `${Math.round((live.verifiedHosts / live.hosts) * 100)}%` : "0%",
                    ],
                    [
                      t("home.live_benchmarked"),
                      live.latestBenchmarkAt ? formatEpochDate(live.latestBenchmarkAt, locale) : t("home.live_never"),
                      null,
                    ],
                  ] as const
                ).map(([label, value, width]) => (
                  <div key={label} className="site-meter">
                    <div className="site-meter-label">
                      <span style={{ color: "var(--text-4)" }}>{label}</span>
                      <span style={{ color: "var(--text-2)" }}>{value}</span>
                    </div>
                    {width !== null && (
                      <div className="site-meter-track">
                        <div className="site-meter-bar" style={{ width }} />
                      </div>
                    )}
                  </div>
                ))}

                <div className="site-telemetry-price">
                  {live ? (
                    <div className="site-telemetry-price-copy">
                      <div className="site-telemetry-price-kicker">{t("home.live_ondemand", { model: live.gpuModel })}</div>
                      <div className="site-telemetry-price-value" data-testid="live-gpu-price">
                        {formatFromPrice(live.pricePerHour)}<span className="site-telemetry-price-unit">/hr</span>
                      </div>
                    </div>
                  ) : (
                    <div className="site-telemetry-price-copy">
                      <Link href="/gpu-availability" className="site-telemetry-price-kicker" style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>{t("home.live_see")} <ArrowRight size="1em" style={{ flexShrink: 0 }} aria-hidden /></Link>
                    </div>
                  )}
                  <AuthAwareLink intent="launch" className="site-telemetry-action">
                    {t("gpus.deploy")} <ArrowRight size="1em" style={{ flexShrink: 0 }} aria-hidden />
                  </AuthAwareLink>
                </div>
              </div>
            </div>
          </div>

          <div className="site-rails site-kpi-strip">
            {kpis.map(([kicker, label]) => (
              <div key={label} className="site-kpi">
                <div className="site-kpi-label">{t(kicker)}</div>
                <div className="site-kpi-value">{label === "home.stat_price" ? priceKpi : t(label)}</div>
              </div>
            ))}
          </div>
        </div>
      </section>

      <div className="site-container">
        <section className="site-rails site-section">
          <SectionMarker code="01" label={t("home.why_title")} />
          <p className="site-section-copy">{t("home.why_desc")}</p>
          <div className="site-value-grid" style={{ marginTop: 54, gridTemplateColumns: "repeat(2, 1fr)" }}>
            {values.map(([number, title, desc]) => (
              <article key={title} className="site-value-card">
                <div className="site-number-badge">{number}</div>
                <h3 className="site-card-title">{t(title)}</h3>
                <p className="site-card-copy">{t(desc)}</p>
              </article>
            ))}
          </div>
        </section>

        <section className="site-rails site-section" style={{ paddingBottom: 0 }}>
          <SectionMarker code="02" label={t("home.built_title")} />
          <div className="site-feature-grid site-section-flush">
            {features.map(([icon, title, desc]) => (
              <article key={title} className="site-feature-card">
                <div className="site-icon-box">
                  <ThemeIcon name={icon} />
                </div>
                <h3 className="site-card-title">{t(title)}</h3>
                <p className="site-card-copy">{t(desc)}</p>
              </article>
            ))}
          </div>
        </section>

        <section className="site-rails site-section">
          <SectionMarker code="03" label={t("home.compare_title")} />
          <div className="site-table-wrap" style={{ marginTop: 36 }}>
            <table className="site-table">
              <thead>
                <tr>
                  <th>{t("home.compare_feature")}</th>
                  <th className="site-table-head-x">{t("home.compare_xcelsior")}</th>
                </tr>
              </thead>
              <tbody>
                {glanceRows.map(([feature, xcelsior]) => (
                  <tr key={feature}>
                    <td className="site-table-feature">{t(feature)}</td>
                    <td className="site-table-x">{t(xcelsior)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>

        <section className="site-rails site-cta">
          {/* eslint-disable-next-line @next/next/no-img-element */}
          <img src={SITE_ASSETS.iconGradient} className="site-cta-mark" alt="" aria-hidden />
          <div className="site-eyebrow site-cta-eyebrow">{t("home.cta_eyebrow")}</div>
          <h2 className="site-cta-title">
            {t("home.cta_title_1")} <span className="site-gradient-text">{t("home.cta_title_2")}</span>
          </h2>
          <p className="site-section-copy" style={{ marginBottom: 28 }}>{t("home.cta_desc")}</p>
          <AuthAwareLink intent="start" className="site-button site-cta-button">
            {t("home.cta_button")}
          </AuthAwareLink>
        </section>
      </div>
    </>
  );
}
