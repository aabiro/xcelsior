"use client";

import Link from "next/link";
import { AuthAwareLink } from "@/components/marketing/auth-aware-link";
import { SITE_ASSETS, siteIcon } from "@/lib/brand-assets";
import { useLocale } from "@/lib/locale";

const values = [
  { icon: "server", title: "about.val_tech_title", desc: "about.val_tech_desc" },
  { icon: "bolt", title: "about.val_infra_title", desc: "about.val_infra_desc" },
  { icon: "globe", title: "about.val_price_title", desc: "about.val_price_desc" },
  { icon: "users", title: "about.val_community_title", desc: "about.val_community_desc" },
] as const;

// One entry per step, in order. A date label shows once, on the first step
// with it. Dates come from the company record and the git history: founded
// 2026-02-08 (first commit 2026-02-09), incorporation 2026-06-06, serverless GA with live billing
// 2026-06-08, hosted MCP server 2026-06-16, Slurm lab validation 2026-11-07,
// Xcelsior MCP post 2026-11-11. Nothing here may predate February 2026.
const milestones = [
  { whenKey: "about.journey_2026_02", textKey: "about.journey_2026_02_start" },
  { whenKey: "about.journey_2026_06", textKey: "about.journey_2026_06_inc" },
  { whenKey: "about.journey_2026_06_08", textKey: "about.journey_2026_06_serverless" },
  { whenKey: "about.journey_2026_06_16", textKey: "about.journey_2026_06_mcp" },
  { whenKey: "about.journey_2026_11", textKey: "about.journey_2026_11_mcp" },
  { whenKey: "about.journey_2026_11", textKey: "about.journey_2026_11_slurm" },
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
      <span>{label}</span>
    </div>
  );
}

export function AboutContent() {
  const { t } = useLocale();

  return (
    <>
      <section className="site-hero">
        <div className="site-grid-bg" aria-hidden />
        <div className="site-container">
          <div className="site-rails site-hero-rails" style={{ gridTemplateColumns: "1fr" }}>
            <div style={{ animation: "heroUp .7s ease both" }}>
              <div className="site-pill">
                <span className="site-live-dot" />
                <span>{t("about.badge")}</span>
              </div>
              <h1 className="site-hero-title">
                {t("about.title").split(/(built differently|conçu différemment)/i).map((part, i) =>
                  /built differently|conçu différemment/i.test(part) ? (
                    <span key={i} className="site-gradient-text">{part}</span>
                  ) : (
                    <span key={i}>{part}</span>
                  ),
                )}
              </h1>
              <p className="site-hero-copy" style={{ maxWidth: 640 }}>{t("about.subtitle")}</p>
            </div>
          </div>
        </div>
      </section>

      <div className="site-container">
        <section className="site-rails site-section">
          <div className="site-callout">
            <h2 className="site-callout-title">{t("about.mission_title")}</h2>
            <p className="site-callout-copy">{t("about.mission_p1")}</p>
          </div>
        </section>

        <section className="site-rails site-section" style={{ paddingBottom: 0 }}>
          <SectionMarker code="01" label={t("about.values_title")} />
          <div className="site-foundation-grid site-section-flush">
            {values.map((value) => (
              <article key={value.title} className="site-foundation-card">
                <div className="site-icon-box">
                  <ThemeIcon name={value.icon} />
                </div>
                <h3 className="site-card-title">{t(value.title)}</h3>
                <p className="site-card-copy">{t(value.desc)}</p>
              </article>
            ))}
          </div>
        </section>

        <section className="site-rails site-section">
          <SectionMarker code="02" label={t("about.journey_title")} />
          <div className="site-timeline">
            {milestones.map((m, i) => (
              <div key={m.textKey} className="site-timeline-item">
                <span className="site-timeline-dot" />
                {(i === 0 || milestones[i - 1].whenKey !== m.whenKey) && (
                  <span className="site-timeline-year">{t(m.whenKey)}</span>
                )}
                <p className="site-timeline-copy">{t(m.textKey)}</p>
              </div>
            ))}
          </div>
        </section>

        <section className="site-rails site-cta">
          {/* eslint-disable-next-line @next/next/no-img-element */}
          <img src={SITE_ASSETS.iconGradient} className="site-cta-mark" alt="" aria-hidden />
          <h2 className="site-cta-title">{t("about.cta_title")}</h2>
          <p className="site-section-copy" style={{ marginBottom: 28 }}>{t("about.cta_desc")}</p>
          <AuthAwareLink intent="start" className="site-button site-button-primary" style={{ padding: "15px 28px" }}>
            {t("about.cta_button")}
          </AuthAwareLink>
        </section>
      </div>
    </>
  );
}
