"use client";

import { useState } from "react";
import Image from "next/image";
import Link from "next/link";
import { AuthAwareLink } from "@/components/marketing/auth-aware-link";
import { ArrowRight, Coins, KeyRound, ShieldCheck, ToggleRight, Zap } from "lucide-react";
import { ClientLogo, clientLogoFor } from "@/components/ui/client-logo";
import { CodeBlock } from "@/components/ui/code-block";
import { PixelField } from "@/components/ui/pixel-field";
import { m } from "@/components/marketing/motion";
import { siteIcon } from "@/lib/brand-assets";
import { MCP_CONNECTOR_URL, oneClickInstalls } from "@/lib/mcp";
import { MCP_TOOL_COUNT } from "@/lib/mcp-tool-count";
import { useLocale } from "@/lib/locale";

const fadeUp = {
  hidden: { opacity: 0, y: 24 },
  visible: (i: number) => ({
    opacity: 1,
    y: 0,
    transition: { delay: i * 0.08, duration: 0.5, ease: "easeOut" as const },
  }),
};

const FLOW_STEPS = [
  { key: "discover", prompt: "mcp.landing.flow_prompt_discover" },
  { key: "launch", prompt: "mcp.landing.flow_prompt_launch" },
  { key: "monitor", prompt: "mcp.landing.flow_prompt_monitor" },
] as const;

const BENTO = [
  { key: "discovery", icon: "globe", accent: "cyan" as const },
  { key: "compute", icon: "server", accent: "violet" as const },
  { key: "serverless", icon: "grid", accent: "green" as const },
  { key: "billing", icon: "coins", accent: "gold" as const },
  { key: "guardrails", icon: "shield-check", accent: "gold" as const },
  { key: "monitoring", icon: "activity", accent: "cyan" as const },
] as const;

// Same three checks the guardrails artwork draws: the estimate card, the
// confirm toggle and the scoped key.
const GUARDS = [
  { key: "guard_1", icon: Coins, accent: "gold" },
  { key: "guard_2", icon: ToggleRight, accent: "green" },
  { key: "guard_3", icon: KeyRound, accent: "violet" },
] as const;

/** Renders the literal `confirm:true` as code wherever a translation keeps it. */
function withInlineCode(text: string) {
  const parts = text.split(/(confirm:true)/);
  return parts.map((part, i) =>
    part === "confirm:true" ? <code key={i} className="mcp-guard-code">{part}</code> : part,
  );
}

const AGENT_TABS = [
  { id: "cursor", labelKey: "mcp.landing.agent_cursor" },
  { id: "claude", labelKey: "mcp.landing.agent_claude" },
  { id: "vscode", labelKey: "mcp.landing.agent_vscode" },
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

// MCP client config formats differ by agent: Cursor uses `mcpServers`+`url`,
// Claude Code adds `type: "http"`, and VS Code uses `servers`+`type: "http"`.
// No `headers`: like the one-click installs, the client runs OAuth on first
// connect, so there is no key to create or paste. Token auth for headless use
// is set up in the dashboard, where the token can be shown once.
function mcpConfigSnippet(agentId: string): string {
  const url = MCP_CONNECTOR_URL;
  if (agentId === "vscode") {
    return JSON.stringify({ servers: { xcelsior: { type: "http", url } } }, null, 2);
  }
  if (agentId === "claude") {
    return JSON.stringify({ mcpServers: { xcelsior: { type: "http", url } } }, null, 2);
  }
  return JSON.stringify({ mcpServers: { xcelsior: { url } } }, null, 2);
}

function mcpConfigPath(agentId: string): string {
  if (agentId === "vscode") return ".vscode/mcp.json";
  if (agentId === "claude") return ".mcp.json (project root)";
  return "~/.cursor/mcp.json";
}

export function McpLandingContent() {
  const { t } = useLocale();
  const [agentTab, setAgentTab] = useState<(typeof AGENT_TABS)[number]["id"]>("cursor");

  const configSnippet = mcpConfigSnippet(agentTab);

  return (
    <div className="mcp-particle-page">
      <PixelField position="fixed" className="mcp-particle-field" />
      <div className="mcp-particle-content">
      <section className="site-hero">
        <div className="site-grid-bg" aria-hidden />
        <div className="site-container">
          <div className="site-rails site-hero-rails">
            <m.div initial="hidden" animate="visible" variants={fadeUp} custom={0}>
              <div className="site-pill">
                <span className="site-live-dot" />
                <span>{t("mcp.landing.badge")}</span>
              </div>
              <h1 className="site-hero-title">{t("mcp.landing.headline")}</h1>
              <p className="site-hero-copy">{t("mcp.landing.subheadline")}</p>
              <div className="site-hero-actions">
                <AuthAwareLink intent="mcp" className="site-button site-button-primary">
                  <span>{t("mcp.landing.cta_connect")}</span>
                  <ArrowRight className="site-button-icon" />
                </AuthAwareLink>
                <Link href="#tools" className="site-button site-button-ghost">
                  {t("mcp.landing.cta_tools")}
                </Link>
              </div>
            </m.div>

            <m.div initial="hidden" animate="visible" variants={fadeUp} custom={1} className="site-telemetry-wrap">
              <div className="site-telemetry-card site-hero-visual-card">
                <Image
                  src="/mcp/mcp-agent-dark.svg"
                  alt=""
                  width={640}
                  height={420}
                  priority
                  className="site-hero-illustration site-theme-dark"
                />
                <Image
                  src="/mcp/mcp-agent-light.svg"
                  alt=""
                  width={640}
                  height={420}
                  priority
                  className="site-hero-illustration site-theme-light"
                />
                <div className="site-hero-stat-grid">
                  {/* A fixed fact, not a live count: free GPUs swing between
                      zero and a handful as rentals start and end, and the
                      live view is one click away at /gpu-availability. */}
                  <div className="site-hero-stat-card">
                    <div className="site-kpi-value">{t("mcp.landing.stat_connect_value")}</div>
                    <div className="site-kpi-label">{t("mcp.landing.stat_connect")}</div>
                  </div>
                  <div className="site-hero-stat-card site-hero-stat-card-accent">
                    <div className="site-kpi-value">{MCP_TOOL_COUNT}</div>
                    <div className="site-kpi-label">{t("mcp.landing.stat_tools")}</div>
                  </div>
                </div>
              </div>
            </m.div>
          </div>
        </div>
      </section>

      <div className="site-container">
        <section className="site-rails site-section">
          <SectionMarker code="01" label={t("mcp.landing.problem_tagline")} />
          <div className="site-contrast-grid" style={{ marginTop: 52 }}>
            {(["pain_1", "pain_2", "pain_3"] as const).map((key, index) => (
              <m.article
                key={key}
                variants={fadeUp}
                initial="hidden"
                whileInView="visible"
                viewport={{ once: true }}
                custom={index}
                className="site-contrast-card"
              >
                <p className="site-product-badge">Today</p>
                <p className="site-card-copy">{t(`mcp.landing.${key}`)}</p>
                <div className="site-contrast-divider" />
                <p className="site-product-badge" style={{ color: "var(--cyan)" }}>With Xcelsior</p>
                <p className="site-card-copy" style={{ color: "var(--text-2)" }}>{t(`mcp.landing.solution_${index + 1}`)}</p>
              </m.article>
            ))}
          </div>
        </section>

        <section className="site-rails site-section">
          <SectionMarker code="02" label={t("mcp.landing.flow_title")} />
          <div className="site-flow-grid site-section-flush">
            {FLOW_STEPS.map((step, index) => (
              <m.article
                key={step.key}
                variants={fadeUp}
                initial="hidden"
                whileInView="visible"
                viewport={{ once: true }}
                custom={index}
                className="site-feature-card site-flow-card"
              >
                {/* eslint-disable-next-line @next/next/no-img-element */}
                <img src={`/mcp/flow-${step.key}.dark.svg`} alt="" width={320} height={200} className="site-flow-art site-theme-dark" />
                {/* eslint-disable-next-line @next/next/no-img-element */}
                <img src={`/mcp/flow-${step.key}.light.svg`} alt="" width={320} height={200} className="site-flow-art site-theme-light" />
                <p className="site-product-badge">{t(`mcp.landing.flow_${step.key}`)}</p>
                <p className="site-flow-prompt">&ldquo;{t(step.prompt)}&rdquo;</p>
              </m.article>
            ))}
          </div>
        </section>

        <section id="tools" className="site-rails site-section">
          <SectionMarker code="03" label={t("mcp.landing.bento_title")} />
          <div className="site-bento-grid" style={{ marginTop: 52 }}>
            {BENTO.map((card, index) => (
              <m.article
                key={card.key}
                variants={fadeUp}
                initial="hidden"
                whileInView="visible"
                viewport={{ once: true }}
                custom={index}
                className="site-bento-card"
                data-accent={card.accent}
              >
                <div className="site-bento-head">
                  <div className="site-icon-box">
                    <ThemeIcon name={card.icon} />
                  </div>
                </div>
                <h3 className="site-card-title">{t(`mcp.landing.bento_${card.key}_title`)}</h3>
                <p className="site-card-copy">{t(`mcp.landing.bento_${card.key}_desc`)}</p>
              </m.article>
            ))}
          </div>
        </section>

        <section className="site-rails site-section">
          <SectionMarker code="04" label={t("mcp.landing.guardrails_title")} />
          <m.div
            variants={fadeUp}
            initial="hidden"
            whileInView="visible"
            viewport={{ once: true }}
            custom={0}
            className="mcp-guard"
          >
            <div className="mcp-guard-art">
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <img src="/mcp/cost-guardrails.dark.svg" alt="" width={480} height={290} className="site-theme-dark" />
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <img src="/mcp/cost-guardrails.light.svg" alt="" width={480} height={290} className="site-theme-light" />
            </div>
            <div className="mcp-guard-body">
              <p className="mcp-guard-eyebrow">
                <ShieldCheck aria-hidden />
                {t("mcp.landing.guardrails_eyebrow")}
              </p>
              <h2 className="mcp-guard-title">{t("mcp.landing.guardrails_title")}</h2>
              <p className="mcp-guard-copy">{t("mcp.landing.guardrails_desc")}</p>
              <ul className="mcp-guard-list">
                {GUARDS.map(({ key, icon: Icon, accent }) => (
                  <li key={key} className="mcp-guard-item" data-accent={accent}>
                    <span className="mcp-guard-icon">
                      <Icon aria-hidden />
                    </span>
                    <span>{withInlineCode(t(`mcp.landing.${key}`))}</span>
                  </li>
                ))}
              </ul>
            </div>
          </m.div>
        </section>

        <section className="site-rails site-section">
          <SectionMarker code="05" label={t("mcp.landing.setup_title")} />
          <p className="site-section-copy">{t("mcp.landing.setup_desc")}</p>
          <div className="site-setup-shell">
            <CodeBlock
              filename={t("mcp.landing.setup_url_label")}
              code={MCP_CONNECTOR_URL}
              language="text"
              className="site-marketing-code"
            />
            <p className="site-setup-note">{t("mcp.landing.setup_config_note")}</p>
            <div className="site-tab-list" role="tablist" aria-label={t("mcp.landing.setup_title")}>
              {AGENT_TABS.map((tab) => (
                <button
                  key={tab.id}
                  type="button"
                  onClick={() => setAgentTab(tab.id)}
                  className="site-tab"
                  data-active={agentTab === tab.id}
                  role="tab"
                  aria-selected={agentTab === tab.id}
                >
                  <ClientLogo name={tab.id} size={18} />
                  <span>{t(tab.labelKey)}</span>
                </button>
              ))}
            </div>
            <CodeBlock filename={mcpConfigPath(agentTab)} code={configSnippet} className="site-marketing-code" />
            <p className="site-setup-note">{t("mcp.landing.setup_token_note")}</p>
            <div className="site-hero-actions" style={{ marginTop: 4 }}>
              <AuthAwareLink intent="mcp" className="site-button site-button-primary">
                {t("mcp.landing.setup_cta")}
              </AuthAwareLink>
              {oneClickInstalls()
                .filter((item): item is typeof item & { href: string } => Boolean(item.href))
                .map((item) => (
                  <a key={item.id} href={item.href} className="site-button site-button-ghost">
                    {clientLogoFor(item.id) ? <ClientLogo name={clientLogoFor(item.id)!} size={16} className="site-button-logo" /> : null}
                    <span>Install in {item.label}</span>
                  </a>
                ))}
            </div>
          </div>

          {/* Fallback path for agents that speak no MCP at all — the skill drives
              the REST API through the SDK instead, so it needs no client support. */}
          <div className="site-callout site-callout-violet" style={{ marginTop: 32 }}>
            <h2 className="site-callout-title">{t("mcp.landing.skill_title")}</h2>
            <p className="site-callout-copy">{t("mcp.landing.skill_desc")}</p>
            <CodeBlock
              filename="terminal"
              code="npx skills add xcelsior-gpu/skill"
              className="site-marketing-code"
            />
            <p className="site-callout-copy">{t("mcp.landing.skill_note")}</p>
          </div>
        </section>

        <section className="site-rails site-cta">
          <h2 className="site-cta-title">{t("mcp.landing.footer_line")}</h2>
          <Link href="/gpu-availability" className="site-button site-button-primary" style={{ padding: "15px 28px" }}>
            <span>{t("mcp.landing.footer_cta")}</span>
            <Zap className="site-button-icon" />
          </Link>
        </section>
      </div>
      </div>
    </div>
  );
}
