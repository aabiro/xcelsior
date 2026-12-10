"use client";

/**
 * 05 Protection: five layers around a job, each with one line of proof from
 * the worker's own report, drawn as a shield that draws itself the first time
 * it is on screen. It never claims a host cannot see a job: hosts own the
 * hardware. A partner page reuses it with the partner's fleet-wide proof.
 */
import { useId, useRef, useState } from "react";
import Link from "next/link";
import {
  ArrowRight,
  Box,
  CircleAlert,
  Check,
  Cpu,
  EyeOff,
  FileCheck,
  Flag,
  Info,
  Layers,
  Lock,
  Minus,
  RotateCcw,
  ShieldAlert,
  ShieldCheck,
  Timer,
  UserCheck,
  type LucideIcon,
} from "lucide-react";
import type { PublicProfile } from "@/lib/profile-api";
import { useLocale } from "@/lib/locale";
import { ObfuscationSafeMailto } from "@/components/marketing/ObfuscationSafeMailto";
import { fmtMonthDay, fmtNumber, grad, rgba, useReducedMotion, useSeen, type UiLocale } from "../record/kit";
import { LAYER_SCALE, protectionView, shieldPath, type LayerView } from "./shield";
import "../record/pgx.css";
import "./protection.css";

export { protectionView, shieldPath } from "./shield";

/** The docs page that explains the checks behind these layers. */
export const VERIFICATION_DOCS_URL = "https://docs.xcelsior.ca/security";
/** No partner directory exists yet; the pricing page is where a facility starts. */
export const PARTNER_LINK = "/pricing";
const SUPPORT_EMAIL = "support@xcelsior.ca";

const LAYER_ICON: Record<LayerView["key"], LucideIcon> = {
  hardware: Cpu,
  stack: Layers,
  worker: FileCheck,
  container: Box,
  volumes: Lock,
};

export function ProtectionSection({
  profile,
  code,
  variant,
}: {
  profile: PublicProfile;
  code?: string;
  variant?: "host" | "partner";
}) {
  const { t, displayLocale } = useLocale();
  const locale = displayLocale as UiLocale;
  const root = useRef<HTMLElement>(null);
  const reduce = useReducedMotion();
  const { armed, seen } = useSeen(root);
  const [hot, setHot] = useState(-1);
  const uid = useId().replace(/:/g, "");
  if (!profile.protection) return null;

  const kind = variant ?? (profile.kind === "partner" ? "partner" : "host");
  const view = protectionView(profile.protection);
  const warn = view.anyDue;
  const isOwner = profile.is_owner;
  const date = (iso: string | null) => fmtMonthDay(iso, locale);
  const title = (l: LayerView) => t(`profile.protection.layer_${l.key}`);
  const hint = (l: LayerView) =>
    l.status === "due" ? t("profile.protection.due_hint") : t(`profile.protection.layer_${l.key}_s`);
  const proof = (l: LayerView) => l.proof.map((p) => t(p.key, p.vars)).join(" · ");
  const state = (l: LayerView) => {
    if (l.status === "due") return t("profile.protection.state_due");
    if (l.status === "unknown") return t("profile.protection.state_unknown");
    if (l.every === "job") return t("profile.protection.state_every_job");
    if (l.every === "volume") return t("profile.protection.state_every_volume");
    return l.checkedAt ? date(l.checkedAt) : t("profile.protection.state_ok");
  };

  const countA = warn
    ? t("profile.protection.count_due", { n: view.due })
    : view.allOk
      ? t("profile.protection.count_ok")
      : t("profile.protection.count_unknown", { n: view.unknown });
  const countB = warn
    ? t("profile.protection.recheck")
    : view.checkedAt
      ? t("profile.protection.checked", { date: date(view.checkedAt) })
      : "";
  const aria = t("profile.protection.aria", {
    layers: view.layers
      .map((l) => title(l).toLowerCase() + (l.status === "due" ? ` (${t("profile.protection.state_due").toLowerCase()})` : ""))
      .join(", "),
    n: view.ok,
  });

  const sla = profile.facts.sla_target_pct;
  const strip = [
    { key: "limit", icon: Timer, t: t("profile.protection.strip_limit"), s: t("profile.protection.strip_limit_s"), c: ["#7ff0ff", "#1e7bff"] },
    sla != null
      ? { key: "sla", icon: RotateCcw, t: t("profile.protection.strip_sla"), s: t("profile.protection.strip_sla_s", { pct: fmtNumber(sla, locale, sla % 1 ? 1 : 0) }), c: ["#6ee7b7", "#0e9f96"] }
      : null,
    { key: "data", icon: EyeOff, t: t("profile.protection.strip_data"), s: t("profile.protection.strip_data_s"), c: ["#c9b2ff", "#7c3aed"] },
    { key: "agents", icon: UserCheck, t: t("profile.protection.strip_agents"), s: t("profile.protection.strip_agents_s"), c: ["#ffd27a", "#ff9f43"] },
  ].filter((x): x is NonNullable<typeof x> => x !== null);

  const shgCls = ["pgx-shg", armed && !reduce ? "armed" : "", seen || reduce ? "seen" : ""].filter(Boolean).join(" ");
  const KickerIcon = warn ? ShieldAlert : ShieldCheck;
  const kc = warn ? "var(--pg-gold)" : "var(--pg-mint)";
  const core1 = warn ? "#fde68a" : "#6ee7b7";
  const core2 = warn ? "#ff9f43" : "#0e9f96";
  const lc = (l: LayerView) => (l.status === "due" ? "var(--lwarn)" : `var(--l${l.index})`);
  const subject = encodeURIComponent(t("profile.protection.report_subject", { handle: profile.handle }));

  return (
    <section
      ref={root}
      id="protection"
      className="pgx pgx-prot"
      data-tour="protection"
      aria-labelledby={`pgx-prot-${uid}`}
      data-state={warn ? "due" : view.allOk ? "ok" : "partial"}
    >
      <div className="pgx-mono pgx-sl">
        <b>[ {code ?? (kind === "partner" ? "03" : "05")} ]</b>
        <i />
        {t("profile.protection.label")}
      </div>

      <div className={`pgx-prot-edge${warn ? " is-warn" : ""}`}>
        <div className="pgx-prot-card">
          <div className={shgCls}>
            <div>
              <svg viewBox="0 0 360 410" width="100%" role="img" aria-label={aria} data-testid="shield">
                <defs>
                  <clipPath id={`shClip-${uid}`}>
                    <path d={shieldPath(1)} />
                  </clipPath>
                  <clipPath id={`shCoreClip-${uid}`}>
                    <path d={shieldPath(0.24)} />
                  </clipPath>
                  <linearGradient id={`shCore-${uid}`} x1="0" y1="0" x2="1" y2="1">
                    <stop offset="0" stopColor={core1} />
                    <stop offset="1" stopColor={core2} />
                  </linearGradient>
                  <linearGradient id={`shScan-${uid}`} x1="0" y1="0" x2="0" y2="1">
                    <stop offset="0" stopColor="#7ff0ff" stopOpacity="0" />
                    <stop offset="0.85" stopColor="#7ff0ff" stopOpacity="0.22" />
                    <stop offset="1" stopColor="#ffffff" stopOpacity="0.55" />
                  </linearGradient>
                  <radialGradient id={`shGlow-${uid}`}>
                    <stop offset="0" stopColor={core1} stopOpacity="0.45" />
                    <stop offset="1" stopColor={core1} stopOpacity="0" />
                  </radialGradient>
                </defs>
                <ellipse cx="180" cy="398" rx="150" ry="11" fill={`url(#shGlow-${uid})`} />
                <circle cx="180" cy="200" r="170" fill={`url(#shGlow-${uid})`} opacity="0.55" style={{ pointerEvents: "none" }} />
                {view.layers.map((l) => {
                  const on = hot === l.index;
                  const dim = hot >= 0 && !on;
                  const k = LAYER_SCALE[l.index];
                  const cls = ["lay", l.status === "due" ? "warn" : "", on ? "hot" : dim ? "dim" : ""].filter(Boolean).join(" ");
                  return (
                    <g
                      key={l.key}
                      className={cls}
                      data-layer={l.key}
                      style={{ ["--lc" as string]: lc(l), ["--d" as string]: `${150 + l.index * 170}ms` }}
                      onMouseEnter={() => setHot(l.index)}
                      onMouseLeave={() => setHot(-1)}
                    >
                      <title>{`${title(l)}: ${hint(l)}`}</title>
                      <path
                        d={shieldPath(k)}
                        pathLength={1}
                        strokeWidth={on ? 3.2 : 2}
                        strokeLinejoin="round"
                        style={{
                          stroke: "var(--lc)",
                          fill: `color-mix(in srgb, var(--lc) ${on ? 24 : (4 + l.index * 2.8).toFixed(1)}%, transparent)`,
                        }}
                      />
                      <text
                        className="lnum"
                        x={(180 + 140 * (k - 0.0775)).toFixed(1)}
                        y={(205 - 135 * k + 30).toFixed(1)}
                        textAnchor="middle"
                        style={{ fill: "var(--lc)" }}
                      >
                        {`0${l.index + 1}`}
                      </text>
                    </g>
                  );
                })}
                <g clipPath={`url(#shClip-${uid})`} style={{ pointerEvents: "none" }}>
                  <rect className="scan" x="20" y="-70" width="320" height="70" fill={`url(#shScan-${uid})`} />
                </g>
                <path className="ping" d={shieldPath(0.24)} fill="none" stroke={core1} strokeWidth="2" style={{ pointerEvents: "none" }} />
                <g className="core" style={{ filter: `drop-shadow(0 0 16px ${rgba(warn ? "#ffbf5e" : "#34d399", 0.65)})`, pointerEvents: "none" }}>
                  <path d={shieldPath(0.24)} fill={`url(#shCore-${uid})`} stroke="rgba(255,255,255,0.65)" strokeWidth="1.5" strokeLinejoin="round" />
                  <ellipse cx="180" cy="168" rx="58" ry="30" fill="#ffffff" opacity="0.22" clipPath={`url(#shCoreClip-${uid})`} />
                  <path
                    d={warn ? "M180 189v18M180 219v1" : "M166 205l10 10 19-21"}
                    fill="none"
                    stroke="#ffffff"
                    strokeWidth="5.5"
                    strokeLinecap="round"
                    strokeLinejoin="round"
                  />
                </g>
              </svg>
              <div className="pgx-prot-count">
                <span className={`pgx-clip pgx-prot-n${warn ? " is-warn" : ""}`} data-testid="shield-count">
                  {view.ok}
                  <small>/5</small>
                </span>
                <span className="pgx-mono pgx-prot-countlab">
                  <span style={{ color: kc, fontWeight: 700 }}>{countA}</span>
                  {countB ? <span>{countB}</span> : null}
                </span>
              </div>
            </div>

            <div style={{ minWidth: 0 }}>
              <div className="pgx-mono pgx-prot-kicker" style={{ color: kc }}>
                <KickerIcon size={14} strokeWidth={2.2} aria-hidden="true" />
                {kind === "partner" ? t("profile.protection.kicker_partner") : t("profile.protection.kicker")}
              </div>
              <h2 id={`pgx-prot-${uid}`} className="pgx-prot-title">
                <span>{t("profile.protection.title_a")}</span>
                {isOwner ? t("profile.protection.title_owner") : t("profile.protection.title_visitor")}
              </h2>
              <div className="pgx-prot-rows">
                {view.layers.map((l) => {
                  const on = hot === l.index;
                  const dim = hot >= 0 && !on;
                  const Icon = LAYER_ICON[l.key];
                  const StIcon = l.status === "due" ? CircleAlert : l.status === "unknown" ? Minus : Check;
                  return (
                    <div
                      key={l.key}
                      className={`pgx-shrow${on ? " hot" : dim ? " dim" : ""}`}
                      tabIndex={0}
                      title={hint(l)}
                      data-row={l.key}
                      onMouseEnter={() => setHot(l.index)}
                      onMouseLeave={() => setHot(-1)}
                      onFocus={() => setHot(l.index)}
                      onBlur={() => setHot(-1)}
                      style={{ ["--lc" as string]: lc(l), ["--d" as string]: `${350 + l.index * 110}ms` }}
                    >
                      <span className="pgx-mono pgx-shrow-n">{`0${l.index + 1}`}</span>
                      <span className="pgx-shrow-icon">
                        <Icon size={19} strokeWidth={1.9} aria-hidden="true" />
                      </span>
                      <span className="pgx-shrow-text">
                        <span className="pgx-shrow-t">{title(l)}</span>
                        <span className="pgx-mono pgx-shrow-ev">{proof(l)}</span>
                      </span>
                      <span className={`pgx-mono pgx-shrow-state${l.status === "due" ? " is-due" : l.status === "unknown" ? " is-unknown" : ""}`}>
                        <StIcon size={14} strokeWidth={2.4} aria-hidden="true" />
                        {state(l)}
                      </span>
                    </div>
                  );
                })}
              </div>
            </div>
          </div>

          <div className="pgx-prot-stripwrap">
            <div className="pgx-mono pgx-prot-striphead">{t("profile.protection.strip_head")}</div>
            <div className="pgx-prot-strip">
              {strip.map((g) => {
                const Icon = g.icon;
                return (
                  <div key={g.key} className="pgx-shtile">
                    <span
                      className="pgx-shtile-icon"
                      style={{ background: grad(g.c[0], g.c[1]), boxShadow: `0 8px 18px ${rgba(g.c[1], 0.4)}, inset 0 1px 0 rgba(255,255,255,0.35)` }}
                    >
                      <Icon size={17} strokeWidth={2} aria-hidden="true" />
                    </span>
                    <span style={{ display: "flex", flexDirection: "column", gap: 4, minWidth: 0 }}>
                      <span className="pgx-shtile-t">{g.t}</span>
                      <span className="pgx-mono pgx-shtile-s">{g.s}</span>
                    </span>
                  </div>
                );
              })}
            </div>
          </div>

          <div className="pgx-mono pgx-shfoot">
            {kind === "host" ? (
              <Link href={PARTNER_LINK} className="is-partner">
                {t("profile.protection.partner_link")}
                <ArrowRight size={12} strokeWidth={2.2} aria-hidden="true" />
              </Link>
            ) : null}
            <span className="pgx-shfoot-end">
              {isOwner ? (
                <a href={VERIFICATION_DOCS_URL} target="_blank" rel="noopener noreferrer">
                  <Info size={13} strokeWidth={2} aria-hidden="true" />
                  {t("profile.protection.how_verification")}
                </a>
              ) : (
                <ObfuscationSafeMailto href={`mailto:${SUPPORT_EMAIL}?subject=${subject}`}>
                  <Flag size={13} strokeWidth={2} aria-hidden="true" />
                  {t("profile.protection.report")}
                </ObfuscationSafeMailto>
              )}
            </span>
          </div>
        </div>
      </div>
    </section>
  );
}

export default ProtectionSection;
