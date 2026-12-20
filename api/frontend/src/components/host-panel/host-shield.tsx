"use client";

/**
 * The seven verification checks as a shield, outermost first, drawn like the
 * profile's protection shield (features/profile/protection): a passed layer
 * green, a failed layer a red band, a layer with no reading neutral. Choosing
 * a layer (the shield or its row) shows what it proves, what was measured and
 * what was needed; a failed one opens its red alert with the fix.
 */
import { useId, useRef, useState } from "react";
import {
  Check,
  CircleAlert,
  Cpu,
  Gauge,
  Lock,
  MemoryStick,
  Minus,
  Network,
  ShieldAlert,
  ShieldCheck,
  ShieldQuestion,
  Thermometer,
  Wifi,
  type LucideIcon,
} from "lucide-react";
import { shieldPath } from "@/features/profile/protection/shield";
import { useReducedMotion, useSeen } from "@/features/profile/record/kit";
import { useLocale } from "@/lib/locale";
import { shieldLayerState, shieldSummary, type HostIssue, type HostLayer } from "@/lib/host-panel";
import { IssueCard } from "./issue-card";
import "@/features/profile/record/pgx.css";
import "@/features/profile/protection/protection.css";
import "./host-shield.css";

/** Seven layers from the outer shield in to the core, evenly spaced. */
export const HOST_LAYER_SCALE = [1, 0.89, 0.78, 0.67, 0.56, 0.45, 0.34];

const LAYER_ICON: Record<string, LucideIcon> = {
  gpu_identity: Cpu,
  cuda_readiness: Gauge,
  pcie_bandwidth: Network,
  thermal_stability: Thermometer,
  network_quality: Wifi,
  allocatable_vram: MemoryStick,
  security_posture: Lock,
};

/** The element id of a machine's open shield alert. */
export function shieldFixId(hostId: string): string {
  return `hpx-fix-${hostId.replace(/[^A-Za-z0-9_-]/g, "-")}`;
}

export function HostShield({
  layers,
  hostName,
  checking,
  focusCode,
  focusNonce,
  detailId,
  onAction,
  actionBusy,
  actionDisabledReason,
}: {
  layers: HostLayer[];
  hostName: string;
  checking: boolean;
  /** A layer or issue code to open first (a ?issue= link). */
  focusCode?: string | null;
  /** Changes each time the owner asks for a layer's fix: it opens again even if another layer was chosen. */
  focusNonce?: number;
  /** The id of the open layer's alert, for links that bring it into view. */
  detailId?: string;
  onAction?: (issue: HostIssue) => void;
  actionBusy?: boolean;
  actionDisabledReason?: (issue: HostIssue) => string | undefined;
}) {
  const { t } = useLocale();
  const root = useRef<HTMLDivElement>(null);
  const reduce = useReducedMotion();
  const { armed, seen } = useSeen(root);
  const uid = useId().replace(/:/g, "");
  const summary = shieldSummary(layers);
  const [hot, setHot] = useState(-1);
  const focusIndex = focusCode ? layers.findIndex((l) => l.code === focusCode) : -1;
  // A new check can fail a different layer; the shield follows the first
  // failed one (or the linked one) until the owner chooses a layer.
  const [chosen, setChosen] = useState<number | null>(null);
  const [nonce, setNonce] = useState(focusNonce);
  if (nonce !== focusNonce) {
    setNonce(focusNonce);
    setChosen(null);
  }
  const selected = chosen ?? (focusIndex >= 0 ? focusIndex : summary.firstFailed);

  const failed = summary.failed > 0;
  const allOk = summary.ok === summary.total && summary.total > 0;
  const KickerIcon = failed ? ShieldAlert : allOk ? ShieldCheck : ShieldQuestion;
  const kc = failed ? "var(--hfail)" : allOk ? "var(--pg-mint)" : "var(--pg-muted)";
  const core1 = failed ? "#ffb4b4" : allOk ? "#6ee7b7" : "#cbd5e1";
  const core2 = failed ? "#e11d48" : allOk ? "#0e9f96" : "#64748b";
  const lc = (index: number) => {
    const state = shieldLayerState(layers[index]?.status);
    return state === "fail" ? "var(--hfail)" : state === "none" ? "var(--hnone)" : `var(--hl${index})`;
  };
  const choose = (index: number) => setChosen(selected === index ? -1 : index);
  const stateWord = (layer: HostLayer) => {
    const state = shieldLayerState(layer.status);
    if (state === "fail") return t("dash.hostpanel.layer_failed");
    if (state === "none") return checking ? t("dash.hostpanel.layer_checking") : t("dash.hostpanel.layer_none");
    return t("dash.hostpanel.layer_passed");
  };
  const shgCls = ["pgx-shg", armed && !reduce ? "armed" : "", seen || reduce ? "seen" : ""].filter(Boolean).join(" ");
  const current = selected >= 0 ? layers[selected] : null;
  const aria = t("dash.hostpanel.shield_aria", {
    ok: summary.ok,
    total: summary.total,
    failed: layers
      .filter((l) => shieldLayerState(l.status) === "fail")
      .map((l) => l.name)
      .join(", ") || t("dash.hostpanel.none"),
  });

  return (
    <section ref={root} className="pgx pgx-prot hpx-shield" aria-labelledby={`hpx-shield-${uid}`} data-testid="host-shield" data-state={failed ? "fail" : allOk ? "ok" : "partial"}>
      <div className={`pgx-prot-edge${failed ? " is-fail" : ""}`}>
        <div className="pgx-prot-card">
          <div className={shgCls}>
            <div>
              <svg viewBox="0 0 360 410" width="100%" role="img" aria-label={aria}>
                <defs>
                  <clipPath id={`hshClip-${uid}`}>
                    <path d={shieldPath(1)} />
                  </clipPath>
                  <linearGradient id={`hshCore-${uid}`} x1="0" y1="0" x2="1" y2="1">
                    <stop offset="0" stopColor={core1} />
                    <stop offset="1" stopColor={core2} />
                  </linearGradient>
                  <linearGradient id={`hshScan-${uid}`} x1="0" y1="0" x2="0" y2="1">
                    <stop offset="0" stopColor="#7ff0ff" stopOpacity="0" />
                    <stop offset="0.85" stopColor="#7ff0ff" stopOpacity="0.22" />
                    <stop offset="1" stopColor="#ffffff" stopOpacity="0.55" />
                  </linearGradient>
                  <radialGradient id={`hshGlow-${uid}`}>
                    <stop offset="0" stopColor={core1} stopOpacity="0.45" />
                    <stop offset="1" stopColor={core1} stopOpacity="0" />
                  </radialGradient>
                </defs>
                <ellipse cx="180" cy="398" rx="150" ry="11" fill={`url(#hshGlow-${uid})`} />
                {layers.map((layer, index) => {
                  const state = shieldLayerState(layer.status);
                  const on = hot === index || selected === index;
                  const dim = (hot >= 0 || selected >= 0) && !on;
                  const k = HOST_LAYER_SCALE[index] ?? 0.34;
                  const cls = ["lay", state === "fail" ? "warn fail" : "", selected === index ? "sel" : "", hot === index ? "hot" : dim ? "dim" : ""]
                    .filter(Boolean)
                    .join(" ");
                  return (
                    <g
                      key={layer.code}
                      className={cls}
                      data-layer={layer.code}
                      data-status={state}
                      role="button"
                      tabIndex={0}
                      aria-label={`${layer.name}: ${stateWord(layer)}`}
                      aria-pressed={selected === index}
                      style={{ ["--lc" as string]: lc(index), ["--d" as string]: `${120 + index * 130}ms` }}
                      onMouseEnter={() => setHot(index)}
                      onMouseLeave={() => setHot(-1)}
                      onClick={() => choose(index)}
                      onKeyDown={(e) => {
                        if (e.key === "Enter" || e.key === " ") {
                          e.preventDefault();
                          choose(index);
                        }
                      }}
                    >
                      <title>{`${layer.name}: ${stateWord(layer)}`}</title>
                      <path
                        d={shieldPath(k)}
                        pathLength={1}
                        strokeWidth={state === "fail" ? (on ? 6 : 4.6) : on ? 3.2 : 2}
                        strokeLinejoin="round"
                        style={{
                          stroke: "var(--lc)",
                          fill: `color-mix(in srgb, var(--lc) ${state === "fail" ? (on ? 30 : 18) : on ? 22 : (3 + index * 2).toFixed(1)}%, transparent)`,
                        }}
                      />
                      <text
                        className="lnum"
                        x={(180 + 140 * (k - 0.07)).toFixed(1)}
                        y={(205 - 135 * k + 26).toFixed(1)}
                        textAnchor="middle"
                        style={{ fill: "var(--lc)" }}
                      >
                        {`0${index + 1}`}
                      </text>
                    </g>
                  );
                })}
                <g clipPath={`url(#hshClip-${uid})`} style={{ pointerEvents: "none" }}>
                  {checking ? <rect className="scan" x="20" y="-70" width="320" height="70" fill={`url(#hshScan-${uid})`} /> : null}
                </g>
                <g className="core" style={{ pointerEvents: "none" }}>
                  <path d={shieldPath(0.22)} fill={`url(#hshCore-${uid})`} stroke="rgba(255,255,255,0.65)" strokeWidth="1.5" strokeLinejoin="round" />
                  <path
                    d={failed ? "M180 190v16M180 217v1" : allOk ? "M168 205l9 9 17-19" : "M170 206h20"}
                    fill="none"
                    stroke="#ffffff"
                    strokeWidth="5"
                    strokeLinecap="round"
                    strokeLinejoin="round"
                  />
                </g>
              </svg>
              <div className="pgx-prot-count">
                <span className={`pgx-clip pgx-prot-n${failed ? " is-warn" : ""}`} data-testid="host-shield-count">
                  {summary.ok}
                  <small>/{summary.total}</small>
                </span>
                <span className="pgx-mono pgx-prot-countlab">
                  <span style={{ color: kc, fontWeight: 700 }}>
                    {failed
                      ? t("dash.hostpanel.shield_failed", { n: summary.failed })
                      : allOk
                        ? t("dash.hostpanel.shield_all_ok")
                        : checking
                          ? t("dash.hostpanel.layer_checking")
                          : t("dash.hostpanel.shield_partial", { n: summary.none })}
                  </span>
                </span>
              </div>
            </div>

            <div style={{ minWidth: 0 }}>
              <div className="pgx-mono pgx-prot-kicker" style={{ color: kc }}>
                <KickerIcon size={14} strokeWidth={2.2} aria-hidden="true" />
                {t("dash.hostpanel.shield_kicker")}
              </div>
              <h2 id={`hpx-shield-${uid}`} className="hpx-title">
                {failed ? t("dash.hostpanel.shield_title_fail") : allOk ? t("dash.hostpanel.shield_title_ok") : t("dash.hostpanel.shield_title_partial")}
              </h2>
              <div className="pgx-prot-rows">
                {layers.map((layer, index) => {
                  const state = shieldLayerState(layer.status);
                  const on = hot === index || selected === index;
                  const dim = (hot >= 0 || selected >= 0) && !on;
                  const Icon = LAYER_ICON[layer.code] ?? ShieldCheck;
                  const StIcon = state === "fail" ? CircleAlert : state === "none" ? Minus : Check;
                  return (
                    <button
                      type="button"
                      key={layer.code}
                      className={`pgx-shrow${selected === index ? " sel" : ""}${hot === index ? " hot" : dim ? " dim" : ""}`}
                      data-row={layer.code}
                      aria-expanded={selected === index}
                      onMouseEnter={() => setHot(index)}
                      onMouseLeave={() => setHot(-1)}
                      onClick={() => choose(index)}
                      style={{ ["--lc" as string]: lc(index), ["--d" as string]: `${300 + index * 90}ms` }}
                    >
                      <span className="pgx-mono pgx-shrow-n">{`0${index + 1}`}</span>
                      <span className="pgx-shrow-icon">
                        <Icon size={17} strokeWidth={1.9} aria-hidden="true" />
                      </span>
                      <span className="pgx-shrow-text">
                        <span className="pgx-shrow-t">{layer.name}</span>
                        <span className="pgx-mono pgx-shrow-ev">{layer.measured || layer.purpose}</span>
                      </span>
                      <span className={`pgx-mono pgx-shrow-state${state === "fail" ? " is-fail" : state === "none" ? " is-none" : ""}`}>
                        <StIcon size={14} strokeWidth={2.4} aria-hidden="true" />
                        {stateWord(layer)}
                      </span>
                    </button>
                  );
                })}
              </div>
            </div>
          </div>

          {current ? (
            <div className="hpx-detail scroll-mt-24" id={detailId} data-testid="host-shield-detail">
              {current.issue ? (
                <IssueCard
                  issue={current.issue}
                  hostName={hostName}
                  onAction={onAction}
                  busy={actionBusy}
                  actionDisabledReason={actionDisabledReason?.(current.issue)}
                />
              ) : (
                <div className="space-y-1.5 text-sm">
                  <p className="font-semibold text-text-primary">{current.name}</p>
                  <p className="text-text-secondary">{current.purpose}</p>
                  {current.measured ? (
                    <p className="text-text-secondary">
                      <span className="text-text-muted">{t("dash.hostpanel.measured")}</span> {current.measured}
                      {current.required ? (
                        <>
                          {" · "}
                          <span className="text-text-muted">{t("dash.hostpanel.required")}</span> {current.required}
                        </>
                      ) : null}
                    </p>
                  ) : null}
                </div>
              )}
            </div>
          ) : null}
        </div>
      </div>
    </section>
  );
}
