"use client";

/**
 * One machine on the host panel: whether it can take work and, when it
 * cannot, every reason with its fix; its GPUs with an online dot each; the
 * internet speed its last check measured and what it moves now; the worker
 * version and how to update it; the seven checks as a shield; the live log;
 * and the buttons that start again.
 */
import { useMemo } from "react";
import {
  ArrowUpCircle,
  CheckCircle2,
  Cpu,
  Flag,
  Loader2,
  Pause,
  Play,
  RefreshCw,
  ShieldCheck,
  Thermometer,
  Wifi,
  Zap,
} from "lucide-react";
import { Button } from "@/components/ui/button";
import { CodeBlock } from "@/components/ui/code-block";
import { useLocale } from "@/lib/locale";
import { dotClass, issueAnchor, type HostEvent, type HostGpu, type HostIssue, type HostNetwork, type HostView } from "@/lib/host-panel";
import { cn } from "@/lib/utils";
import { IssueCard } from "./issue-card";
import { HostShield } from "./host-shield";
import { HostLog } from "./host-log";

export type PanelAction = "check" | "update" | "pause" | "resume" | "report" | "setup" | "copy_restart";
type Translate = (key: string, vars?: Record<string, string | number>) => string;

/** The button an issue's action presses. */
export function actionFor(issue: Pick<HostIssue, "action">): PanelAction | null {
  switch (issue.action) {
    case "check_again":
    case "confirm_fixed":
      return "check";
    case "update_agent":
      return "update";
    case "resume":
      return "resume";
    case "contact_support":
      return "report";
    case "rerun_install":
      return "setup";
    case "restart_agent":
      return "copy_restart";
    default:
      return null;
  }
}

/** Why a button cannot run now, in words; undefined when it can. */
export function blockedReason(view: HostView, action: PanelAction | null, t: Translate): string | undefined {
  if (action === "check") {
    const check = view.actions.check_again;
    if (check.allowed) return undefined;
    return check.reason ? t(`dash.hostpanel.check_blocked_${check.reason}`) : t("dash.hostpanel.blocked");
  }
  if (action === "update") {
    const update = view.actions.update_agent;
    if (update.allowed) return undefined;
    return update.reason ? t(`dash.hostpanel.update_blocked_${update.reason}`) : t("dash.hostpanel.blocked");
  }
  if (action === "resume") return view.admitted ? undefined : t("dash.hostpanel.resume_blocked");
  if (action === "pause") return view.actions.pause.allowed ? undefined : t("dash.hostpanel.pause_blocked");
  return undefined;
}

export function relativeTime(at: number | null | undefined, locale: string, now = Date.now() / 1000): string {
  if (!at) return "";
  const diff = Math.round(at - now);
  const fmt = new Intl.RelativeTimeFormat(locale === "fr" ? "fr-CA" : "en-CA", { numeric: "auto" });
  const abs = Math.abs(diff);
  if (abs < 60) return fmt.format(diff, "second");
  if (abs < 3600) return fmt.format(Math.round(diff / 60), "minute");
  if (abs < 86400) return fmt.format(Math.round(diff / 3600), "hour");
  return fmt.format(Math.round(diff / 86400), "day");
}

function num(value: number | null | undefined, locale: string, digits = 1): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return "—";
  return value.toLocaleString(locale === "fr" ? "fr-CA" : "en-CA", { maximumFractionDigits: digits });
}

export function MachinePanel({
  view,
  busy,
  onAction,
  focusIssue,
  onLogEvents,
}: {
  view: HostView;
  busy: PanelAction | null;
  onAction: (action: PanelAction, issue?: HostIssue | null) => void;
  focusIssue?: string | null;
  onLogEvents?: (events: HostEvent[]) => void;
}) {
  const { t, displayLocale } = useLocale();
  const check = view.actions.check_again;
  const update = view.actions.update_agent;
  const issueAction = (issue: HostIssue) => {
    const action = actionFor(issue);
    if (action) onAction(action, issue);
  };
  const issueBlocked = (issue: HostIssue) => blockedReason(view, actionFor(issue), t);
  const issueBusy = (issue: HostIssue) => {
    const action = actionFor(issue);
    return Boolean(action && busy === action);
  };
  // Every issue is listed; a check's own issue is listed short, and its full
  // fix is the shield's alert below.
  const layerCodes = useMemo(() => new Set(view.verification.layers.map((l) => l.code)), [view.verification.layers]);
  const otherIssues = view.issues;
  const layerFocus = focusIssue && view.verification.layers.some((l) => l.code === focusIssue) ? focusIssue : null;

  return (
    <div className="space-y-5" data-testid="machine-panel" data-host={view.host_id}>
      <header className="flex flex-wrap items-start justify-between gap-4 rounded-2xl border border-border bg-surface p-5">
        <div className="min-w-0 space-y-1.5">
          <div className="flex flex-wrap items-center gap-2.5">
            <h2 className="truncate text-xl font-semibold">{view.name}</h2>
            <span
              className={cn(
                "inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-xs font-medium",
                view.readiness.dot === "green"
                  ? "border-emerald/30 bg-emerald/10 text-emerald"
                  : view.readiness.dot === "red"
                    ? "border-accent-red/30 bg-accent-red/10 text-accent-red"
                    : "border-accent-gold/30 bg-accent-gold/10 text-accent-gold",
              )}
              data-testid="readiness"
              data-state={view.readiness.state}
            >
              <span className={cn("h-2 w-2 rounded-full", dotClass(view.readiness.dot))} aria-hidden />
              {view.readiness.label}
            </span>
          </div>
          <p className="text-sm text-text-secondary">
            {[view.gpu_model, view.online ? t("dash.hostpanel.online") : t("dash.hostpanel.offline")].filter(Boolean).join(" · ")}
            {view.last_seen_at ? ` · ${t("dash.hostpanel.last_seen", { when: relativeTime(view.last_seen_at, displayLocale) })}` : ""}
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <Button
            size="sm"
            variant={check.confirms_fix ? "default" : "outline"}
            onClick={() => onAction("check")}
            disabled={!check.allowed || busy === "check"}
            title={blockedReason(view, "check", t)}
          >
            {busy === "check" || view.verification.checking ? <Loader2 className="h-4 w-4 animate-spin" aria-hidden /> : <RefreshCw className="h-4 w-4" aria-hidden />}
            {check.label || t("dash.hostpanel.check_again")}
          </Button>
          {view.paused ? (
            <Button size="sm" variant="success" onClick={() => onAction("resume")} disabled={busy === "resume" || !view.admitted} title={blockedReason(view, "resume", t)}>
              {busy === "resume" ? <Loader2 className="h-4 w-4 animate-spin" aria-hidden /> : <Play className="h-4 w-4" aria-hidden />}
              {t("dash.hostpanel.resume")}
            </Button>
          ) : (
            <Button size="sm" variant="outline" onClick={() => onAction("pause")} disabled={busy === "pause" || !view.actions.pause.allowed} title={blockedReason(view, "pause", t)}>
              {busy === "pause" ? <Loader2 className="h-4 w-4 animate-spin" aria-hidden /> : <Pause className="h-4 w-4" aria-hidden />}
              {t("dash.hostpanel.pause")}
            </Button>
          )}
          <Button size="sm" variant="ghost" onClick={() => onAction("report")}>
            <Flag className="h-4 w-4" aria-hidden />
            {t("dash.hostpanel.report")}
          </Button>
        </div>
        {!check.allowed && check.reason ? (
          <p className="w-full text-xs text-text-muted">{blockedReason(view, "check", t)}</p>
        ) : check.allowed && check.left_this_hour > 0 ? (
          <p className="w-full text-xs text-text-muted">{t("dash.hostpanel.checks_left", { n: check.left_this_hour })}</p>
        ) : null}
      </header>

      {otherIssues.length > 0 ? (
        <div className="space-y-3" aria-label={t("dash.hostpanel.issues")}>
          {otherIssues.map((issue) => (
            <IssueCard
              key={issue.code}
              id={issueAnchor(issue.code)}
              issue={issue}
              hostName={view.name}
              onAction={issueAction}
              busy={issueBusy(issue)}
              actionDisabledReason={issueBlocked(issue)}
              compact={Boolean(issue.layer && layerCodes.has(issue.layer))}
            />
          ))}
        </div>
      ) : view.readiness.ready ? (
        <p className="flex items-center gap-2 rounded-2xl border border-emerald/30 bg-emerald/[0.06] p-4 text-sm text-emerald" role="status">
          <CheckCircle2 className="h-4 w-4" aria-hidden />
          {t("dash.hostpanel.all_good")}
        </p>
      ) : null}

      <section aria-label={t("dash.hostpanel.gpus")}>
        <h3 className="mb-2 text-sm font-semibold">{t("dash.hostpanel.gpus")}</h3>
        {view.gpus.length === 0 ? (
          <p className="text-sm text-text-muted">{t("dash.hostpanel.no_gpus")}</p>
        ) : (
          <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
            {view.gpus.map((gpu) => (
              <GpuCard key={gpu.gpu_device_id} gpu={gpu} />
            ))}
          </div>
        )}
      </section>

      <div className="grid gap-4 lg:grid-cols-2">
        <NetworkCard network={view.network} />
        <section className="space-y-3 rounded-2xl border border-border bg-surface p-5" aria-label={t("dash.hostpanel.worker")}>
          <h3 className="flex items-center gap-2 text-sm font-semibold">
            <ShieldCheck className="h-4 w-4 text-accent-cyan" aria-hidden />
            {t("dash.hostpanel.worker")}
          </h3>
          <dl className="grid grid-cols-2 gap-2 text-sm">
            <dt className="text-text-muted">{t("dash.hostpanel.version")}</dt>
            <dd className="font-mono" data-testid="agent-version">{view.agent.version || "—"}</dd>
            <dt className="text-text-muted">{t("dash.hostpanel.latest")}</dt>
            <dd className="font-mono">{view.agent.latest || "—"}</dd>
          </dl>
          {view.agent.update_pending ? (
            <p className="flex items-center gap-2 text-sm text-accent-cyan" role="status">
              <Loader2 className="h-4 w-4 animate-spin" aria-hidden />
              {t("dash.hostpanel.updating")}
            </p>
          ) : view.agent.update_available ? (
            <div className="space-y-2">
              <p className="text-sm text-text-secondary">{t("dash.hostpanel.update_ready", { latest: view.agent.latest || "" })}</p>
              <Button size="sm" onClick={() => onAction("update")} disabled={!update.allowed || busy === "update"} title={blockedReason(view, "update", t)}>
                {busy === "update" ? <Loader2 className="h-4 w-4 animate-spin" aria-hidden /> : <ArrowUpCircle className="h-4 w-4" aria-hidden />}
                {update.label || t("dash.hostpanel.update")}
              </Button>
            </div>
          ) : (
            <p className="text-sm text-emerald">{t("dash.hostpanel.up_to_date")}</p>
          )}
          {view.agent.last_update && view.agent.last_update.status !== "completed" && view.agent.last_update.status !== "pending" ? (
            <p className="text-xs text-accent-gold">
              {t("dash.hostpanel.last_update", { status: view.agent.last_update.status.replace(/_/g, " ") })}
              {view.agent.last_update.error ? `: ${view.agent.last_update.error}` : ""}
            </p>
          ) : null}
          <div className="space-y-1">
            <p className="text-xs text-text-muted">{t("dash.hostpanel.update_cli")}</p>
            <CodeBlock filename="terminal" code={view.agent.update_command} language="shell" />
          </div>
        </section>
      </div>

      <HostShield
        layers={view.verification.layers}
        hostName={view.name}
        checking={view.verification.checking}
        focusCode={layerFocus}
        onAction={issueAction}
        actionBusy={busy === "check"}
        actionDisabledReason={issueBlocked}
      />
      <p className="text-xs text-text-muted">
        {view.verification.last_check_at ? t("dash.hostpanel.last_check", { when: relativeTime(view.verification.last_check_at, displayLocale) }) : t("dash.hostpanel.never_checked")}
        {view.verification.next_check_at && !view.verification.hold
          ? ` · ${t("dash.hostpanel.next_check", { when: relativeTime(view.verification.next_check_at, displayLocale) })}`
          : ""}
      </p>

      <HostLog target={{ hostId: view.host_id }} onNewEvents={onLogEvents} />

      {view.failures.length > 0 ? (
        <section className="rounded-2xl border border-border bg-surface p-5" aria-label={t("dash.hostpanel.failures")}>
          <h3 className="mb-2 text-sm font-semibold">{t("dash.hostpanel.failures")}</h3>
          <ul className="space-y-1.5 text-sm">
            {view.failures.map((f) => (
              <li key={`${f.job_id}-${f.at}`} className="flex flex-wrap gap-x-3 text-text-secondary">
                <span className="text-text-muted">{relativeTime(f.at, displayLocale)}</span>
                <span className="font-mono text-xs">{f.job_id}</span>
                <span className="min-w-0 flex-1 break-words">{f.reason}</span>
              </li>
            ))}
          </ul>
        </section>
      ) : null}
    </div>
  );
}

function GpuCard({ gpu }: { gpu: HostGpu }) {
  const { t, displayLocale } = useLocale();
  const tele = gpu.telemetry;
  return (
    <div className="rounded-2xl border border-border bg-surface p-4" data-testid="gpu-card" data-state={gpu.state} data-dot={gpu.dot}>
      <div className="flex items-start justify-between gap-2">
        <div className="flex min-w-0 items-center gap-2.5">
          <span className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg bg-accent-cyan/10 text-accent-cyan">
            <Cpu className="h-4.5 w-4.5" aria-hidden />
          </span>
          <div className="min-w-0">
            <p className="truncate text-sm font-semibold">{gpu.model}</p>
            <p className="text-xs text-text-muted">
              {gpu.index !== null ? t("dash.hostpanel.gpu_index", { n: gpu.index }) : null}
              {gpu.vram_gb ? ` · ${num(gpu.vram_gb, displayLocale)} GB` : ""}
            </p>
          </div>
        </div>
        <span className="relative mt-1 flex h-3 w-3 shrink-0" title={gpu.state_label} aria-label={gpu.state_label}>
          {gpu.dot === "green" ? <span className="absolute inline-flex h-full w-full animate-ping rounded-full bg-emerald opacity-50 motion-reduce:animate-none" aria-hidden /> : null}
          <span className={cn("relative inline-flex h-3 w-3 rounded-full", dotClass(gpu.dot))} aria-hidden />
        </span>
      </div>
      <p className={cn("mt-3 text-xs font-medium", gpu.dot === "green" ? "text-emerald" : gpu.dot === "red" ? "text-accent-red" : "text-accent-gold")}>{gpu.state_label}</p>
      {tele ? (
        <dl className="mt-2 grid grid-cols-3 gap-2 text-xs">
          <div>
            <dt className="text-text-muted">{t("dash.hostpanel.util")}</dt>
            <dd className="font-mono">{tele.utilization != null ? `${num(tele.utilization, displayLocale, 0)}%` : "—"}</dd>
          </div>
          <div>
            <dt className="flex items-center gap-1 text-text-muted"><Thermometer className="h-3 w-3" aria-hidden />{t("dash.hostpanel.temp")}</dt>
            <dd className="font-mono">{tele.temp != null ? `${num(tele.temp, displayLocale, 0)} °C` : "—"}</dd>
          </div>
          <div>
            <dt className="flex items-center gap-1 text-text-muted"><Zap className="h-3 w-3" aria-hidden />{t("dash.hostpanel.power")}</dt>
            <dd className="font-mono">{tele.power_draw_w != null ? `${num(tele.power_draw_w, displayLocale, 0)} W` : "—"}</dd>
          </div>
          {tele.memory_used_gb != null && tele.memory_total_gb ? (
            <div className="col-span-3">
              <dt className="text-text-muted">{t("dash.hostpanel.memory")}</dt>
              <dd className="font-mono">
                {num(tele.memory_used_gb, displayLocale)} / {num(tele.memory_total_gb, displayLocale)} GB
              </dd>
            </div>
          ) : null}
        </dl>
      ) : null}
    </div>
  );
}

function NetworkCard({ network }: { network: HostNetwork | null }) {
  const { t, displayLocale } = useLocale();
  const rows = network
    ? [
        { key: "speed", got: network.throughput_mbps, need: network.min_throughput_mbps, unit: "Mbps", ok: (g: number, n: number) => g >= n, prefix: "≥" },
        { key: "loss", got: network.packet_loss_pct, need: network.max_packet_loss_pct, unit: "%", ok: (g: number, n: number) => g <= n, prefix: "≤" },
        { key: "jitter", got: network.jitter_ms, need: network.max_jitter_ms, unit: "ms", ok: (g: number, n: number) => g <= n, prefix: "≤" },
      ]
    : [];
  return (
    <section className="space-y-3 rounded-2xl border border-border bg-surface p-5" aria-label={t("dash.hostpanel.network")} data-testid="network-card">
      <h3 className="flex items-center gap-2 text-sm font-semibold">
        <Wifi className="h-4 w-4 text-accent-cyan" aria-hidden />
        {t("dash.hostpanel.network")}
      </h3>
      {!network ? (
        <p className="text-sm text-text-muted">{t("dash.hostpanel.network_none")}</p>
      ) : (
        <>
          <table className="w-full text-sm">
            <thead>
              <tr className="text-left text-xs text-text-muted">
                <th className="font-normal" />
                <th className="font-normal">{t("dash.hostpanel.measured")}</th>
                <th className="font-normal">{t("dash.hostpanel.required")}</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((row) => {
                const pass = row.got != null && row.need != null ? row.ok(row.got, row.need) : null;
                return (
                  <tr key={row.key} data-pass={pass === null ? undefined : String(pass)}>
                    <td className="py-0.5 text-text-secondary">{t(`dash.hostpanel.net_${row.key}`)}</td>
                    <td className={cn("py-0.5 font-mono", pass === false ? "text-accent-red" : pass ? "text-emerald" : undefined)}>
                      {num(row.got, displayLocale)} {row.unit}
                    </td>
                    <td className="py-0.5 font-mono text-text-muted">
                      {row.need != null ? `${row.prefix} ${num(row.need, displayLocale)} ${row.unit}` : "—"}
                    </td>
                  </tr>
                );
              })}
              {network.latency_avg_ms != null ? (
                <tr>
                  <td className="py-0.5 text-text-secondary">{t("dash.hostpanel.net_latency")}</td>
                  <td className="py-0.5 font-mono">{num(network.latency_avg_ms, displayLocale)} ms</td>
                  <td />
                </tr>
              ) : null}
            </tbody>
          </table>
          {network.live_rx_mbps != null || network.live_tx_mbps != null ? (
            <p className="text-xs text-text-secondary">
              {t("dash.hostpanel.net_live", { rx: num(network.live_rx_mbps, displayLocale), tx: num(network.live_tx_mbps, displayLocale) })}
            </p>
          ) : null}
          {network.measured_at ? (
            <p className="text-xs text-text-muted">{t("dash.hostpanel.net_measured_at", { when: relativeTime(network.measured_at, displayLocale) })}</p>
          ) : null}
        </>
      )}
    </section>
  );
}
