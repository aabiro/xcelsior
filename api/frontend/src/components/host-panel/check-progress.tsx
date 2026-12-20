"use client";

/**
 * The check that is running on a machine, stage by stage: every GPU under
 * full load, then the internet test (measured again when it falls short),
 * then Xcelsior's result. It moves the moment the worker's lines arrive
 * (checkProgress reads the same log the panel shows), with a bar that fills
 * over the stage's expected length, so a host watching a first check knows
 * what is happening and roughly how long is left.
 */
import { useEffect, useState } from "react";
import { motion, useReducedMotion } from "framer-motion";
import { Activity, Check, CircleAlert, Cpu, Gauge, Hourglass, ShieldCheck, Wifi, type LucideIcon } from "lucide-react";
import { useLocale } from "@/lib/locale";
import { stageFraction, type CheckProgress, type CheckStageKey, type CheckStageState } from "@/lib/host-panel";
import { cn } from "@/lib/utils";
import "./host-motion.css";

const STAGE_ICON: Record<CheckStageKey, LucideIcon> = {
  gpu: Cpu,
  network: Wifi,
  result: ShieldCheck,
};

/** The clock, once a second, while something is running. */
function useNow(running: boolean): number {
  const [now, setNow] = useState(() => Date.now() / 1000);
  useEffect(() => {
    if (!running) return;
    const timer = setInterval(() => setNow(Date.now() / 1000), 1000);
    return () => clearInterval(timer);
  }, [running]);
  return now;
}

function seconds(n: number): number {
  return Math.max(0, Math.round(n));
}

export function CheckProgressCard({
  progress,
  queued,
  className,
}: {
  progress: CheckProgress | null;
  /** The owner asked for a check the machine has not started yet. */
  queued: boolean;
  className?: string;
}) {
  const { t } = useLocale();
  const reduce = useReducedMotion();
  const running = queued || progress?.outcome === "running";
  const now = useNow(running);
  if (!progress && !queued) return null;

  const outcome = queued ? "queued" : (progress?.outcome ?? "running");
  const fraction = progress && !queued ? stageFraction(progress, now) : null;
  const stages = queued || !progress
    ? (["gpu", "network", "result"] as CheckStageKey[]).map((key) => ({ key, state: "todo" as CheckStageState }))
    : progress.stages;
  const elapsed = progress && !queued ? seconds(now - progress.startedAt) : 0;
  const HeadIcon = outcome === "verified" ? ShieldCheck : outcome === "failed" || outcome === "stopped" ? CircleAlert : outcome === "queued" ? Hourglass : Activity;

  const detail = (key: CheckStageKey, state: CheckStageState): string => {
    if (!progress || queued) return t(`dash.hostpanel.progress_${key}_todo`);
    if (key === "gpu") {
      if (state === "active") return progress.gpuSeconds ? t("dash.hostpanel.progress_gpu_active", { s: progress.gpuSeconds }) : t("dash.hostpanel.progress_gpu_active_plain");
      if (state === "done") return t("dash.hostpanel.progress_gpu_done");
      if (state === "failed") return t("dash.hostpanel.progress_gpu_failed");
    }
    if (key === "network") {
      if (state === "active" && progress.retry) {
        const left = seconds(progress.retry.at + progress.retry.afterSec - now);
        return left > 0
          ? t("dash.hostpanel.progress_net_retry_wait", { n: progress.retry.attempt + 1, of: progress.retry.of, s: left })
          : t("dash.hostpanel.progress_net_retry", { n: progress.retry.attempt + 1, of: progress.retry.of });
      }
      if (state === "active") return t("dash.hostpanel.progress_net_active");
      if (state === "done") return t("dash.hostpanel.progress_net_done");
      if (state === "failed") return t("dash.hostpanel.progress_net_failed");
    }
    if (key === "result") {
      if (state === "active") return t("dash.hostpanel.progress_result_active");
      if (state === "done") return t("dash.hostpanel.progress_result_done");
      if (state === "failed") return t("dash.hostpanel.progress_result_failed");
    }
    return t(`dash.hostpanel.progress_${key}_todo`);
  };

  return (
    <motion.section
      layout={!reduce}
      initial={reduce ? false : { opacity: 0, y: 10 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ type: "spring", stiffness: 320, damping: 30 }}
      className={cn(
        "rounded-2xl border p-5",
        outcome === "verified"
          ? "border-emerald/35 bg-emerald/[0.05]"
          : outcome === "failed" || outcome === "stopped"
            ? "border-accent-gold/35 bg-accent-gold/[0.05]"
            : "border-accent-cyan/30 bg-accent-cyan/[0.04]",
        className,
      )}
      aria-label={t("dash.hostpanel.progress_label")}
      data-testid="check-progress"
      data-outcome={outcome}
    >
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="flex items-center gap-2.5">
          <span
            className={cn(
              "flex h-8 w-8 items-center justify-center rounded-full",
              outcome === "verified" ? "bg-emerald/15 text-emerald" : outcome === "failed" || outcome === "stopped" ? "bg-accent-gold/15 text-accent-gold" : "bg-accent-cyan/12 text-accent-cyan",
            )}
          >
            <HeadIcon className={cn("h-4 w-4", running && !reduce && outcome !== "queued" && "animate-pulse")} aria-hidden />
          </span>
          <div>
            <h3 className="text-sm font-semibold" role="status" aria-live="polite">
              {t(`dash.hostpanel.progress_title_${outcome}`)}
            </h3>
            <p className="text-xs text-text-muted">
              {outcome === "queued"
                ? t("dash.hostpanel.progress_queued_desc")
                : running
                  ? t("dash.hostpanel.progress_elapsed", { m: Math.floor(elapsed / 60), s: String(elapsed % 60).padStart(2, "0") })
                  : outcome === "verified"
                    ? t("dash.hostpanel.progress_done_desc")
                    : t("dash.hostpanel.progress_problem_desc")}
            </p>
          </div>
        </div>
        {running && progress && !queued ? (
          <span className="inline-flex items-center gap-1.5 rounded-full border border-border px-2.5 py-0.5 text-[11px] text-text-muted">
            <Gauge className="h-3 w-3" aria-hidden />
            {progress.scope === "network" ? t("dash.hostpanel.progress_scope_network") : t("dash.hostpanel.progress_scope_full")}
          </span>
        ) : null}
      </div>

      <ol className="mt-4 grid gap-3 sm:grid-cols-[repeat(var(--n),minmax(0,1fr))]" style={{ ["--n" as string]: stages.length }}>
        {stages.map((stage, index) => {
          const Icon = STAGE_ICON[stage.key];
          const active = stage.state === "active";
          return (
            <li key={stage.key} className="relative min-w-0" data-stage={stage.key} data-state={stage.state}>
              <div className="flex items-center gap-2">
                <span
                  className={cn(
                    "hpx-stage-dot flex h-7 w-7 shrink-0 items-center justify-center rounded-full border transition-colors duration-500",
                    stage.state === "done"
                      ? "border-emerald/40 bg-emerald/15 text-emerald"
                      : stage.state === "failed"
                        ? "border-accent-red/40 bg-accent-red/15 text-accent-red"
                        : active
                          ? "border-accent-cyan/50 bg-accent-cyan/15 text-accent-cyan"
                          : "border-border bg-surface text-text-muted",
                  )}
                  data-state={stage.state}
                  aria-hidden
                >
                  {stage.state === "done" ? <Check className="h-3.5 w-3.5" /> : stage.state === "failed" ? <CircleAlert className="h-3.5 w-3.5" /> : <Icon className="h-3.5 w-3.5" />}
                </span>
                <span className={cn("text-sm font-medium", stage.state === "todo" ? "text-text-muted" : "text-text-primary")}>
                  {t(`dash.hostpanel.progress_${stage.key}`)}
                </span>
                {index < stages.length - 1 ? (
                  <span
                    className={cn("hpx-stage-line hidden h-px flex-1 sm:block", stage.state === "done" ? "bg-emerald/40" : "bg-border")}
                    aria-hidden
                  />
                ) : null}
              </div>
              <p className="mt-1.5 pl-9 text-xs leading-relaxed text-text-secondary">{detail(stage.key, stage.state)}</p>
              {active ? (
                <div className="mt-2 pl-9">
                  <div className="hpx-progress-bar" data-indeterminate={fraction === null ? "true" : undefined}>
                    <span style={{ width: `${Math.round((fraction ?? 0) * 100)}%` }} />
                  </div>
                </div>
              ) : null}
            </li>
          );
        })}
      </ol>
    </motion.section>
  );
}
