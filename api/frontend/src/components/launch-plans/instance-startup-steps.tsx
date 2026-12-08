"use client";

/**
 * After approval, the instance's start in steps, then the two ways in.
 *
 * People clicked "Open the instance" and then waited 30-40 seconds on a
 * console that was still starting, glancing back at the chat. This shows each
 * step as it happens and, once SSH is ready, offers the web console or the
 * chat (where the agent has the SSH details) as equal choices.
 */
import { useEffect, useState } from "react";
import Link from "next/link";
import { CheckCircle2, Circle, Loader2, MessageSquare, Terminal } from "lucide-react";
import { fetchInstance } from "@/lib/api";
import { stopReasonKey } from "@/lib/instance-stop-reason";
import { useLocale } from "@/lib/locale";

type InstanceView = {
  status?: string;
  host_id?: string | null;
  ssh_status?: { ok?: boolean } | null;
  stop_reason?: unknown;
  error_message?: unknown;
  stopped_at?: unknown;
  completed_at?: unknown;
};

const POLL_MS = 3_000;
const ENDED = new Set(["stopped", "completed", "failed", "cancelled", "terminated", "preempted"]);

export function InstanceStartupSteps({ jobId }: { jobId: string }) {
  const { t } = useLocale();
  const [instance, setInstance] = useState<InstanceView | null>(null);

  useEffect(() => {
    let stop = false;
    let timer: ReturnType<typeof setTimeout> | undefined;
    const tick = async () => {
      try {
        const data = (await fetchInstance(jobId)) as { instance?: InstanceView } & InstanceView;
        const next = data.instance ?? data;
        if (stop) return;
        setInstance(next);
        const done = ENDED.has(String(next.status)) || (next.status === "running" && next.ssh_status?.ok === true);
        if (done) return;
      } catch {
        // Keep showing the last known step; the next read may succeed.
      }
      if (!stop) timer = setTimeout(tick, POLL_MS);
    };
    void tick();
    return () => {
      stop = true;
      if (timer) clearTimeout(timer);
    };
  }, [jobId]);

  const status = String(instance?.status ?? "queued");
  const ended = ENDED.has(status);
  const placed = Boolean(instance?.host_id) || ["starting", "running"].includes(status);
  const starting = ["starting", "running"].includes(status);
  const running = status === "running";
  const sshReady = running && instance?.ssh_status?.ok === true;
  const steps = [
    { done: placed, label: t("dash.launch_plan.step_placed") },
    { done: running, label: starting && !running ? t("dash.launch_plan.step_starting") : t("dash.launch_plan.step_started") },
    { done: sshReady, label: t("dash.launch_plan.step_ssh") },
  ];
  const current = steps.findIndex((s) => !s.done);
  const reason = ended && instance ? stopReasonKey(instance) : null;

  return (
    <div className="mx-auto mt-5 max-w-sm text-left" data-testid="instance-startup">
      {reason ? (
        <p className="text-sm text-text-secondary" data-testid="instance-startup-ended">
          {t(reason.key, { error: reason.error })}
        </p>
      ) : (
        <ol className="space-y-2">
          {steps.map((step, i) => (
            <li key={step.label} className="flex items-center gap-2 text-sm">
              {step.done ? (
                <CheckCircle2 className="h-4 w-4 text-emerald-400" aria-hidden />
              ) : i === current ? (
                <Loader2 className="h-4 w-4 animate-spin text-text-secondary" aria-hidden />
              ) : (
                <Circle className="h-4 w-4 text-text-muted" aria-hidden />
              )}
              <span className={step.done ? "text-text-primary" : "text-text-secondary"}>{step.label}</span>
            </li>
          ))}
        </ol>
      )}
      {sshReady && (
        <div className="mt-5 grid gap-2 sm:grid-cols-2" data-testid="instance-ready-choices">
          <Link
            href={`/dashboard/instances/${encodeURIComponent(jobId)}`}
            className="inline-flex h-11 items-center justify-center gap-2 rounded-md bg-accent-cyan px-4 text-sm font-semibold text-background"
          >
            <Terminal className="h-4 w-4" aria-hidden />
            {t("dash.launch_plan.open_console")}
          </Link>
          <p className="inline-flex h-11 items-center justify-center gap-2 rounded-md border border-border px-4 text-sm text-text-secondary">
            <MessageSquare className="h-4 w-4" aria-hidden />
            {t("dash.launch_plan.back_to_chat")}
          </p>
        </div>
      )}
    </div>
  );
}
