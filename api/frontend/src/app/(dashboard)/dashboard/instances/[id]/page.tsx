"use client";

import { useEffect, useState, useCallback, useRef } from "react";
import { useParams, useRouter } from "next/navigation";
import Link from "next/link";
import dynamic from "next/dynamic";
import { Card } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { StatusBadge, Badge } from "@/components/ui/badge";
import { LogViewer } from "@/components/ui/log-viewer";
import { InstanceLogsDialog } from "@/components/instances/instance-logs-dialog";
import { stopReasonKey } from "@/lib/instance-stop-reason";
import {
  ArrowLeft, Clock, Cpu, DollarSign, HardDrive, Lock, Server, RotateCcw, XCircle, Terminal, Wifi, WifiOff,
  Copy, Globe, Container, Square, Loader2, AlertTriangle, Info, ChevronDown, ChevronUp,
  Play, RefreshCw, Zap, MoreVertical, Link2, Pencil, Check, X, Camera, Eye, EyeOff, Key,
} from "lucide-react";
import {
  fetchInstance, cancelInstance, requeueInstance,
  stopInstance, startInstance, restartInstance, terminateInstance, renameInstance,
  fetchPlacementExplanation, fetchInstanceTimeline, fetchActiveLease, fetchInstanceReceipt, apiFetch
} from "@/lib/api";
// Aliased: the API response type and the component that renders it share a
// name, and importing both unaliased shadows one silently.
import type {
  Instance,
  PlacementExplanation as PlacementExplanationResult,
  InstanceAttempt,
  ActiveLease,
  RunReceipt,
} from "@/lib/api";
import { ArtifactRetentionCard } from "@/components/instances/artifact-retention-card";
import { DesiredObservedBadge, type ObservationStatus } from "@/components/instances/desired-observed-badge";
import { ResumeProtection } from "@/components/instances/resume-protection";
import { CostMeterCard } from "@/components/instances/cost-meter-card";
import { useSteadyValue } from "@/hooks/useSteadyValue";
import { SpendCapCard } from "@/components/instances/spend-cap-card";
import { ReceiptCard } from "@/components/instances/receipt-card";
import { GpuTelemetryCard } from "@/components/instances/gpu-telemetry-card";
import { ReceiptShareControl } from "@/components/instances/receipt-share-control";
import { formatDuration, formatMicros } from "@/lib/format-units";
import { toast } from "sonner";
import { HostKeyVerification } from "@/components/instances/host-key-verification";
import { PlacementExplanation } from "@/components/instances/placement-explanation";
import { AttemptTimeline } from "@/components/instances/attempt-timeline";
import { useLocale } from "@/lib/locale";
import { useAuth } from "@/lib/auth";
import { getTeamContext } from "@/lib/team-context";
import { TeamContextBanner } from "@/components/team/team-context-banner";
import { ConfirmDialog } from "@/components/ui/confirm-dialog";
import { SaveAsTemplateDialog } from "@/components/instances/save-as-template-dialog";
import { useInstanceWebSocket } from "@/hooks/useInstanceWebSocket";
import { useBreadcrumbLabel } from "@/lib/breadcrumb-labels";
import {
  InstancePricingModeBadge,
  resolveInstancePricingMode,
} from "@/components/instances/pricing-mode-badge";

const WebTerminal = dynamic(
  () => import("@/components/terminal/WebTerminal").then((m) => m.WebTerminal),
  { ssr: false },
);

const SSH_HOST = process.env.NEXT_PUBLIC_SSH_HOST || "connect.xcelsior.ca";
// Gateway ports are reused by later instances, each with its own host key.
// Naming the known_hosts entry after the instance keeps a reused port from
// failing with "REMOTE HOST IDENTIFICATION HAS CHANGED".
const gatewaySshCommand = (jobId: string, port: number | string) =>
  `ssh -o HostKeyAlias=xcelsior-${jobId} root@${SSH_HOST} -p ${port}`;
const STATUS_STEPS = ["queued", "assigned", "starting", "running", "completed"] as const;

/** Deterministic public SSH port (matches worker + ssh_gateway). */
function publicSshPort(jobId: string): number | undefined {
  try {
    const n = parseInt(jobId.slice(0, 4), 16);
    if (Number.isNaN(n)) return undefined;
    return 10000 + (n % 55000);
  } catch {
    return undefined;
  }
}

function formatUptime(seconds: number): string {
  const d = Math.floor(seconds / 86400);
  const h = Math.floor((seconds % 86400) / 3600);
  const m = Math.floor((seconds % 3600) / 60);
  if (d > 0) return `${d}d ${h}h ${m}m`;
  if (h > 0) return `${h}h ${m}m`;
  return `${m}m`;
}

function DirectAccessSection({ instance }: { instance: Instance }) {
  const [open, setOpen] = useState(false);
  const containerRef = instance.container_name || `xcl-${instance.job_id}`;
  return (
    <div className="rounded-lg border border-border/50 overflow-hidden">
      <button
        onClick={() => setOpen(!open)}
        className="w-full flex items-center gap-2 px-3 py-2 text-xs text-text-muted hover:text-text-secondary transition-colors"
      >
        {open ? <ChevronUp className="h-3 w-3" /> : <ChevronDown className="h-3 w-3" />}
        <span>Direct access</span>
      </button>
      {open && (
        <div className="px-3 pb-3 space-y-2">
          {instance.host_ip && (
            <div>
              <p className="text-xs text-text-muted mb-1">Direct SSH (requires mesh network):</p>
              <div className="flex items-center gap-2">
                <code className="flex-1 text-xs font-mono text-text-secondary bg-background rounded px-2 py-1.5 select-all border border-border">
                  ssh -p {instance.ssh_port || 22} root@{instance.host_ip}
                </code>
                <button
                  onClick={() => { navigator.clipboard.writeText(`ssh -p ${instance.ssh_port || 22} root@${instance.host_ip}`); toast.success("Copied"); }}
                  className="text-text-muted hover:text-text-primary transition-colors shrink-0"
                  title="Copy"
                >
                  <Copy className="h-3.5 w-3.5" />
                </button>
              </div>
            </div>
          )}
          <div>
            <p className="text-xs text-text-muted mb-1">Docker exec (on host machine):</p>
            <div className="flex items-center gap-2">
              <code className="flex-1 text-xs font-mono text-text-secondary bg-background rounded px-2 py-1.5 select-all border border-border">
                docker exec -it {containerRef} /bin/bash
              </code>
              <button
                onClick={() => { navigator.clipboard.writeText(`docker exec -it ${containerRef} /bin/bash`); toast.success("Copied"); }}
                className="text-text-muted hover:text-text-primary transition-colors shrink-0"
                title="Copy"
              >
                <Copy className="h-3.5 w-3.5" />
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

function RootPasswordRow({ password }: { password: string }) {
  const [show, setShow] = useState(false);
  const masked = "•".repeat(Math.min(password.length, 20));
  return (
    <div className="mt-2 pt-2 border-t border-border/50">
      <div className="flex items-center gap-1.5 mb-1.5">
        <Key className="h-3 w-3 text-text-muted" />
        <p className="text-xs font-medium text-text-secondary">Root password</p>
        <div className="group relative">
          <Info className="h-3 w-3 text-text-muted cursor-help" />
          <div className="absolute bottom-full left-1/2 -translate-x-1/2 mb-1 hidden group-hover:block z-10 w-64 rounded-md bg-surface-overlay border border-border p-2 text-xs text-text-muted shadow-lg">
            Auto-generated for this instance. Use if you don&apos;t have an SSH key on file. Rotates every launch.
          </div>
        </div>
      </div>
      <div className="flex items-center gap-2">
        <code className="flex-1 text-sm font-mono text-ice-blue bg-background rounded px-2.5 py-2 select-all border border-border tracking-wider">
          {show ? password : masked}
        </code>
        <button
          onClick={() => setShow((s) => !s)}
          className="text-text-muted hover:text-text-primary transition-colors shrink-0"
          title={show ? "Hide" : "Show"}
        >
          {show ? <EyeOff className="h-3.5 w-3.5" /> : <Eye className="h-3.5 w-3.5" />}
        </button>
        <button
          onClick={() => { navigator.clipboard.writeText(password); toast.success("Password copied"); }}
          className="text-text-muted hover:text-text-primary transition-colors shrink-0"
          title="Copy"
        >
          <Copy className="h-3.5 w-3.5" />
        </button>
      </div>
    </div>
  );
}

type ConfirmAction = "stop" | "start" | "restart" | "terminate" | "cancel" | null;

const CONFIRM_CONFIGS: Record<NonNullable<ConfirmAction>, {
  title: string;
  description: string;
  confirmLabel: string;
  variant: "danger" | "default";
}> = {
  stop: {
    title: "Stop instance?",
    description: "The container will be gracefully stopped. Your data and volumes are preserved. Storage billing continues. You can start it again at any time.",
    confirmLabel: "Stop",
    variant: "default",
  },
  start: {
    title: "Start instance?",
    description: "The container will be restored from its stopped state. Compute billing resumes immediately.",
    confirmLabel: "Start",
    variant: "default",
  },
  restart: {
    title: "Restart instance?",
    description: "The container will be stopped and immediately restarted. All data is preserved.",
    confirmLabel: "Restart",
    variant: "default",
  },
  terminate: {
    title: "Terminate instance?",
    description: "This will permanently shut down and remove the container. This action cannot be undone. Named volumes are preserved, but all other container data will be lost.",
    confirmLabel: "Terminate",
    variant: "danger",
  },
  cancel: {
    title: "Cancel instance?",
    description: "The queued or provisioning instance will be cancelled and removed from the queue.",
    confirmLabel: "Cancel",
    variant: "danger",
  },
};

export default function InstanceDetailPage() {
  const { id } = useParams<{ id: string }>();
  const router = useRouter();
  const { t } = useLocale();
  const { user } = useAuth();
  const team = getTeamContext(user);
  const readOnly = !team.canWriteInstances;
  const [instance, setInstance] = useState<Instance | null>(null);
  const [loading, setLoading] = useState(true);
  const [logsOpen, setLogsOpen] = useState(false);
  const [actionPending, setActionPending] = useState(false);
  const [confirmAction, setConfirmAction] = useState<ConfirmAction>(null);
  const [snapshotOpen, setSnapshotOpen] = useState(false);
  const [showTerminal, setShowTerminal] = useState(false);
  const [terminalMounted, setTerminalMounted] = useState(false);
  const [jobError, setJobError] = useState<string | null>(null);
  const [editingName, setEditingName] = useState(false);
  const [nameInput, setNameInput] = useState("");
  const [showConnectModal, setShowConnectModal] = useState(false);
  const prevStatusRef = useRef<string | null>(null);
  const [wsLogs, setWsLogs] = useState<{ timestamp: number | string; level?: string; message: string }[]>([]);
  const [uptickKey, setUptickKey] = useState(0);
  const [preemptionNotice, setPreemptionNotice] = useState(false);
  useBreadcrumbLabel(`/dashboard/instances/${id}`, instance?.name);

  // Track status transitions (don't auto-open terminal, avoids scroll jumps)
  useEffect(() => {
    prevStatusRef.current = instance?.status ?? null;
  }, [instance?.status]);

  // Auto-open terminal when instance is running or starting (writers only)
  useEffect(() => {
    if (readOnly) return;
    const s = instance?.status;
    if (s === "running" || s === "starting") {
      if (!terminalMounted) setTerminalMounted(true);
      if (!showTerminal) setShowTerminal(true);
    }
  }, [instance?.status, readOnly, showTerminal, terminalMounted]);

  // Tick uptime every 30s
  useEffect(() => {
    if (instance?.status !== "running" || !instance?.started_at) return;
    const id = setInterval(() => setUptickKey((k) => k + 1), 30_000);
    return () => clearInterval(id);
  }, [instance?.status, instance?.started_at]);

  const load = useCallback((background = false) => {
    if (!background) setLoading(true);
    fetchInstance(id)
      .then((r) => setInstance(r.instance))
      .catch(() => {
        if (!background) {
          toast.error("Failed to load instance");
        }
      })
      .finally(() => {
        if (!background) setLoading(false);
      });
  }, [id]);

  useEffect(() => { setJobError(null); setPreemptionNotice(false); load(); }, [id, load]);

  // B6.5: why this instance is queued, in words.
  //
  // Fetched only while it is actually waiting — a placed instance has nothing
  // to explain, and polling a terminal one forever is a request per interval
  // for an answer that cannot change. Re-fetched on each `load()` tick so the
  // reason tracks the attempt rather than freezing on the first one.
  const [placement, setPlacement] = useState<PlacementExplanationResult | null>(null);
  // B6.5's other half: the attempts behind this instance and its current lease.
  // Both routes existed and were read only by MCP tools.
  const [attempts, setAttempts] = useState<InstanceAttempt[]>([]);
  const [lease, setLease] = useState<ActiveLease | null>(null);
  const [observationStatus, setObservationStatus] = useState<ObservationStatus>("loading");
  const explainNeeded =
    instance?.status === "queued" || instance?.status === "assigned" || instance?.status === "leased";
  useEffect(() => {
    if (!explainNeeded || !id) { setPlacement(null); return; }
    let cancelled = false;
    fetchPlacementExplanation(String(id))
      // A 404 is the ordinary answer for an attempt with nothing recorded, so
      // it clears rather than surfacing an error on a screen whose job is to
      // reduce confusion.
      .then((r) => { if (!cancelled) setPlacement(r); })
      .catch(() => { if (!cancelled) setPlacement(null); });
    return () => { cancelled = true; };
  }, [explainNeeded, id, instance?.status, instance?.updated_at]);

  // Attempts and lease, for any instance that has reached the scheduler. Unlike
  // the explanation these stay useful after placement — a completed instance's
  // failed first attempt is exactly what someone is looking for. Renewals only
  // update the lease row, so refresh after each instance snapshot, even when
  // its status and updated_at are unchanged.
  useEffect(() => {
    if (!id || !instance) return;
    let cancelled = false;
    setObservationStatus("loading");
    Promise.allSettled([fetchInstanceTimeline(String(id)), fetchActiveLease(String(id))])
      .then(([t, l]) => {
        if (cancelled) return;
        const timeline = t.status === "fulfilled" && t.value.ok && Array.isArray(t.value.attempts)
          ? t.value.attempts : null;
        const leaseRead = l.status === "fulfilled" && l.value.ok && "lease" in l.value
          ? l.value : null;
        setAttempts(timeline ?? []);
        setLease(leaseRead?.lease ?? null);
        setObservationStatus(timeline && leaseRead ? "ready" : "unavailable");
      });
    return () => { cancelled = true; };
  }, [id, instance]);

  // The receipt: once a run has finished (a terminal instance, or a stopped
  // one with billed runs). 409 means no finished run yet and 404 not yours;
  // both simply leave the card out.
  const [receipt, setReceipt] = useState<RunReceipt | null>(null);
  const receiptReady = instance?.status === "completed" || instance?.status === "failed"
    || instance?.status === "cancelled" || instance?.status === "terminated"
    || instance?.status === "preempted" || instance?.status === "stopped";
  useEffect(() => {
    if (!id || !receiptReady) { setReceipt(null); return; }
    let cancelled = false;
    fetchInstanceReceipt(String(id))
      .then((r) => { if (!cancelled) setReceipt(r.ok ? r.receipt : null); })
      .catch(() => { if (!cancelled) setReceipt(null); });
    return () => { cancelled = true; };
  }, [id, receiptReady, instance?.status, instance?.updated_at]);

  const currentAttempt = attempts.reduce<InstanceAttempt | null>((latest, attempt) =>
    !latest || attempt.attempt_number > latest.attempt_number ? attempt : latest, null);

  const isLive = instance?.status === "queued" || instance?.status === "assigned"
    || instance?.status === "leased"
    || instance?.status === "starting" || instance?.status === "running" || instance?.status === "stopping"
    || instance?.status === "restarting";
  const onWsInstance = useCallback((i: Instance) => {
    // WS payloads may have 'image' instead of 'docker_image'
    const raw = i as Instance & { image?: string };
    if (!i.docker_image && raw.image) {
      i.docker_image = raw.image as string;
    }
    setInstance(i);
    setJobError(null); // Clear queue error on successful status update
  }, []);
  const onWsJobError = useCallback((err: { job_id: string; error: string; message: string }) => {
    setJobError(err.message);
    toast.warning(err.message || "Your instance is waiting for a GPU");
  }, []);
  const onWsLog = useCallback((log: { job_id: string; timestamp: number; line: string; level: string }) => {
    setWsLogs((prev) => [...prev, { timestamp: log.timestamp, level: log.level, message: log.line }].slice(-3000));
  }, []);
  const onWsPreempted = useCallback((data: { job_id: string; name?: string; status?: string }) => {
    setPreemptionNotice(true);
    setInstance((prev) => {
      if (!prev) return prev;
      return {
        ...prev,
        status: data.status || "preempted",
        preemption_count: (prev.preemption_count ?? 0) + 1,
        preempted_at: Math.floor(Date.now() / 1000),
      };
    });
    toast.warning(t("dash.instances.preempted_toast"));
  }, [t]);
  const onWsStatusChange = useCallback((_jobId: string, newStatus: string) => {
    setInstance((prev) => (prev ? { ...prev, status: newStatus } : prev));
    load(true);
  }, [load]);
  const wsState = useInstanceWebSocket(id, {
    onInstance: onWsInstance,
    onJobError: onWsJobError,
    onLog: onWsLog,
    onPreempted: onWsPreempted,
    onStatusChange: onWsStatusChange,
    enabled: isLive,
  });

  // Poll even when WS is connected, reaper/scheduler updates can lag NOTIFY.
  useEffect(() => {
    if (!isLive) return;
    const interval = setInterval(() => load(true), 5000);
    return () => clearInterval(interval);
  }, [isLive, load]);

  async function executeAction(action: ConfirmAction) {
    if (!action) return;
    setConfirmAction(null);
    setActionPending(true);
    // Optimistic local status update so the detail page's badges, action
    // buttons, and polling loop reflect the intent immediately. The terminate
    // endpoint returns 202 (async SSH kill), so without this the page can
    // show "running" for several seconds after the user clicks Terminate.
    const optimisticStatus: Record<Exclude<ConfirmAction, null>, string> = {
      stop: "stopping",
      start: "starting",
      restart: "starting",
      terminate: "terminated",
      cancel: "cancelled",
    };
    const prevInstance = instance;
    if (instance) {
      setInstance({ ...instance, status: optimisticStatus[action] });
    }
    try {
      switch (action) {
        case "stop":      await stopInstance(id);      toast.success("Instance stopping…"); break;
        case "start":     await startInstance(id);     toast.success("Instance starting…"); break;
        case "restart":   await restartInstance(id);   toast.success("Instance restarting…"); break;
        case "terminate": await terminateInstance(id); toast.success("Instance terminating…"); break;
        case "cancel":    await cancelInstance(id);    toast.success("Instance cancelled"); break;
      }
      load();
    } catch (err) {
      // Rollback so the user sees reality, not the aspirational status.
      if (prevInstance) setInstance(prevInstance);
      const msg = err instanceof Error ? err.message : `${action} failed`;
      toast.error(/team viewers cannot/i.test(msg) ? "Viewer access is read-only" : msg);
    } finally {
      setActionPending(false);
    }
  }

  async function handleRequeue() {
    setActionPending(true);
    try {
      const res = await requeueInstance(id);
      toast.success("Instance requeued");
      const newId = res.instance?.job_id;
      if (newId && newId !== id) {
        router.push(`/dashboard/instances/${newId}`);
      } else if (res.instance) {
        setInstance(res.instance);
      }
      load();
    } catch (err) {
      toast.error(err instanceof Error ? err.message : "Requeue failed");
    } finally {
      setActionPending(false);
    }
  }

  async function handleReconcile() {
    if (!instance?.job_id) return;
    setActionPending(true);
    try {
      await apiFetch(`/api/v1/instances/${instance.job_id}/reconcile`, { method: "POST" });
      toast.success("Reconciliation requested");
      load();
    } catch (err) {
      toast.error(err instanceof Error ? err.message : "Reconcile failed");
    } finally {
      setActionPending(false);
    }
  }

  // Money on screen moves once a minute while the instance runs, not with
  // every 5-second status poll.
  const steadyCost = useSteadyValue(instance?.cost_cad, {
    live: instance?.status === "running",
  });

  if (loading) {
    return (
      <div className="space-y-6">
        <div className="h-8 w-48 rounded bg-surface skeleton-pulse" />
        <div className="h-40 rounded-xl bg-surface skeleton-pulse" />
        <div className="h-64 rounded-xl bg-surface skeleton-pulse" />
      </div>
    );
  }

  if (!instance) {
    return (
      <Card className="p-12 text-center">
        <h2 className="text-xl font-semibold mb-2">{t("dash.instances.not_found")}</h2>
        <p className="text-text-secondary mb-4">{t("dash.instances.not_found_desc")}</p>
        <Link href="/dashboard/instances"><Button variant="outline">{t("dash.instances.back")}</Button></Link>
      </Card>
    );
  }

  const status = instance.status;
  const stopReason = stopReasonKey(instance);
  const isRunning = status === "running";
  const isStopped = status === "stopped";
  const isQueued = status === "queued" || status === "assigned" || status === "leased";
  const isTransitional = status === "stopping" || status === "restarting" || status === "starting";
  const isFailed = status === "failed";
  const isTerminal = ["completed", "failed", "cancelled", "terminated", "preempted"].includes(status);
  const pricingMode = resolveInstancePricingMode(instance);
  const showPreemptionBanner =
    preemptionNotice
    || status === "preempted"
    || (status === "queued" && (instance.preemption_count ?? 0) > 0);

  // Determine furthest reached step from timestamps + host assignment rather
  // than blindly mapping failed/cancelled → running. This fixes a bug where
  // jobs that failed during image pull (status=starting) incorrectly lit up
  // the entire timeline through "running". Truth sources:
  //   started_at → actually transitioned to running at some point
  //   host_id    → scheduler assigned a host
  //   status     → current state (authoritative for in-flight values)
  const waitSeconds = instance.submitted_at
    ? Math.max(0, Math.floor(Date.now() / 1000 - instance.submitted_at))
    : 0;
  const stuckProvisioning =
    (status === "starting" || status === "leased" || status === "assigned")
    && waitSeconds >= 600;

  const furthestStep: typeof STATUS_STEPS[number] = (() => {
    if (status === "completed") return "completed";
    if (status === "running") return "running";
    if (status === "failed" || status === "cancelled" || status === "terminated") {
      if (instance.started_at) return "running";
      const reason = String(instance.failure_reason || "").toLowerCase();
      if (reason.includes("starting") || reason.includes("leased")) return "starting";
      if (instance.host_id || instance.host_gpu_model) return "assigned";
      return "queued";
    }
    if (instance.started_at) return "running";
    if (status === "starting" || status === "leased") return "starting";
    if (status === "assigned" || instance.host_id) return "assigned";
    return "queued";
  })();
  const currentStepIdx = STATUS_STEPS.indexOf(furthestStep);

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex items-start justify-between gap-4">
        <div className="flex items-center gap-3">
          <Link href="/dashboard/instances">
            <Button variant="ghost" size="icon" className="h-8 w-8">
              <ArrowLeft className="h-4 w-4" />
            </Button>
          </Link>
          <div>
            <div className="flex items-center gap-2">
              {editingName ? (
                <form
                  className="flex items-center gap-1.5"
                  onSubmit={async (e) => {
                    e.preventDefault();
                    const trimmed = nameInput.trim();
                    if (!trimmed || trimmed === (instance.name || instance.job_id)) { setEditingName(false); return; }
                    try {
                      await renameInstance(instance.job_id, trimmed);
                      setInstance((prev) => prev ? { ...prev, name: trimmed } : prev);
                      toast.success("Instance renamed");
                    } catch (err) { toast.error(err instanceof Error ? err.message : "Rename failed"); }
                    setEditingName(false);
                  }}
                >
                  <input autoComplete="off" autoCapitalize="none" autoCorrect="off" spellCheck={false}
                    autoFocus
                    value={nameInput}
                    onChange={(e) => setNameInput(e.target.value)}
                    className="text-2xl font-bold bg-transparent border-b border-ice-blue/50 outline-none w-auto min-w-[120px]"
                    maxLength={128}
                    onKeyDown={(e) => { if (e.key === "Escape") setEditingName(false); }}
                  />
                  <button type="submit" className="text-emerald hover:text-emerald/80 transition-colors"><Check className="h-4 w-4" /></button>
                  <button type="button" onClick={() => setEditingName(false)} className="text-text-muted hover:text-accent-red transition-colors"><X className="h-4 w-4" /></button>
                </form>
              ) : (
                <>
                  <h1 className="text-2xl font-bold">{instance.name || instance.job_id}</h1>
                  {!readOnly && (
                    <button
                      onClick={() => { setNameInput(instance.name || instance.job_id); setEditingName(true); }}
                      className="text-text-muted hover:text-text-primary transition-colors"
                      title="Rename instance"
                    >
                      <Pencil className="h-3.5 w-3.5" />
                    </button>
                  )}
                </>
              )}
            </div>
            <p className="text-sm font-mono text-text-muted flex items-center gap-1.5">
              {instance.job_id}
              <button
                onClick={() => { navigator.clipboard.writeText(instance.job_id); toast.success("Copied"); }}
                className="text-text-muted hover:text-text-primary transition-colors"
                title="Copy instance ID"
              >
                <Copy className="h-3 w-3" />
              </button>
            </p>
            {(instance.source_template_id || instance.payload?.source_template_id) && (
              <Link
                href={`/dashboard/templates`}
                className="inline-flex items-center gap-1.5 mt-1.5 rounded-md border border-ice-blue/30 bg-ice-blue/5 px-2 py-0.5 text-[11px] text-ice-blue hover:bg-ice-blue/10 transition-colors"
                title="Launched from template"
              >
                <Zap className="h-3 w-3" />
                from template <code className="font-mono">{instance.source_template_id || instance.payload?.source_template_id}</code>
              </Link>
            )}
          </div>
        </div>
        <div className="flex items-center gap-2 flex-wrap justify-end">
          {/* Live / reconnecting / disconnected indicator */}
          {isLive && (
            <span
              className={`flex items-center gap-1.5 text-xs font-medium ${
                wsState.connected ? "text-emerald" : wsState.reconnecting ? "text-accent-gold" : "text-accent-red"
              }`}
              title={wsState.connected ? "Live" : wsState.reconnecting ? "Reconnecting…" : "Disconnected"}
            >
              <span className={`inline-block h-2 w-2 rounded-full ${
                wsState.connected ? "bg-emerald shadow-[0_0_6px_rgba(16,185,129,0.6)]" : wsState.reconnecting ? "bg-accent-gold animate-pulse shadow-[0_0_6px_rgba(234,179,8,0.5)]" : "bg-accent-red shadow-[0_0_6px_rgba(239,68,68,0.5)]"
              }`} />
              {wsState.connected ? "Live" : wsState.reconnecting ? "Reconnecting…" : "Disconnected"}
            </span>
          )}
          {/* Transitional state, gradient sweep text */}
          {isTransitional && (
            <span className="flex items-center gap-1.5 text-sm font-medium">
              <Loader2 className="h-4 w-4 brand-gradient-spinner" />
              <span className="brand-gradient-text">
                {status === "stopping" ? "Stopping…" : status === "starting" ? "Starting…" : "Restarting…"}
              </span>
            </span>
          )}
          {/* Queued/provisioning cancel */}
          {isQueued && !readOnly && (
            <Button
              variant="outline" size="sm"
              onClick={() => setConfirmAction("cancel")}
              disabled={actionPending}
              className="text-accent-red border-accent-red/30 hover:bg-accent-red/10"
            >
              <XCircle className="h-3.5 w-3.5" /> {t("dash.instances.cancel")}
            </Button>
          )}
          {/* Requeue failed, cancelled, or stuck assignment */}
          {(isFailed || status === "cancelled" || (isQueued && instance.host_id)) && !readOnly && (
            <Button variant="outline" size="sm" onClick={handleRequeue} disabled={actionPending}>
              <RotateCcw className="h-3.5 w-3.5" /> {t("dash.instances.requeue")}
            </Button>
          )}
          <Button variant="outline" size="sm" onClick={() => setLogsOpen(true)} data-testid="open-logs-window">
            <Terminal className="h-3.5 w-3.5" /> {t("dash.instances.logs_window.open")}
          </Button>
          {/* Reconcile for non-terminal instances */}
          {!isTerminal && !readOnly && (
            <Button variant="outline" size="sm" onClick={handleReconcile} disabled={actionPending}>
              <RefreshCw className="h-3.5 w-3.5" /> Reconcile
            </Button>
          )}
        </div>
      </div>

      {readOnly && <TeamContextBanner team={team} variant="instances" />}

      {/* B6.5: the plain-language reason this is waiting, above the timeline —
          the timeline says *that* it is queued, this says *why*. Rendered only
          while queued, because a placed instance has nothing to explain. */}
      {isQueued && placement && (
        <PlacementExplanation
          payload={placement.explanation}
          explained={placement.explained}
        />
      )}

      {/* Status Timeline */}
      <Card>
        <h2 className="text-sm font-semibold text-text-secondary mb-4">{t("dash.instances.timeline")}</h2>
        <div className="flex items-center gap-1">
          {STATUS_STEPS.map((step, i) => {
            const reached = i <= currentStepIdx;
            const isCurrent = i === currentStepIdx;
            return (
              <div key={step} className="flex items-center flex-1">
                <div className="flex flex-col items-center flex-1">
                  <div
                    className={`h-3 w-3 rounded-full border-2 ${
                      reached
                        ? isCurrent && (status === "failed" || status === "cancelled")
                          ? "border-accent-red bg-accent-red"
                          : "border-emerald bg-emerald"
                        : "border-text-muted/50 bg-text-muted/20"
                    }`}
                  />
                  <span className={`mt-1.5 text-xs capitalize ${reached ? "text-text-primary" : "text-text-muted"}`}>
                    {step}
                  </span>
                </div>
                {i < STATUS_STEPS.length - 1 && (
                  <div className={`h-0.5 flex-1 ${i < currentStepIdx ? "bg-emerald" : "bg-text-muted/30"}`} />
                )}
              </div>
            );
          })}
        </div>
        {(status === "failed" || status === "cancelled" || status === "terminated") && (
          <div className="mt-3 flex items-center gap-2">
            <Badge variant={status === "failed" ? "failed" : status === "terminated" ? "terminated" : "cancelled"}>
              {status}
            </Badge>
            <span className="text-xs text-text-muted">
              {t(instance.started_at ? "dash.instances.during_exec" : "dash.instances.before_start", { status })}
            </span>
          </div>
        )}
        {(isStopped || isTransitional) && (
          <div className="mt-3 flex items-center gap-2">
            <StatusBadge status={status} />
            <span className="text-xs text-text-muted">
              {isStopped ? "Instance is stopped. Storage billing continues." : ""}
              {status === "stopping" ? "Gracefully stopping container…" : ""}
              {status === "restarting" ? "Restarting container, data preserved…" : ""}
            </span>
          </div>
        )}
        {stuckProvisioning && (
          <div className="mt-3 flex items-start gap-2 rounded-md bg-accent-red/10 border border-accent-red/30 px-3 py-2">
            <AlertTriangle className="h-4 w-4 text-accent-red shrink-0 mt-0.5" />
            <span className="text-xs text-text-secondary">
              Provisioning has taken over 10 minutes ({formatUptime(waitSeconds)}).
              Large image pulls or a busy host can cause delays, try Requeue, pick &quot;Any GPU&quot;,
              or check host logs. The job will auto-fail if stuck too long.
            </span>
          </div>
        )}
        {(status === "queued" || status === "assigned" || status === "leased" || status === "starting") && (
          <div className="mt-3 flex items-start gap-2 rounded-md bg-amber-500/10 border border-amber-500/20 px-3 py-2">
            <Info className="h-4 w-4 text-amber-500 shrink-0 mt-0.5" />
            <span className="text-xs text-text-secondary">
              {status === "starting" || status === "leased"
                ? `Host ${instance.host_id || "worker"} is pulling your image and starting the container, large CUDA images can take several minutes.`
                : status === "assigned"
                ? `Host ${instance.host_id || "assigned"} is preparing your instance, worker should claim the lease within ~30s.`
                : instance.queue_reason_detail
                  || (instance.gpu_model
                    ? t("dash.instances.queue_waiting_gpu", { gpu: instance.gpu_model })
                    : t("dash.instances.queue_waiting_any"))}
            </span>
          </div>
        )}

        {/* B6.5: the attempts behind the five pills above, and the current
            lease. The pills say which phase; this says how many tries it took
            and what failed. `placement_explanation` is deliberately absent —
            see `attempt-timeline.tsx`. */}
        {(attempts.length > 0 || lease) && (
          <div className="mt-4 border-t border-border pt-4">
            <h3 className="mb-3 text-xs font-semibold text-text-secondary">
              Scheduling attempts
            </h3>
            <AttemptTimeline attempts={attempts} lease={lease} />
          </div>
        )}

        <div className="mt-4 border-t border-border pt-4 flex flex-col gap-4">
          <div role="status" aria-label="Instance synchronization">
            <h3 className="mb-2 text-xs font-semibold text-text-secondary">
              State Synchronization
            </h3>
            <DesiredObservedBadge
              jobStatus={status}
              observationStatus={observationStatus}
              activeAttemptId={currentAttempt?.attempt_id ?? null}
              activeAttemptStatus={currentAttempt?.status ?? null}
              leaseAttemptId={lease?.attempt_id ?? null}
              leaseStatus={lease?.status || null}
              leaseExpiresAt={lease?.expires_at ?? null}
              leaseClaimDeadline={lease?.claim_deadline ?? null}
            />
          </div>
        </div>
      </Card>

      {receipt ? (
        <ReceiptCard
          receipt={receipt}
          footer={!readOnly ? <ReceiptShareControl jobId={instance.job_id} /> : null}
        />
      ) : (
        <CostMeterCard instance={instance} />
      )}

      <SpendCapCard
        jobId={instance.job_id}
        live={isLive}
        terminal={isTerminal}
        readOnly={readOnly}
        status={status}
      />

      {/* Spot preemption banner */}
      {stopReason && (
        <div className="rounded-lg border border-border bg-surface px-4 py-3 text-sm text-text-secondary" data-testid="instance-stop-reason">
          {t(stopReason.key, { error: stopReason.error })}
          {stopReason.time && <span className="text-text-muted"> ({stopReason.time})</span>}{" "}
          <button className="underline underline-offset-2 hover:text-text-primary" onClick={() => setLogsOpen(true)}>
            {t("dash.instances.logs_window.see_logs")}
          </button>
        </div>
      )}
      <InstanceLogsDialog
        jobId={instance.job_id}
        open={logsOpen}
        onClose={() => setLogsOpen(false)}
        live={isRunning || isTransitional || isQueued}
      />
      {showPreemptionBanner && (
        <div className="rounded-lg border border-amber-500/30 bg-amber-500/10 p-4 flex items-start gap-3">
          <AlertTriangle className="h-5 w-5 text-amber-400 mt-0.5 shrink-0" />
          <div className="flex-1 min-w-0 space-y-1">
            <p className="text-sm font-medium text-amber-200">{t("dash.instances.preempted_title")}</p>
            <p className="text-sm text-text-secondary">{t("dash.instances.preempted_desc")}</p>
            {status === "queued" && (instance.preemption_count ?? 0) > 0 && (
              <p className="text-xs text-text-muted">{t("dash.instances.preempted_requeue")}</p>
            )}
            {(instance.preemption_count ?? 0) > 0 && (
              <p className="text-xs font-mono text-text-muted">
                {t("dash.instances.preemption_count", { count: instance.preemption_count ?? 0 })}
              </p>
            )}
          </div>
        </div>
      )}

      {/* Job Error Banner */}
      {jobError && (
        <div className="rounded-lg border border-accent-red/30 bg-accent-red/10 p-4 flex items-start gap-3">
          <AlertTriangle className="h-5 w-5 text-accent-red mt-0.5 shrink-0" />
          <div className="flex-1 min-w-0">
            <p className="text-sm font-medium text-accent-red">Error</p>
            <p className="text-sm text-text-secondary mt-1">{jobError}</p>
          </div>
          <button onClick={() => setJobError(null)} className="text-text-muted hover:text-text-primary">
            <XCircle className="h-4 w-4" />
          </button>
        </div>
      )}

      {/* Stats Grid */}
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <Card className="flex items-center gap-3">
          <div className="flex h-10 w-10 items-center justify-center rounded-lg bg-ice-blue/10">
            <Cpu className="h-5 w-5 text-ice-blue" />
          </div>
          <div>
            <p className="text-xs text-text-muted">{t("dash.instances.label_gpu")}</p>
            <p className="font-medium">
              {instance.gpu_type || instance.host_gpu || instance.gpu_model || instance.gpu_display
                || (instance.host_id ? t("dash.instances.auto") : "Pending assignment")}
            </p>
          </div>
        </Card>

        <Card className="flex items-center gap-3">
          <div className="flex h-10 w-10 items-center justify-center rounded-lg bg-emerald/10">
            <Clock className="h-5 w-5 text-emerald" />
          </div>
          <div>
            <p className="text-xs text-text-muted">{t("dash.instances.label_duration")}</p>
            <p className="font-medium font-mono">
              {receipt
                ? formatDuration(receipt.billed_seconds)
                : instance.duration_sec
                ? formatDuration(instance.duration_sec)
                : instance.elapsed_sec
                  ? formatDuration(instance.elapsed_sec)
                  : instance.wait_elapsed_sec
                    ? isTerminal
                      ? `waited ${Math.max(1, Math.round(instance.wait_elapsed_sec / 60))}m`
                      : `${Math.max(1, Math.round(instance.wait_elapsed_sec / 60))}m waiting`
                    : "-"}
            </p>
          </div>
        </Card>

        <Card className="flex items-center gap-3">
          <div className="flex h-10 w-10 items-center justify-center rounded-lg bg-accent-gold/10">
            <DollarSign className="h-5 w-5 text-accent-gold" />
          </div>
          <div>
            <p className="text-xs text-text-muted">{t("dash.instances.label_cost")}</p>
            <p className="font-medium font-mono">
              {receipt
                ? formatMicros(receipt.total_micros, { exact: true })
                : steadyCost != null
                  ? `${instance.cost_is_estimate ? "~" : ""}$${steadyCost.toFixed(2)}`
                  : "-"}
            </p>
          </div>
        </Card>

        <Card className="flex items-center gap-3">
          <div className="flex h-10 w-10 items-center justify-center rounded-lg bg-accent-red/10">
            <Server className="h-5 w-5 text-accent-red" />
          </div>
          <div>
            <p className="text-xs text-text-muted">{t("dash.instances.label_host")}</p>
            <p className="font-medium">
              {instance.host_id ? (
                <Link href={`/dashboard/hosts/${instance.host_id}`} className="text-ice-blue hover:underline">
                  {instance.host_id.slice(0, 12)}
                </Link>
              ) : (
                t("dash.instances.unassigned")
              )}
            </p>
          </div>
        </Card>
      </div>

      <GpuTelemetryCard jobId={instance.job_id} live={isRunning || isTransitional} />

      {/* Pricing card */}
      <Card>
        <div className="flex items-center gap-2 mb-3">
          <DollarSign className="h-4 w-4 text-accent-gold" />
          <h2 className="text-sm font-semibold text-text-secondary">{t("dash.instances.pricing_card")}</h2>
          <InstancePricingModeBadge instance={instance} className="ml-auto" />
        </div>
        <div className="grid gap-3 sm:grid-cols-3 text-sm">
          <div>
            <p className="text-xs text-text-muted">{t("dash.instances.pricing_rate")}</p>
            <p className="font-mono font-medium mt-0.5">
              {pricingMode === "spot" && instance.spot_rate_cad != null
                ? `$${instance.spot_rate_cad.toFixed(2)}/hr`
                : instance.rate_per_hour_cad != null
                  ? `$${instance.rate_per_hour_cad.toFixed(2)}/hr${instance.rate_is_estimate ? " (est.)" : ""}`
                  : steadyCost != null && instance.elapsed_sec
                    ? `~$${((steadyCost / (instance.elapsed_sec / 3600)) || 0).toFixed(2)}/hr`
                    : "-"}
            </p>
          </div>
          <div>
            <p className="text-xs text-text-muted">{t("dash.instances.label_cost")}</p>
            <p className="font-mono font-medium mt-0.5">
              {receipt
                ? formatMicros(receipt.total_micros, { exact: true })
                : steadyCost != null
                  ? `${instance.cost_is_estimate ? "~" : ""}$${steadyCost.toFixed(2)}`
                  : "-"}
            </p>
          </div>
          {/* Only an instance launched as spot before spot was retired was ever preempted. */}
          {(instance.preemption_count ?? 0) > 0 && (
            <div>
              <p className="text-xs text-text-muted">{t("dash.instances.preemption_count_label")}</p>
              <p className="font-mono font-medium mt-0.5">{instance.preemption_count}</p>
            </div>
          )}
        </div>
        {pricingMode === "spot" && instance.spot_rate_cad != null && (
          <p className="text-xs text-text-muted mt-3">{t("dash.instances.spot_rate_locked")}</p>
        )}
      </Card>

      {(isRunning || isTransitional) && <ResumeProtection instance={instance} />}

      {/* Attached Volumes */}
      {instance.attached_volumes && instance.attached_volumes.length > 0 && (
        <Card>
          <div className="flex items-center gap-2 mb-3">
            <HardDrive className="h-4 w-4 text-ice-blue" />
            <h2 className="text-sm font-semibold text-text-secondary">Attached Volumes</h2>
            <span className="ml-auto text-xs text-text-muted font-mono">
              {instance.attached_volumes.length} volume{instance.attached_volumes.length > 1 ? "s" : ""}
              {instance.storage_cost_cad != null && instance.storage_cost_cad > 0 && (
                <> · ${instance.storage_cost_cad.toFixed(2)}</>
              )}
            </span>
          </div>
          <div className="grid gap-2 sm:grid-cols-2">
            {instance.attached_volumes.map((vol) => (
              <Link
                key={vol.volume_id}
                href={`/dashboard/volumes`}
                className="flex items-center gap-3 rounded-lg border border-border/50 p-3 hover:border-ice-blue/30 hover:bg-ice-blue/[0.03] transition-all group"
              >
                <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg bg-ice-blue/10 group-hover:bg-ice-blue/15 transition-colors">
                  <HardDrive className="h-4 w-4 text-ice-blue" />
                </div>
                <div className="flex-1 min-w-0">
                  <p className="text-sm font-medium truncate group-hover:text-ice-blue transition-colors">
                    {vol.name}
                    {vol.encrypted && <Lock className="inline h-3 w-3 text-accent-gold ml-1.5" />}
                  </p>
                  <p className="text-xs text-text-muted font-mono mt-0.5">
                    {vol.size_gb} GB · {vol.mount_path} · {vol.mode}
                  </p>
                </div>
              </Link>
            ))}
          </div>
        </Card>
      )}

      {/* Logs, shown first, above terminal */}
      <Card>
        <div className="flex items-center gap-2 mb-3">
          <Terminal className="h-4 w-4 text-text-muted" />
          <h2 className="text-sm font-semibold text-text-secondary">{t("dash.instances.logs")}</h2>
          {status === "queued" && (
            <span className="ml-auto flex items-center gap-1.5 text-xs text-accent-gold">
              <Loader2 className="h-3 w-3 animate-spin" />
              Waiting for assignment…
            </span>
          )}
          {(status === "assigned" || status === "leased" || status === "starting") && (
            <span className="ml-auto flex items-center gap-1.5 text-xs text-ice-blue">
              <Loader2 className="h-3 w-3 animate-spin" />
              {status === "assigned"
                ? "Host assigned, preparing…"
                : "Pulling image & starting container…"}
            </span>
          )}
        </div>
        <LogViewer
          jobId={id}
          refreshToken={`${status}-${instance.retries ?? 0}-${instance.relaunch_count ?? 0}-${instance.updated_at ?? instance.submitted_at}`}
          live={isRunning || status === "starting" || status === "assigned" || status === "queued" || status === "leased"}
          wsLogs={wsLogs}
          wsConnected={wsState.connected}
        />
      </Card>

      {/* Terminal Card, controls in card header, terminal below */}
      {(isRunning || status === "starting" || isStopped) && (
        <Card>
          <div className="flex items-center justify-between mb-3">
            <div className="flex items-center gap-2">
              <Terminal className="h-4 w-4 text-text-muted" />
              <h2 className="text-sm font-semibold text-text-secondary">Terminal</h2>
              {!readOnly && (isRunning || status === "starting") && (
                <Button size="sm" variant="outline" onClick={() => { setShowTerminal(!showTerminal); if (!terminalMounted) setTerminalMounted(true); }} className="ml-2 h-7 text-xs">
                  {showTerminal ? "Hide" : "Open"}
                </Button>
              )}
            </div>
            {!readOnly && (
              <div className="flex items-center gap-2">
                {isRunning && (
                  <>
                    <Button size="sm" variant="outline" onClick={() => setConfirmAction("restart")} disabled={actionPending} className="h-7 text-xs">
                      <RefreshCw className="h-3 w-3" /> Restart
                    </Button>
                    <Button size="sm" variant="outline" onClick={() => setSnapshotOpen(true)} disabled={actionPending} className="h-7 text-xs text-accent-cyan border-accent-cyan/30 hover:bg-accent-cyan/10">
                      <Camera className="h-3 w-3" /> Save as Template
                    </Button>
                    <Button size="sm" variant="outline" onClick={() => setConfirmAction("stop")} disabled={actionPending} className="h-7 text-xs text-accent-gold border-accent-gold/30 hover:bg-accent-gold/10">
                      <Square className="h-3 w-3" /> Stop
                    </Button>
                    <Button size="sm" variant="outline" onClick={() => setConfirmAction("terminate")} disabled={actionPending} className="h-7 text-xs text-accent-red border-accent-red/30 hover:bg-accent-red/10">
                      <Zap className="h-3 w-3" /> Terminate
                    </Button>
                  </>
                )}
                {isStopped && (
                  <>
                    <Button size="sm" onClick={() => setConfirmAction("start")} disabled={actionPending} className="h-7 text-xs bg-emerald hover:bg-emerald/80 text-white">
                      <Play className="h-3 w-3" /> Start
                    </Button>
                    <Button size="sm" variant="outline" onClick={() => setConfirmAction("restart")} disabled={actionPending} className="h-7 text-xs">
                      <RefreshCw className="h-3 w-3" /> Restart
                    </Button>
                    <Button size="sm" variant="outline" onClick={() => setConfirmAction("terminate")} disabled={actionPending} className="h-7 text-xs text-accent-red border-accent-red/30 hover:bg-accent-red/10">
                      <Zap className="h-3 w-3" /> Terminate
                    </Button>
                  </>
                )}
              </div>
            )}
          </div>
          {/* Connection Info, visible whenever SSH proxy is available */}
          {isRunning && instance.interactive !== false && (() => {
            const sshPort = instance.ssh_port || publicSshPort(instance.job_id);
            if (!sshPort && !instance.ssh_status) return null;
            return (
            <div className="rounded-lg bg-ice-blue/5 border border-ice-blue/20 mb-3 px-3 py-2 space-y-2">
              <div className="flex items-center gap-3">
                <Globe className="h-4 w-4 text-ice-blue shrink-0" />
                <div className="flex items-center gap-2 flex-1 min-w-0">
                  <span className="text-xs text-text-muted shrink-0">SSH:</span>
                  <code className="text-xs font-mono text-ice-blue select-all truncate">
                    {gatewaySshCommand(instance.job_id, sshPort || 22)}
                  </code>
                </div>
                <button
                  onClick={() => { navigator.clipboard.writeText(gatewaySshCommand(instance.job_id, sshPort || 22)); toast.success("Copied SSH command"); }}
                  className="text-text-muted hover:text-ice-blue transition-colors shrink-0"
                  title="Copy SSH command"
                >
                  <Copy className="h-3.5 w-3.5" />
                </button>
                <button
                  onClick={() => setShowConnectModal(true)}
                  className="text-text-muted hover:text-ice-blue transition-colors shrink-0"
                  title="More connection details"
                >
                  <Info className="h-3.5 w-3.5" />
                </button>
              </div>
              {/* Gate P2 parity: the same fingerprint `open_instance_access`
                  hands the agent, against the same host and port shown above. */}
              <HostKeyVerification
                host={SSH_HOST}
                port={sshPort || 22}
                fingerprint={instance.host_key_fingerprint}
              />
              {instance.ssh_status?.root_password ? (
                <RootPasswordRow password={instance.ssh_status.root_password} />
              ) : null}
            </div>
            );
          })()}
          {readOnly && (isRunning || status === "starting") && (
            <p className="text-sm text-text-muted">
              Team viewers cannot open the web terminal. Ask a team admin or member for shell access.
            </p>
          )}
          {!readOnly && terminalMounted && (isRunning || status === "starting") && (
            <div className="h-[500px] rounded-lg overflow-hidden border border-border" style={{ display: showTerminal ? undefined : "none" }}>
              <WebTerminal instanceId={id} onClose={() => setShowTerminal(false)} />
            </div>
          )}
        </Card>
      )}

      {/* Details, at bottom */}
      <Card>
        <h2 className="text-sm font-semibold text-text-secondary mb-3">{t("dash.instances.details")}</h2>
        <dl className="grid gap-y-2 gap-x-6 text-sm sm:grid-cols-2">
          <div className="flex justify-between sm:block">
            <dt className="text-text-muted">{t("dash.instances.docker_image")}</dt>
            <dd className="font-mono">{instance.docker_image || "-"}</dd>
          </div>
          <div className="flex justify-between sm:block">
            <dt className="text-text-muted">{t("dash.instances.pricing_tier")}</dt>
            <dd className="capitalize">{instance.tier || "standard"}</dd>
          </div>
          <div className="flex justify-between sm:block">
            <dt className="text-text-muted">{t("dash.instances.submitted")}</dt>
            <dd>{(instance.submitted_at || instance.created_at) ? new Date((instance.submitted_at || instance.created_at!) * 1000).toLocaleString() : "-"}</dd>
          </div>
          <div className="flex justify-between sm:block">
            <dt className="text-text-muted">{t("dash.instances.job_id")}</dt>
            <dd className="font-mono text-text-muted flex items-center gap-1.5">
              {instance.job_id}
              <button
                onClick={() => { navigator.clipboard.writeText(instance.job_id); toast.success("Copied"); }}
                className="text-text-muted hover:text-text-primary transition-colors shrink-0"
                title="Copy instance ID"
              >
                <Copy className="h-3 w-3" />
              </button>
            </dd>
          </div>
          {instance.host_gpu && (
            <div className="flex justify-between sm:block">
              <dt className="text-text-muted">GPU</dt>
              <dd className="font-medium">{instance.host_gpu}{instance.host_vram_gb ? ` · ${instance.host_vram_gb} GB VRAM` : ""}</dd>
            </div>
          )}
          {instance.started_at && (
            <div className="flex justify-between sm:block">
              <dt className="text-text-muted">Started</dt>
              <dd>{new Date(Number(instance.started_at) * 1000).toLocaleString()}</dd>
            </div>
          )}
          {instance.started_at && isRunning && (
            <div className="flex justify-between sm:block">
              <dt className="text-text-muted">Uptime</dt>
              <dd key={uptickKey}>{formatUptime(Date.now() / 1000 - Number(instance.started_at))}</dd>
            </div>
          )}
          {instance.completed_at && (
            <div className="flex justify-between sm:block">
              <dt className="text-text-muted">Completed</dt>
              <dd>{new Date(Number(instance.completed_at) * 1000).toLocaleString()}</dd>
            </div>
          )}
        </dl>
      </Card>

      {/* Connect Modal */}
      {showConnectModal && isRunning && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 backdrop-blur-sm" onClick={() => setShowConnectModal(false)}>
          <div className="w-full max-w-lg mx-4 rounded-xl border border-border bg-surface p-6 shadow-2xl" onClick={(e) => e.stopPropagation()}>
            <div className="flex items-center justify-between mb-4">
              <div className="flex items-center gap-2">
                <Globe className="h-5 w-5 text-ice-blue" />
                <h2 className="text-lg font-semibold">Connection Details</h2>
              </div>
              <button onClick={() => setShowConnectModal(false)} className="text-text-muted hover:text-text-primary">
                <XCircle className="h-5 w-5" />
              </button>
            </div>

            {instance.host_ip ? (
              <div className="space-y-4">
                {/* SSH setup notice, surfaced when the worker reports a problem
                    so customers see "why can't I SSH in?" without digging through logs. */}
                {instance.ssh_status && !instance.ssh_status.ok && (
                  <div
                    className={`rounded-lg p-3 border text-xs ${
                      instance.ssh_status.level === "error"
                        ? "bg-red-500/10 border-red-500/30 text-red-200"
                        : "bg-amber-500/10 border-amber-500/30 text-amber-200"
                    }`}
                    role="status"
                  >
                    <div className="flex items-start gap-2">
                      <AlertTriangle className="h-4 w-4 mt-0.5 shrink-0" />
                      <div className="space-y-1">
                        <p className="font-medium">
                          {instance.ssh_status.key_count === 0
                            ? "No SSH keys uploaded"
                            : !instance.ssh_status.sshd_present
                            ? "SSH daemon unavailable in this image"
                            : !instance.ssh_status.sshd_started
                            ? "SSH daemon failed to start"
                            : "SSH setup incomplete"}
                        </p>
                        <p className="opacity-80">
                          {instance.ssh_status.key_count === 0 ? (
                            <>
                              Add a public key at{" "}
                              <Link href="/dashboard/settings#api-keys" className="underline">
                                Settings, API &amp; SSH
                              </Link>
                              . The web terminal below works without a key.
                            </>
                          ) : !instance.ssh_status.sshd_present ? (
                            <>
                              This image doesn&apos;t ship OpenSSH server and one couldn&apos;t be installed.
                              The web terminal still works. To get direct SSH, relaunch with a compatible image
                              (Ubuntu, Debian, NVIDIA CUDA, PyTorch, etc.).
                            </>
                          ) : (
                            <>{instance.ssh_status.summary || "Use the web terminal below."}</>
                          )}
                        </p>
                      </div>
                    </div>
                  </div>
                )}
                <div className="rounded-lg p-3 border bg-ice-blue/5 border-ice-blue/30">
                  <div className="flex items-center gap-1.5 mb-1.5">
                    <p className="text-xs font-medium text-text-secondary">SSH Connect</p>
                    <div className="group relative">
                      <Info className="h-3 w-3 text-text-muted cursor-help" />
                      <div className="absolute bottom-full left-1/2 -translate-x-1/2 mb-1 hidden group-hover:block z-10 w-56 rounded-md bg-surface-overlay border border-border p-2 text-xs text-text-muted shadow-lg">
                        Connect via Xcelsior&apos;s SSH proxy. Your SSH keys from Settings are automatically injected.
                      </div>
                    </div>
                  </div>
                  <div className="flex items-center gap-2">
                    <code className="flex-1 text-sm font-mono text-ice-blue bg-background rounded px-2.5 py-2 select-all border border-border">
                      {gatewaySshCommand(instance.job_id, instance.ssh_port || 22)}
                    </code>
                    <button
                      onClick={() => { navigator.clipboard.writeText(gatewaySshCommand(instance.job_id, instance.ssh_port || 22)); toast.success("Copied"); }}
                      className="text-text-muted hover:text-text-primary transition-colors shrink-0"
                      title="Copy"
                    >
                      <Copy className="h-3.5 w-3.5" />
                    </button>
                  </div>
                  <HostKeyVerification
                    host={SSH_HOST}
                    port={instance.ssh_port || 22}
                    fingerprint={instance.host_key_fingerprint}
                  />
                  {instance.ssh_status?.root_password && (
                    <RootPasswordRow password={instance.ssh_status.root_password} />
                  )}
                </div>
                <DirectAccessSection instance={instance} />
                <dl className="grid gap-y-2 gap-x-6 text-sm sm:grid-cols-2 pt-2 border-t border-border">
                  {instance.host_gpu && (
                    <div>
                      <dt className="text-text-muted text-xs">GPU</dt>
                      <dd className="font-medium">{instance.host_gpu}{instance.host_vram_gb ? ` · ${instance.host_vram_gb} GB` : ""}</dd>
                    </div>
                  )}
                  {instance.host_id && (
                    <div>
                      <dt className="text-text-muted text-xs">Host</dt>
                      <dd className="font-mono text-xs">{instance.host_id}</dd>
                    </div>
                  )}
                  {instance.ssh_port && (
                    <div>
                      <dt className="text-text-muted text-xs">SSH Port</dt>
                      <dd className="font-mono">{instance.ssh_port}</dd>
                    </div>
                  )}
                  {instance.container_name && (
                    <div>
                      <dt className="text-text-muted text-xs">Container</dt>
                      <dd className="font-mono text-xs">{instance.container_name}</dd>
                    </div>
                  )}
                </dl>
              </div>
            ) : (
              <div className="rounded-lg border border-accent-gold/30 bg-accent-gold/5 p-4">
                <div className="flex items-start gap-2">
                  <Clock className="h-4 w-4 text-accent-gold shrink-0 mt-0.5" />
                  <div>
                    <p className="text-sm font-medium text-accent-gold">Waiting for host assignment</p>
                    <p className="text-xs text-text-muted mt-1">Connection details will appear once the scheduler assigns a GPU host.</p>
                  </div>
                </div>
              </div>
            )}
          </div>
        </div>
      )}

      {/* P3: the retention clock, beside the lever that stops it.
          `isTerminal` was computed and unused until now. */}
      {isTerminal && instance?.job_id && (
        <div className="mt-6">
          <ArtifactRetentionCard jobId={instance.job_id} />
        </div>
      )}

      {/* Confirm dialog */}
      {confirmAction && (
        <ConfirmDialog
          open
          title={CONFIRM_CONFIGS[confirmAction].title}
          description={CONFIRM_CONFIGS[confirmAction].description}
          confirmLabel={CONFIRM_CONFIGS[confirmAction].confirmLabel}
          cancelLabel={t("common.cancel")}
          variant={CONFIRM_CONFIGS[confirmAction].variant}
          onConfirm={() => executeAction(confirmAction)}
          onCancel={() => setConfirmAction(null)}
        />
      )}

      {/* Save as Template dialog */}
      <SaveAsTemplateDialog
        open={snapshotOpen}
        instanceId={instance?.job_id ?? ""}
        defaultName={instance?.name || undefined}
        onClose={() => setSnapshotOpen(false)}
      />
    </div>
  );
}
