"use client";

import { apiFetch } from "@/lib/api";
import { knownVramGb, sumKnownVram } from "./host-vram";

import React, { useState, useEffect } from "react";
import { useAuth } from "@/lib/auth";
import {
  Shield,
  ShieldCheck,
  AlertTriangle,
  CheckCircle,
  Clock,
  Cpu,
  Layers,
  Loader2,
  RefreshCw,
  Zap,
  Search,
  Database,
  Calendar,
  XCircle,
  Activity,
  Server,
  Terminal,
  FileText,
  BadgeAlert,
  Sliders,
  Check,
  ChevronRight,
  User,
  BarChart3,
  HardDrive,
  Gauge,
} from "lucide-react";
import { cn } from "@/lib/utils";
import Link from "next/link";

// Custom UI Components matching the premium system style
const Card = ({ children, className }: { children: React.ReactNode; className?: string }) => (
  <div className={cn("rounded-xl border border-border bg-surface p-6 shadow-xl backdrop-blur-md transition-all hover:shadow-2xl hover:border-border-hover", className)}>
    {children}
  </div>
);

const Button = ({
  children,
  onClick,
  disabled,
  variant = "primary",
  size = "md",
  className,
}: {
  children: React.ReactNode;
  onClick?: () => void;
  disabled?: boolean;
  variant?: "primary" | "secondary" | "danger" | "success" | "outline";
  size?: "sm" | "md" | "lg";
  className?: string;
}) => {
  const baseStyle = "inline-flex items-center justify-center font-medium rounded-lg transition-all focus:outline-none disabled:opacity-50 disabled:cursor-not-allowed active:scale-[0.98]";

  const variants = {
    primary: "bg-accent-cyan hover:bg-accent-cyan/80 text-background font-semibold shadow-[0_0_12px_rgba(0,212,255,0.3)]",
    secondary: "bg-surface-hover hover:bg-surface-active border border-border text-text-primary",
    danger: "bg-accent-red/20 hover:bg-accent-red/30 border border-accent-red/40 text-accent-red font-semibold",
    success: "bg-emerald/20 hover:bg-emerald/30 border border-emerald/40 text-emerald font-semibold",
    outline: "bg-transparent border border-border hover:bg-surface-hover text-text-primary",
  };

  const sizes = {
    sm: "px-3 py-1.5 text-xs gap-1.5",
    md: "px-4 py-2 text-sm gap-2",
    lg: "px-5 py-2.5 text-base gap-2.5",
  };

  return (
    <button
      onClick={onClick}
      disabled={disabled}
      className={cn(baseStyle, variants[variant], sizes[size], className)}
    >
      {children}
    </button>
  );
};

const Badge = ({
  children,
  variant = "info",
}: {
  children: React.ReactNode;
  variant?: "info" | "warning" | "danger" | "success" | "critical";
}) => {
  const styles = {
    info: "bg-ice-blue/10 border border-ice-blue/30 text-ice-blue",
    warning: "bg-accent-gold/10 border border-accent-gold/30 text-accent-gold",
    danger: "bg-accent-red/10 border border-accent-red/30 text-accent-red",
    success: "bg-emerald/10 border border-emerald/30 text-emerald",
    critical: "bg-red-500/20 border border-red-500 text-red-200 animate-pulse",
  };

  return (
    <span className={cn("inline-flex items-center gap-1 rounded px-2 py-0.5 text-xs font-semibold uppercase tracking-wider", styles[variant])}>
      {children}
    </span>
  );
};

// Main Page Component
export default function ControlPlaneAdminPage() {
  const { user } = useAuth();
  const [activeTab, setActiveTab] = useState<"scheduler" | "hosts" | "findings" | "alerts" | "tasks" | "mcp">("scheduler");

  // Data State
  const [jobs, setJobs] = useState<any[]>([]);
  const [hosts, setHosts] = useState<any[]>([]);
  const [findings, setFindings] = useState<any[]>([]);
  // The alert ledger (control_plane/ops_alerts.py): every alert episode, kept
  // until someone records what it was. Fetched whole and filtered here, so the
  // 10-second poll never reads a stale view choice.
  const [opsAlerts, setOpsAlerts] = useState<any[]>([]);
  const [alertView, setAlertView] = useState<"untriaged" | "open" | "all">("untriaged");
  const [triageNotes, setTriageNotes] = useState<Record<string, string>>({});
  const [triageError, setTriageError] = useState<string | null>(null);
  const [tasks, setTasks] = useState<any[]>([]);

  // MCP State
  const [mcpAudits, setMcpAudits] = useState<any[]>([]);
  const [mcpFunnel, setMcpFunnel] = useState<any>(null);
  const [mcpClients, setMcpClients] = useState<any[]>([]);

  // Findings Filters State
  const [findingResourceFilter, setFindingResourceFilter] = useState("all");
  const [findingTypeFilter, setFindingTypeFilter] = useState("all");
  const [findingSeverityFilter, setFindingSeverityFilter] = useState("all");
  const [findingGroupBy, setFindingGroupBy] = useState<"none" | "resource_type" | "finding_type">("none");
  const [expandedFindingId, setExpandedFindingId] = useState<string | null>(null);

  // Loading & Action State
  const [loading, setLoading] = useState(true);
  const [refreshing, setRefreshing] = useState(false);
  const [actionPending, setActionPending] = useState<string | null>(null);
  const [searchQuery, setSearchQuery] = useState("");

  // Stats
  const [schedulerStatus, setSchedulerStatus] = useState({ ok: true, reason: "Operational", activeLeases: 0 });
  const [reconcilerStatus, setReconcilerStatus] = useState({ ok: true, lastRun: "Just now", findingsCount: 0 });

  const fetchAllData = async () => {
    setRefreshing(true);
    try {
      // `apiFetch`, not a bare `fetch` with a hand-built Authorization header.
      //
      // That header read `localStorage.getItem("token")`, and **nothing in this
      // codebase writes that key** — six read sites, zero writes. So it always
      // sent `Bearer ` with an empty token. The page worked anyway, by two
      // defaults lining up: `_get_current_user` extracts an empty token from
      // the `Bearer ` prefix, falls through to the session cookie, and `fetch`
      // sends that cookie because same-origin requests default to
      // `credentials: "same-origin"`. Neither was stated anywhere.
      //
      // What it did cost is session recovery: a bare fetch skips `apiFetch`'s
      // 401 refresh-and-retry, so an expired token emptied every panel on this
      // page at once with no sign of why.
      // Named `*Res` rather than reusing the state names: destructuring to
      // `findings` here would shadow the `findings` state in this scope.
      const [findingsRes, jobsRes, hostsRes, tasksRes, auditsRes, funnelRes, clientsRes, alertsRes] = await Promise.allSettled([
        apiFetch<{ findings?: unknown[] }>("/api/admin/reconciler/findings?status=open"),
        apiFetch<{ jobs?: unknown[] }>("/api/admin/control-plane/jobs"),
        apiFetch<{ hosts?: unknown[] }>("/hosts?active_only=false"),
        apiFetch<{ tasks?: unknown[] }>("/api/admin/control-plane/scheduled-tasks"),
        apiFetch<{ audits?: unknown[] }>("/api/v1/mcp/tool-audit"),
        apiFetch<{ funnel?: unknown }>("/api/v1/mcp/activation-funnel"),
        apiFetch<{ clients?: unknown[] }>("/api/oauth/clients"),
        apiFetch<{ alerts?: unknown[] }>("/api/admin/ops/alerts?view=all&limit=300"),
      ]);
      // Settled individually: one failing panel must not blank the other three.
      if (findingsRes.status === "fulfilled") setFindings(findingsRes.value.findings || []);
      if (jobsRes.status === "fulfilled") setJobs(jobsRes.value.jobs || []);
      if (hostsRes.status === "fulfilled") setHosts(hostsRes.value.hosts || []);
      if (tasksRes.status === "fulfilled") setTasks(tasksRes.value.tasks || []);
      if (auditsRes.status === "fulfilled") setMcpAudits(auditsRes.value.audits || []);
      if (funnelRes.status === "fulfilled") setMcpFunnel(funnelRes.value.funnel || null);
      if (clientsRes.status === "fulfilled") setMcpClients(clientsRes.value.clients || []);
      if (alertsRes.status === "fulfilled") setOpsAlerts(alertsRes.value.alerts || []);
    } catch (err) {
      console.error("Failed to fetch control plane data", err);
    } finally {
      setLoading(false);
      setRefreshing(false);
    }
  };

  const handleRevokeClient = async (clientId: string) => {
    setActionPending(`revoke-${clientId}`);
    try {
      await apiFetch(`/api/oauth/clients/${clientId}`, { method: "DELETE" });
      await fetchAllData();
    } catch (err) {
      console.error(err);
    } finally {
      setActionPending(null);
    }
  };

  useEffect(() => {
    fetchAllData();
    const interval = setInterval(fetchAllData, 10000); // Poll every 10s
    return () => clearInterval(interval);
  }, []);

  // Compute live counts and statuses
  useEffect(() => {
    const activeLeasesCount = jobs.filter(j => j.status === "running").length;
    setSchedulerStatus({
      ok: true,
      reason: "Operational",
      activeLeases: activeLeasesCount,
    });
    setReconcilerStatus({
      ok: true,
      lastRun: tasks.find(t => t.task_name === "reconciler")?.last_run_at
        ? new Date(tasks.find(t => t.task_name === "reconciler")?.last_run_at).toLocaleTimeString()
        : "Just now",
      findingsCount: findings.length,
    });
  }, [jobs, tasks, findings]);

  const handleDrain = async (hostId: string, currentStatus: string) => {
    const action = currentStatus === "draining" ? "undrain" : "drain";
    setActionPending(`host-${hostId}`);
    try {
      // `apiFetch` throws on a non-ok response, so the 401 refresh runs
      // and the outer catch reports a real failure — where `if (res.ok)`
      // turned an expired session into a silent no-op button.
      await apiFetch(`/host/${hostId}/${action}`, { method: "POST" });
      await fetchAllData();
    } catch (err) {
      console.error(err);
    } finally {
      setActionPending(null);
    }
  };

  const handleReconcileHost = async (hostId: string) => {
    setActionPending(`reconcile-${hostId}`);
    try {
      // `apiFetch` throws on a non-ok response, so the 401 refresh runs
      // and the outer catch reports a real failure — where `if (res.ok)`
      // turned an expired session into a silent no-op button.
      await apiFetch(`/api/admin/reconciler/reconcile-host/${hostId}`, { method: "POST" });
      await fetchAllData();
    } catch (err) {
      console.error(err);
    } finally {
      setActionPending(null);
    }
  };

  const handleEnforceFinding = async (findingId: string) => {
    setActionPending(`enforce-${findingId}`);
    try {
      // `apiFetch` throws on a non-ok response, so the 401 refresh runs
      // and the outer catch reports a real failure — where `if (res.ok)`
      // turned an expired session into a silent no-op button.
      await apiFetch(`/api/admin/reconciler/findings/${findingId}/enforce`, { method: "POST" });
      await fetchAllData();
    } catch (err) {
      console.error(err);
    } finally {
      setActionPending(null);
    }
  };

  const handleDismissFinding = async (findingId: string) => {
    setActionPending(`dismiss-${findingId}`);
    try {
      // `apiFetch` throws on a non-ok response, so the 401 refresh runs
      // and the outer catch reports a real failure — where `if (res.ok)`
      // turned an expired session into a silent no-op button.
      await apiFetch(`/api/admin/reconciler/findings/${findingId}/dismiss`, { method: "POST" });
      await fetchAllData();
    } catch (err) {
      console.error(err);
    } finally {
      setActionPending(null);
    }
  };

  const handleTriageAlert = async (alertId: string, state: string) => {
    const note = (triageNotes[alertId] || "").trim();
    if (state !== "untriaged" && !note) {
      setTriageError("Say what it was first: the note is what the next person reads.");
      return;
    }
    setTriageError(null);
    setActionPending(`triage-${alertId}`);
    try {
      await apiFetch(`/api/admin/ops/alerts/${alertId}/triage`, {
        method: "POST",
        body: JSON.stringify({ state, note }),
      });
      setTriageNotes((notes) => ({ ...notes, [alertId]: "" }));
      await fetchAllData();
    } catch (err) {
      console.error(err);
      setTriageError(err instanceof Error ? err.message : "Triage was not recorded");
    } finally {
      setActionPending(null);
    }
  };

  const untriagedAlerts = opsAlerts.filter((a) => a.triage_state === "untriaged");
  const visibleAlerts = opsAlerts.filter((a) => {
    if (alertView === "untriaged" && a.triage_state !== "untriaged") return false;
    if (alertView === "open" && a.ended_at) return false;
    if (!searchQuery) return true;
    const q = searchQuery.toLowerCase();
    return [a.alertname, a.summary, a.triage_note, JSON.stringify(a.labels || {})]
      .some((v) => String(v || "").toLowerCase().includes(q));
  });

  // A missing meter cannot be dismissed (the meter sweep reopens it): it is
  // written off with the reason, or left for the reconciler to meter.
  const handleWriteOffFinding = async (findingId: string) => {
    const note = (window.prompt("Why is this run never to be billed? (kept with the finding)") || "").trim();
    if (!note) return;
    setActionPending(`writeoff-${findingId}`);
    try {
      await apiFetch(`/api/admin/reconciler/findings/${findingId}/write-off`, {
        method: "POST",
        body: JSON.stringify({ note }),
      });
      await fetchAllData();
    } catch (err) {
      console.error(err);
    } finally {
      setActionPending(null);
    }
  };

  const [jobStatusFilter, setJobStatusFilter] = useState<string>("all");

  // Live Scheduler Queue Metrics
  const queuedJobs = jobs.filter(j => j.status === "queued");
  const runningJobs = jobs.filter(j => j.status === "running");
  const failedJobs = jobs.filter(j => j.status === "failed");
  const completedJobs = jobs.filter(j => j.status === "completed");

  const oldestQueuedAgeSec = queuedJobs.reduce((oldest, j) => {
    const age = j.submitted_at ? (Date.now() / 1000) - j.submitted_at : 0;
    return Math.max(oldest, age);
  }, 0);

  const formatWaitTime = (sec: number) => {
    if (sec <= 0) return "0s";
    const m = Math.floor(sec / 60);
    const s = Math.floor(sec % 60);
    if (m === 0) return `${s}s`;
    const h = Math.floor(m / 60);
    const remM = m % 60;
    if (h === 0) return `${m}m ${s}s`;
    return `${h}h ${remM}m`;
  };

  const queueReasonsCount = queuedJobs.reduce<Record<string, number>>((acc, j) => {
    const r = j.queue_reason || "RESOURCES_UNAVAILABLE";
    acc[r] = (acc[r] || 0) + 1;
    return acc;
  }, {});

  const demandedGpus = queuedJobs.reduce<Record<string, number>>((acc, j) => {
    const model = j.gpu_model || j.payload?.gpu_model || "Unspecified";
    acc[model] = (acc[model] || 0) + 1;
    return acc;
  }, {});

  // Live Cluster GPU Capacity Metrics
  const activeHosts = hosts.filter(h => h.status === "active");
  const drainingHosts = hosts.filter(h => h.status === "draining");
  const deadHosts = hosts.filter(h => h.status === "dead");

  const totalFleetVram = sumKnownVram(hosts);
  const totalAllocatedVram = hosts.reduce((sum, h) => sum + (h.allocated_vram_gb || 0), 0);
  const fleetVramPercent = totalFleetVram > 0 ? Math.min(100, Math.round((totalAllocatedVram / totalFleetVram) * 100)) : 0;

  const activeFleetVram = sumKnownVram(activeHosts);
  const activeAllocatedVram = activeHosts.reduce((sum, h) => sum + (h.allocated_vram_gb || 0), 0);
  const schedulableVram = Math.max(0, activeFleetVram - activeAllocatedVram);

  const gpuModelsDistribution = hosts.reduce<Record<string, { count: number; totalVram: number; allocatedVram: number }>>((acc, h) => {
    const model = h.gpu_model || "Unknown";
    const vram = knownVramGb(h.vram_gb) ?? 0;
    const alloc = h.allocated_vram_gb || 0;
    if (!acc[model]) {
      acc[model] = { count: 0, totalVram: 0, allocatedVram: 0 };
    }
    acc[model].count += 1;
    acc[model].totalVram += vram;
    acc[model].allocatedVram += alloc;
    return acc;
  }, {});

  const filteredJobs = jobs.filter(j => {
    const matchesSearch = j.job_id.toLowerCase().includes(searchQuery.toLowerCase()) ||
      (j.status || "").toLowerCase().includes(searchQuery.toLowerCase()) ||
      (j.queue_reason || "").toLowerCase().includes(searchQuery.toLowerCase());
    const matchesStatus = jobStatusFilter === "all" || j.status === jobStatusFilter;
    return matchesSearch && matchesStatus;
  });

  const filteredHosts = hosts.filter(h =>
    h.host_id.toLowerCase().includes(searchQuery.toLowerCase()) ||
    (h.status || "").toLowerCase().includes(searchQuery.toLowerCase()) ||
    (h.gpu_model || "").toLowerCase().includes(searchQuery.toLowerCase())
  );

  let filteredFindings = findings.filter(f => {
    const matchSearch = f.summary?.toLowerCase().includes(searchQuery.toLowerCase()) || f.resource_id?.toLowerCase().includes(searchQuery.toLowerCase());
    const matchRes = findingResourceFilter === "all" || f.resource_type === findingResourceFilter;
    const matchType = findingTypeFilter === "all" || f.finding_type === findingTypeFilter;
    const matchSev = findingSeverityFilter === "all" || f.severity === findingSeverityFilter;
    return matchSearch && matchRes && matchType && matchSev;
  });

  if (findingGroupBy === "resource_type") {
    filteredFindings = [...filteredFindings].sort((a, b) => (a.resource_type || "").localeCompare(b.resource_type || ""));
  } else if (findingGroupBy === "finding_type") {
    filteredFindings = [...filteredFindings].sort((a, b) => (a.finding_type || "").localeCompare(b.finding_type || ""));
  }

  return (
    <div className="space-y-6 text-text-primary">
      {/* Premium Header */}
      <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <h1 className="text-2xl font-bold tracking-tight bg-gradient-to-r from-text-primary via-ice-blue to-accent-cyan bg-clip-text text-transparent">
            Control Plane Control Center
          </h1>
          <p className="text-sm text-text-muted mt-1">
            Real-time control-plane scheduler timelines, transactional reconciler actions, and host drains.
          </p>
        </div>
        <div className="flex items-center gap-3">
          <Button onClick={fetchAllData} variant="secondary" size="sm" disabled={refreshing}>
            <RefreshCw className={cn("h-4.5 w-4.5", refreshing && "animate-spin text-accent-cyan")} />
            {refreshing ? "Refreshing..." : "Refresh Data"}
          </Button>
        </div>
      </div>

      {/* Dynamic Status Cards */}
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        {/* Scheduler status card */}
        <Card className="relative overflow-hidden bg-gradient-to-br from-surface to-background border-accent-cyan/10">
          <div className="absolute right-0 top-0 h-24 w-24 bg-accent-cyan/5 rounded-bl-full blur-xl" />
          <div className="flex items-center gap-3">
            <div className="rounded-lg bg-accent-cyan/15 p-2 text-accent-cyan shadow-[0_0_10px_rgba(0,212,255,0.15)]">
              <Sliders className="h-5 w-5" />
            </div>
            <div>
              <p className="text-xs font-semibold uppercase tracking-wider text-text-muted">Scheduler Core</p>
              <div className="flex items-center gap-1.5 mt-1">
                <span className="h-2 w-2 rounded-full bg-emerald animate-pulse" />
                <h3 className="font-bold text-lg text-emerald">Active</h3>
              </div>
            </div>
          </div>
          <div className="mt-4 border-t border-border/40 pt-3 flex justify-between text-xs text-text-muted">
            <span>Active Leases: <strong className="text-text-primary">{schedulerStatus.activeLeases}</strong></span>
            <span>Policy: <strong className="text-accent-cyan">v2-durable</strong></span>
          </div>
        </Card>

        {/* Reconciler status card */}
        <Card className="relative overflow-hidden bg-gradient-to-br from-surface to-background border-ice-blue/10">
          <div className="absolute right-0 top-0 h-24 w-24 bg-ice-blue/5 rounded-bl-full blur-xl" />
          <div className="flex items-center gap-3">
            <div className="rounded-lg bg-ice-blue/15 p-2 text-ice-blue shadow-[0_0_10px_rgba(0,212,255,0.15)]">
              <Layers className="h-5 w-5" />
            </div>
            <div>
              <p className="text-xs font-semibold uppercase tracking-wider text-text-muted">Reconciler Daemon</p>
              <div className="flex items-center gap-1.5 mt-1">
                <span className="h-2 w-2 rounded-full bg-emerald animate-pulse" />
                <h3 className="font-bold text-lg text-emerald">Operational</h3>
              </div>
            </div>
          </div>
          <div className="mt-4 border-t border-border/40 pt-3 flex justify-between text-xs text-text-muted">
            <span>Last Tick: <strong className="text-text-primary">{reconcilerStatus.lastRun}</strong></span>
            <span>Freq: <strong className="text-ice-blue">30s</strong></span>
          </div>
        </Card>

        {/* Active findings card */}
        <Card className="relative overflow-hidden bg-gradient-to-br from-surface to-background border-accent-gold/10">
          <div className="absolute right-0 top-0 h-24 w-24 bg-accent-gold/5 rounded-bl-full blur-xl" />
          <div className="flex items-center gap-3">
            <div className="rounded-lg bg-accent-gold/15 p-2 text-accent-gold shadow-[0_0_10px_rgba(255,191,0,0.15)]">
              <BadgeAlert className="h-5 w-5" />
            </div>
            <div>
              <p className="text-xs font-semibold uppercase tracking-wider text-text-muted">Active Findings</p>
              <h3 className={cn("font-bold text-lg mt-1", reconcilerStatus.findingsCount > 0 ? "text-accent-gold" : "text-emerald")}>
                {reconcilerStatus.findingsCount} Open
              </h3>
            </div>
          </div>
          <div className="mt-4 border-t border-border/40 pt-3 flex justify-between text-xs text-text-muted">
            <span>Remediation: <strong className="text-text-primary">Policy-backed</strong></span>
            <span>Alert Level: <strong className="text-accent-gold">Warn</strong></span>
          </div>
        </Card>

        {/* Tasks card */}
        <Card className="relative overflow-hidden bg-gradient-to-br from-surface to-background border-accent-gold/10">
          <div className="absolute right-0 top-0 h-24 w-24 bg-emerald/5 rounded-bl-full blur-xl" />
          <div className="flex items-center gap-3">
            <div className="rounded-lg bg-emerald/15 p-2 text-emerald shadow-[0_0_10px_rgba(16,185,129,0.15)]">
              <CheckCircle className="h-5 w-5" />
            </div>
            <div>
              <p className="text-xs font-semibold uppercase tracking-wider text-text-muted">Durable Tasks</p>
              <h3 className="font-bold text-lg text-text-primary mt-1">{tasks.filter(t => t.enabled).length} Scheduled</h3>
            </div>
          </div>
          <div className="mt-4 border-t border-border/40 pt-3 flex justify-between text-xs text-text-muted">
            <span>Healthy: <strong className="text-emerald">{tasks.filter(t => t.last_status === "succeeded").length}</strong></span>
            <span>Failed: <strong className="text-accent-red">{tasks.filter(t => t.last_status === "failed").length}</strong></span>
          </div>
        </Card>
      </div>

      {/* Tabs and Search Bar */}
      <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between border-b border-border/60 pb-3">
        {/* Tab triggers */}
        <div className="flex gap-2 p-1 rounded-lg bg-surface border border-border/50 max-w-max overflow-x-auto">
          <button
            onClick={() => setActiveTab("scheduler")}
            className={cn(
              "px-4 py-2 rounded-md text-sm font-semibold transition-all whitespace-nowrap",
              activeTab === "scheduler"
                ? "bg-card text-text-primary shadow-sm border border-border"
                : "text-text-muted hover:text-text-primary"
            )}
          >
            <div className="flex items-center gap-2">
              <Sliders className={cn("h-4 w-4", activeTab === "scheduler" && "text-accent-cyan")} />
              Scheduler Timelines
            </div>
          </button>
          <button
            onClick={() => setActiveTab("hosts")}
            className={cn(
              "px-4 py-2 rounded-md text-sm font-semibold transition-all whitespace-nowrap",
              activeTab === "hosts"
                ? "bg-card text-text-primary shadow-sm border border-border"
                : "text-text-muted hover:text-text-primary"
            )}
          >
            <div className="flex items-center gap-2">
              <Server className={cn("h-4 w-4", activeTab === "hosts" && "text-accent-cyan")} />
              Host Drains & Capacity
            </div>
          </button>
          <button
            onClick={() => setActiveTab("findings")}
            className={cn(
              "px-4 py-2 rounded-md text-sm font-semibold transition-all whitespace-nowrap",
              activeTab === "findings"
                ? "bg-card text-text-primary shadow-sm border border-border"
                : "text-text-muted hover:text-text-primary"
            )}
          >
            <div className="flex items-center gap-2">
              <BadgeAlert className={cn("h-4 w-4", activeTab === "findings" && "text-accent-gold")} />
              Reconciler Findings
              {findings.length > 0 && (
                <span className="bg-accent-gold/20 border border-accent-gold/30 text-accent-gold text-[10px] px-1.5 py-0.5 rounded-full">
                  {findings.length}
                </span>
              )}
            </div>
          </button>
          <button
            onClick={() => setActiveTab("alerts")}
            className={cn(
              "px-4 py-2 rounded-md text-sm font-semibold transition-all whitespace-nowrap",
              activeTab === "alerts"
                ? "bg-card text-text-primary shadow-sm border border-border"
                : "text-text-muted hover:text-text-primary"
            )}
          >
            <div className="flex items-center gap-2">
              <AlertTriangle className={cn("h-4 w-4", activeTab === "alerts" && "text-accent-gold")} />
              Alert Ledger
              {untriagedAlerts.length > 0 && (
                <span className="bg-accent-gold/20 border border-accent-gold/30 text-accent-gold text-[10px] px-1.5 py-0.5 rounded-full">
                  {untriagedAlerts.length}
                </span>
              )}
            </div>
          </button>
          <button
            onClick={() => setActiveTab("tasks")}
            className={cn(
              "px-4 py-2 rounded-md text-sm font-semibold transition-all whitespace-nowrap",
              activeTab === "tasks"
                ? "bg-card text-text-primary shadow-sm border border-border"
                : "text-text-muted hover:text-text-primary"
            )}
          >
            <div className="flex items-center gap-2">
              <Database className={cn("h-4 w-4", activeTab === "tasks" && "text-accent-cyan")} />
              Durable Scheduled Tasks
            </div>
          </button>
          <button
            onClick={() => setActiveTab("mcp")}
            className={cn(
              "px-4 py-2 rounded-md text-sm font-semibold transition-all whitespace-nowrap",
              activeTab === "mcp"
                ? "bg-card text-text-primary shadow-sm border border-border"
                : "text-text-muted hover:text-text-primary"
            )}
          >
            <div className="flex items-center gap-2">
              <Terminal className={cn("h-4 w-4", activeTab === "mcp" && "text-accent-cyan")} />
              MCP Activity
            </div>
          </button>
        </div>

        {/* Filter input */}
        <div className="relative max-w-xs w-full">
          <Search className="absolute left-3 top-1/2 -translate-y-1/2 h-4 w-4 text-text-muted" />
          <input autoComplete="off"
            type="text"
            placeholder={`Search ${activeTab}...`}
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
            className="w-full pl-9 pr-4 py-2 rounded-lg bg-surface border border-border text-sm text-text-primary placeholder:text-text-muted focus:outline-none focus:border-accent-cyan transition-all"
          />
        </div>
      </div>

      {/* Main Tab Content */}
      <div className="min-h-[400px]">
        {loading ? (
          <div className="flex flex-col items-center justify-center py-20 gap-3 text-text-muted">
            <Loader2 className="h-8 w-8 animate-spin text-accent-cyan" />
            <p className="text-sm">Fetching real-time control plane telemetry...</p>
          </div>
        ) : (
          <>
            {/* 1. Scheduler Timelines and Jobs Tab */}
            {activeTab === "scheduler" && (
              <div className="space-y-6 animate-fadeIn">
                {/* Live Queue Metrics Panel */}
                <Card className="border-accent-cyan/20 bg-gradient-to-br from-surface to-background/90 p-5">
                  <div className="flex flex-col gap-4 lg:flex-row lg:items-center lg:justify-between border-b border-border/40 pb-4">
                    <div>
                      <h3 className="text-base font-bold flex items-center gap-2 text-text-primary">
                        <Gauge className="h-5 w-5 text-accent-cyan" />
                        Live Scheduler Queue Telemetry & Demand
                      </h3>
                      <p className="text-xs text-text-muted mt-0.5">
                        Real-time visibility into queue depth, placement constraints, and pending hardware demand.
                      </p>
                    </div>
                    {/* Quick filter pills */}
                    <div className="flex items-center gap-1.5 flex-wrap">
                      {["all", "queued", "running", "completed", "failed"].map((st) => (
                        <button
                          key={st}
                          onClick={() => setJobStatusFilter(st)}
                          className={cn(
                            "px-2.5 py-1 text-xs font-semibold rounded-md transition-all capitalize border",
                            jobStatusFilter === st
                              ? "bg-accent-cyan/20 border-accent-cyan text-accent-cyan shadow-[0_0_8px_rgba(0,212,255,0.2)]"
                              : "bg-surface-hover border-border text-text-muted hover:text-text-primary"
                          )}
                        >
                          {st} ({st === "all" ? jobs.length : jobs.filter(j => j.status === st).length})
                        </button>
                      ))}
                    </div>
                  </div>

                  <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 mt-4">
                    <div className="p-3 rounded-lg bg-surface border border-border/60">
                      <p className="text-[11px] font-semibold text-text-muted uppercase">Queue Depth</p>
                      <div className="flex items-baseline gap-2 mt-1">
                        <span className={cn("text-2xl font-bold font-mono", queuedJobs.length > 0 ? "text-accent-gold" : "text-emerald")}>
                          {queuedJobs.length}
                        </span>
                        <span className="text-xs text-text-muted">pending jobs</span>
                      </div>
                    </div>

                    <div className="p-3 rounded-lg bg-surface border border-border/60">
                      <p className="text-[11px] font-semibold text-text-muted uppercase">Active Leases</p>
                      <div className="flex items-baseline gap-2 mt-1">
                        <span className="text-2xl font-bold font-mono text-emerald">
                          {runningJobs.length}
                        </span>
                        <span className="text-xs text-text-muted">running instances</span>
                      </div>
                    </div>

                    <div className="p-3 rounded-lg bg-surface border border-border/60">
                      <p className="text-[11px] font-semibold text-text-muted uppercase">Oldest In Queue</p>
                      <div className="flex items-baseline gap-2 mt-1">
                        <span className={cn("text-2xl font-bold font-mono", oldestQueuedAgeSec > 60 ? "text-accent-red" : "text-text-primary")}>
                          {formatWaitTime(oldestQueuedAgeSec)}
                        </span>
                        <span className="text-xs text-text-muted">wait time</span>
                      </div>
                    </div>

                    <div className="p-3 rounded-lg bg-surface border border-border/60">
                      <p className="text-[11px] font-semibold text-text-muted uppercase">Throughput Settled</p>
                      <div className="flex items-baseline gap-2 mt-1">
                        <span className="text-2xl font-bold font-mono text-text-primary">
                          {completedJobs.length}
                        </span>
                        <span className="text-xs text-emerald font-semibold">/{failedJobs.length} fail</span>
                      </div>
                    </div>
                  </div>

                  {/* Queued Demand & Bottlenecks breakdown */}
                  {queuedJobs.length > 0 && (
                    <div className="grid sm:grid-cols-2 gap-3 mt-4 pt-3 border-t border-border/40 text-xs">
                      <div>
                        <p className="text-[11px] font-bold uppercase tracking-wider text-text-muted mb-1.5 flex items-center gap-1.5">
                          <Cpu className="h-3.5 w-3.5 text-accent-cyan" />
                          Hardware Demand in Queue
                        </p>
                        <div className="flex flex-wrap gap-1.5">
                          {Object.entries(demandedGpus).map(([model, count]) => (
                            <span key={model} className="inline-flex items-center gap-1 px-2 py-0.5 rounded bg-surface-hover border border-border text-[11px] font-mono">
                              <span className="text-text-primary font-semibold">{model}:</span>
                              <strong className="text-accent-cyan">{count}</strong>
                            </span>
                          ))}
                        </div>
                      </div>

                      <div>
                        <p className="text-[11px] font-bold uppercase tracking-wider text-text-muted mb-1.5 flex items-center gap-1.5">
                          <Clock className="h-3.5 w-3.5 text-accent-gold" />
                          Placement Bottlenecks
                        </p>
                        <div className="flex flex-wrap gap-1.5">
                          {Object.entries(queueReasonsCount).map(([reason, count]) => (
                            <span key={reason} className="inline-flex items-center gap-1 px-2 py-0.5 rounded bg-accent-gold/10 border border-accent-gold/20 text-[11px] text-accent-gold font-mono">
                              <span>{reason}:</span>
                              <strong>{count}</strong>
                            </span>
                          ))}
                        </div>
                      </div>
                    </div>
                  )}
                </Card>

                <div className="flex items-center justify-between">
                  <h2 className="text-lg font-bold">Active Instance Scheduling & Attempts</h2>
                  <span className="text-xs text-text-muted">Showing {filteredJobs.length} of {jobs.length} jobs</span>
                </div>

                {filteredJobs.length === 0 ? (
                  <Card className="flex flex-col items-center justify-center py-12 text-center text-text-muted">
                    <Activity className="h-10 w-10 text-border mb-3" />
                    <p className="font-semibold">No active jobs found</p>
                    <p className="text-xs mt-1">Submit an instance request to see scheduler execution in real-time.</p>
                  </Card>
                ) : (
                  <div className="grid gap-4">
                    {filteredJobs.map((job) => (
                      <Card key={job.job_id} className="border-border/60 hover:border-accent-cyan/20">
                        <div className="flex flex-col gap-4 md:flex-row md:items-start md:justify-between">
                          {/* Left Column: Job Info */}
                          <div className="space-y-2">
                            <div className="flex items-center gap-2">
                              <span className="font-mono text-sm text-accent-cyan font-bold select-all">
                                {job.job_id}
                              </span>
                              <Badge variant={
                                job.status === "running" ? "success" :
                                job.status === "queued" ? "warning" :
                                job.status === "failed" ? "danger" : "info"
                              }>
                                {job.status}
                              </Badge>
                            </div>

                            <div className="text-xs text-text-muted space-y-1">
                              <p>Submitted: {new Date(job.submitted_at * 1000).toLocaleString()}</p>
                              {job.active_attempt_id && (
                                <p>Active Attempt ID: <code className="text-text-primary">{job.active_attempt_id}</code></p>
                              )}
                            </div>

                            {/* Queue Reason detail */}
                            {job.status === "queued" && (
                              <div className="rounded-lg bg-accent-gold/5 border border-accent-gold/20 p-3 mt-3">
                                <div className="flex items-start gap-2">
                                  <Clock className="h-4 w-4 text-accent-gold mt-0.5 shrink-0" />
                                  <div>
                                    <p className="text-xs font-bold text-accent-gold">
                                      Queue Reason: {job.queue_reason || "RESOURCES_UNAVAILABLE"}
                                    </p>
                                    <p className="text-[11px] text-text-muted mt-0.5">
                                      {job.queue_reason_detail || "Still looking for a matching host with sufficient GPU VRAM allocation capacity..."}
                                    </p>
                                  </div>
                                </div>
                              </div>
                            )}
                          </div>

                          {/* Right Column: Attempts Timeline */}
                          <div className="flex-1 md:max-w-xl">
                            <h4 className="text-xs font-bold uppercase tracking-wider text-text-muted mb-3 flex items-center gap-1.5">
                              <Terminal className="h-3.5 w-3.5" />
                              Job Placement & Attempt Timeline
                            </h4>

                            {job.attempts.length === 0 ? (
                              <p className="text-xs text-text-muted italic py-2">No scheduling attempts recorded yet.</p>
                            ) : (
                              <div className="space-y-4 relative pl-4 border-l border-border/80">
                                {job.attempts.map((att: any, idx: number) => {
                                  const isTerminal = ["failed", "completed", "terminated"].includes(att.status);
                                  return (
                                    <div key={att.attempt_id} className="relative">
                                      {/* Timeline dot */}
                                      <div className={cn(
                                        "absolute -left-[21px] top-1 h-2.5 w-2.5 rounded-full border border-surface",
                                        att.status === "running" ? "bg-emerald shadow-[0_0_8px_#10b981]" : "bg-text-muted"
                                      )} />

                                      <div className="space-y-1">
                                        <div className="flex items-center gap-2 justify-between flex-wrap">
                                          <span className="text-xs font-semibold text-text-primary flex items-center gap-1">
                                            Attempt <code className="text-[10px] text-accent-cyan">{att.attempt_id.substring(0, 8)}</code>
                                          </span>
                                          <span className={cn(
                                            "text-[10px] px-1.5 py-0.2 rounded font-bold uppercase",
                                            att.status === "running" ? "bg-emerald/10 text-emerald border border-emerald/20" : "bg-surface text-text-muted border border-border"
                                          )}>
                                            {att.status}
                                          </span>
                                        </div>

                                        <div className="grid grid-cols-2 gap-x-4 gap-y-1 text-[10px] text-text-muted">
                                          <span>Host ID: <code className="text-text-secondary select-all">{att.host_id}</code></span>
                                          <span>Fence: <code className="text-text-secondary">{att.fencing_token ?? "N/A"}</code></span>

                                          {att.lease_claimed_at && (
                                            <span className="col-span-2">
                                              Lease: {new Date(att.lease_claimed_at).toLocaleTimeString()} → {att.lease_expires_at ? new Date(att.lease_expires_at).toLocaleTimeString() : "Ongoing"}
                                            </span>
                                          )}
                                        </div>
                                      </div>
                                    </div>
                                  );
                                })}
                              </div>
                            )}
                          </div>
                        </div>
                      </Card>
                    ))}
                  </div>
                )}
              </div>
            )}

            {/* 2. Host Drains & Capacity Tab */}
            {activeTab === "hosts" && (
              <div className="space-y-6 animate-fadeIn">
                {/* Cluster GPU Capacity & Fleet Allocation Matrix */}
                <Card className="border-ice-blue/20 bg-gradient-to-br from-surface to-background/90 p-5">
                  <div className="flex flex-col gap-4 lg:flex-row lg:items-center lg:justify-between border-b border-border/40 pb-4">
                    <div>
                      <h3 className="text-base font-bold flex items-center gap-2 text-text-primary">
                        <HardDrive className="h-5 w-5 text-ice-blue" />
                        Cluster GPU Capacity & Fleet Allocation Matrix
                      </h3>
                      <p className="text-xs text-text-muted mt-0.5">
                        Aggregate fleet memory utilization, node availability postures, and schedulable headroom.
                      </p>
                    </div>
                    <div className="flex items-center gap-3 text-xs">
                      <span className="flex items-center gap-1.5">
                        <span className="h-2 w-2 rounded-full bg-emerald" />
                        <span>Active: <strong className="text-text-primary">{activeHosts.length}</strong></span>
                      </span>
                      <span className="flex items-center gap-1.5">
                        <span className="h-2 w-2 rounded-full bg-accent-gold" />
                        <span>Draining: <strong className="text-text-primary">{drainingHosts.length}</strong></span>
                      </span>
                      <span className="flex items-center gap-1.5">
                        <span className="h-2 w-2 rounded-full bg-accent-red" />
                        <span>Offline: <strong className="text-text-primary">{deadHosts.length}</strong></span>
                      </span>
                    </div>
                  </div>

                  <div className="grid grid-cols-1 md:grid-cols-3 gap-4 mt-4">
                    {/* Aggregate Fleet VRAM Meter */}
                    <div className="md:col-span-2 p-4 rounded-lg bg-surface border border-border/60 space-y-3">
                      <div className="flex items-center justify-between text-xs">
                        <span className="font-semibold text-text-muted flex items-center gap-1.5">
                          <BarChart3 className="h-4 w-4 text-accent-cyan" />
                          Fleet GPU Memory Utilization
                        </span>
                        <span className="font-mono text-xs font-bold text-text-primary">
                          {totalAllocatedVram} GB allocated / {totalFleetVram} GB total ({fleetVramPercent}%)
                        </span>
                      </div>
                      <div className="h-3 rounded-full bg-background overflow-hidden border border-border/50 relative">
                        <div
                          className={cn(
                            "h-full rounded-full transition-all duration-500",
                            fleetVramPercent > 80 ? "bg-accent-red shadow-[0_0_12px_rgba(239,68,68,0.5)]" :
                            fleetVramPercent > 50 ? "bg-accent-gold shadow-[0_0_12px_rgba(255,191,0,0.5)]" :
                            "bg-accent-cyan shadow-[0_0_12px_rgba(0,212,255,0.5)]"
                          )}
                          style={{ width: `${fleetVramPercent}%` }}
                        />
                      </div>
                      <div className="flex justify-between text-[11px] text-text-muted">
                        <span>Schedulable Available: <strong className="text-emerald font-mono">{schedulableVram} GB</strong></span>
                        <span>Active Node Headroom: <strong className="text-ice-blue font-mono">{Math.max(0, activeFleetVram - activeAllocatedVram)} GB</strong></span>
                      </div>
                    </div>

                    {/* GPU Model Breakdown */}
                    <div className="p-4 rounded-lg bg-surface border border-border/60 space-y-2">
                      <p className="text-[11px] font-semibold text-text-muted uppercase">GPU Model Inventory</p>
                      <div className="space-y-1.5 max-h-24 overflow-y-auto pr-1">
                        {Object.entries(gpuModelsDistribution).map(([model, info]) => (
                          <div key={model} className="flex items-center justify-between text-xs py-0.5 border-b border-border/20 last:border-0">
                            <span className="font-medium text-text-primary truncate max-w-[120px]">{model}</span>
                            <span className="font-mono text-[11px] text-text-muted">
                              {info.count} node{info.count > 1 ? "s" : ""} ({info.totalVram} GB)
                            </span>
                          </div>
                        ))}
                      </div>
                    </div>
                  </div>
                </Card>

                <div className="flex items-center justify-between">
                  <h2 className="text-lg font-bold">Physical Host Status & Resource Capacity</h2>
                  <span className="text-xs text-text-muted">Total registered nodes: {hosts.length}</span>
                </div>

                {filteredHosts.length === 0 ? (
                  <Card className="flex flex-col items-center justify-center py-12 text-center text-text-muted">
                    <Server className="h-10 w-10 text-border mb-3" />
                    <p className="font-semibold">No hosts found</p>
                  </Card>
                ) : (
                  <div className="grid gap-4 md:grid-cols-2">
                    {filteredHosts.map((host) => {
                      const isDraining = host.status === "draining";
                      const isDead = host.status === "dead";

                      // Calculate mock vram utilization progress for rich UI
                      const vramAllocated = host.allocated_vram_gb || 0;
                      const vramTotal = knownVramGb(host.vram_gb);
                      const vramPercent = vramTotal ? Math.min(100, Math.round((vramAllocated / vramTotal) * 100)) : 0;

                      return (
                        <Card key={host.host_id} className={cn(
                          "flex flex-col justify-between border-border/60 hover:border-accent-cyan/20",
                          isDraining && "border-accent-gold/40 bg-accent-gold/2",
                          isDead && "border-accent-red/20 bg-accent-red/2 opacity-70"
                        )}>
                          <div>
                            <div className="flex items-start justify-between mb-3">
                              <div className="space-y-1">
                                <div className="flex items-center gap-2">
                                  <h3 className="font-bold text-sm font-mono text-text-primary select-all">
                                    {host.host_id}
                                  </h3>
                                  <Badge variant={
                                    host.status === "active" ? "success" :
                                    host.status === "draining" ? "warning" :
                                    host.status === "dead" ? "danger" : "info"
                                  }>
                                    {host.status}
                                  </Badge>
                                </div>
                                <p className="text-xs text-text-muted">
                                  Agent Version: <code className="text-text-secondary">{host.agent_version || "2.1.4"}</code>
                                </p>
                              </div>
                              <div className="flex items-center gap-1.5 text-xs font-semibold text-text-muted">
                                <Cpu className="h-3.5 w-3.5" />
                                {host.gpu_model || "Unknown"}
                              </div>
                            </div>

                            {/* GPU Utilization Telemetry */}
                            <div className="space-y-2 rounded-lg bg-surface-hover p-3 border border-border/40 my-3">
                              <div className="flex justify-between text-xs">
                                <span className="text-text-muted font-medium">GPU VRAM Allocated</span>
                                <span className="font-bold text-text-primary">{vramTotal == null ? "VRAM not reported" : `${vramAllocated} / ${vramTotal} GB (${vramPercent}%)`}</span>
                              </div>
                              <div className="h-2 rounded-full bg-background overflow-hidden border border-border/40">
                                <div
                                  className={cn(
                                    "h-full rounded-full transition-all duration-500",
                                    vramPercent > 80 ? "bg-accent-red" :
                                    vramPercent > 50 ? "bg-accent-gold" : "bg-accent-cyan"
                                  )}
                                  style={{ width: `${vramPercent}%` }}
                                />
                              </div>
                              <div className="flex justify-between text-[10px] text-text-muted">
                                <span>Free VRAM: {vramTotal == null ? "—" : `${Math.max(0, vramTotal - vramAllocated)} GB`}</span>
                                <span>Shared Instances: {host.instance_count ?? 0}</span>
                              </div>
                            </div>
                          </div>

                          {/* Host actions */}
                          <div className="mt-4 pt-3 border-t border-border/40 flex items-center justify-between gap-2 flex-wrap">
                            <Button
                              onClick={() => handleReconcileHost(host.host_id)}
                              variant="secondary"
                              size="sm"
                              disabled={actionPending !== null || isDead}
                            >
                              <RefreshCw className={cn("h-3.5 w-3.5", actionPending === `reconcile-${host.host_id}` && "animate-spin")} />
                              Reconcile Now
                            </Button>

                            {!isDead && (
                              <Button
                                onClick={() => handleDrain(host.host_id, host.status)}
                                variant={isDraining ? "success" : "danger"}
                                size="sm"
                                disabled={actionPending !== null}
                              >
                                <Zap className="h-3.5 w-3.5" />
                                {isDraining ? "Activate (Undrain)" : "Drain Host"}
                              </Button>
                            )}
                          </div>
                        </Card>
                      );
                    })}
                  </div>
                )}
              </div>
            )}

            {/* 3. Reconciler Findings Tab */}
            {activeTab === "findings" && (
              <div className="space-y-6 animate-fadeIn">
                <div className="flex items-center justify-between">
                  <h2 className="text-lg font-bold">Durable Reconciliation Findings</h2>
                  <span className="text-xs text-text-muted">Active anomalies: {filteredFindings.length}</span>
                </div>

                <div className="flex flex-col sm:flex-row gap-3">
                  <select
                    value={findingResourceFilter}
                    onChange={(e) => setFindingResourceFilter(e.target.value)}
                    className="p-2 rounded bg-surface border border-border text-sm"
                  >
                    <option value="all">All Resources</option>
                    {[...new Set(findings.map(f => f.resource_type).filter(Boolean))].map(type => (
                      <option key={type} value={type}>{type}</option>
                    ))}
                  </select>

                  <select
                    value={findingTypeFilter}
                    onChange={(e) => setFindingTypeFilter(e.target.value)}
                    className="p-2 rounded bg-surface border border-border text-sm"
                  >
                    <option value="all">All Finding Types</option>
                    {[...new Set(findings.map(f => f.finding_type).filter(Boolean))].map(type => (
                      <option key={type} value={type}>{type}</option>
                    ))}
                  </select>

                  <select
                    value={findingSeverityFilter}
                    onChange={(e) => setFindingSeverityFilter(e.target.value)}
                    className="p-2 rounded bg-surface border border-border text-sm"
                  >
                    <option value="all">All Severities</option>
                    <option value="info">Info</option>
                    <option value="warning">Warning</option>
                    <option value="error">Error</option>
                    <option value="critical">Critical</option>
                  </select>

                  <select
                    value={findingGroupBy}
                    onChange={(e: any) => setFindingGroupBy(e.target.value)}
                    className="p-2 rounded bg-surface border border-border text-sm"
                  >
                    <option value="none">No Grouping</option>
                    <option value="resource_type">Group by Resource</option>
                    <option value="finding_type">Group by Type</option>
                  </select>
                </div>

                {filteredFindings.length === 0 ? (
                  <Card className="flex flex-col items-center justify-center py-16 text-center text-text-muted">
                    <CheckCircle className="h-12 w-12 text-emerald mb-3 animate-bounce" />
                    <p className="font-bold text-text-primary text-base">Perfect Integrity</p>
                    <p className="text-xs mt-1 max-w-sm">
                      The transactional reconciler has matched all actual worker container states against database specifications. No discrepancies found.
                    </p>
                  </Card>
                ) : (
                  <div className="overflow-x-auto rounded-xl border border-border bg-surface">
                    <table className="w-full text-left border-collapse">
                      <thead>
                        <tr className="bg-surface-hover/80 border-b border-border text-xs font-semibold uppercase tracking-wider text-text-muted">
                          <th className="p-4">Finding Details</th>
                          <th className="p-4">Resource</th>
                          <th className="p-4">Anomaly Type</th>
                          <th className="p-4">Severity</th>
                          <th className="p-4 text-right">Actions</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-border/60 text-sm">
                        {filteredFindings.map((finding) => (
                          <React.Fragment key={finding.finding_id}>
                            <tr className="hover:bg-surface-hover/30 transition-colors">
                              <td className="p-4 max-w-md">
                                <p className="font-semibold text-text-primary">{finding.summary}</p>
                                <p className="text-[11px] text-text-muted font-mono mt-1">UUID: {finding.finding_id}</p>
                                {(finding.desired || finding.observed) && (
                                  <button
                                    className="text-[11px] text-accent-cyan hover:underline mt-1 block"
                                    onClick={() => setExpandedFindingId(expandedFindingId === finding.finding_id ? null : finding.finding_id)}
                                  >
                                    {expandedFindingId === finding.finding_id ? "Hide Details" : "View Desired/Observed Diff"}
                                  </button>
                                )}
                              </td>
                              <td className="p-4">
                                <span className="font-mono text-xs bg-surface-hover border border-border rounded px-1.5 py-0.5 select-all">
                                  {finding.resource_id}
                                </span>
                                <p className="text-[10px] text-text-muted capitalize mt-1">{finding.resource_type}</p>
                              </td>
                              <td className="p-4">
                                <code className="text-xs text-accent-cyan font-semibold">
                                  {finding.finding_type}
                                </code>
                              </td>
                              <td className="p-4">
                                <Badge variant={
                                  finding.severity === "critical" ? "critical" :
                                  finding.severity === "error" ? "danger" :
                                  finding.severity === "warning" ? "warning" : "info"
                                }>
                                  {finding.severity}
                                </Badge>
                              </td>
                              <td className="p-4 text-right">
                                <div className="flex items-center justify-end gap-2">
                                  {finding.finding_type === "billing_missing_meter" ? (
                                    <Button
                                      onClick={() => handleWriteOffFinding(finding.finding_id)}
                                      variant="secondary"
                                      size="sm"
                                      disabled={actionPending !== null}
                                    >
                                      Write off
                                    </Button>
                                  ) : (
                                    <Button
                                      onClick={() => handleDismissFinding(finding.finding_id)}
                                      variant="secondary"
                                      size="sm"
                                      disabled={actionPending !== null}
                                    >
                                      Dismiss
                                    </Button>
                                  )}
                                  <Button
                                    onClick={() => handleEnforceFinding(finding.finding_id)}
                                    variant="danger"
                                    size="sm"
                                    disabled={actionPending !== null}
                                  >
                                    Enforce Fix
                                  </Button>
                                </div>
                              </td>
                            </tr>
                            {expandedFindingId === finding.finding_id && (
                              <tr className="bg-surface-hover/50">
                                <td colSpan={5} className="p-4 border-b border-border/60">
                                  <div className="grid grid-cols-2 gap-4 text-xs font-mono">
                                    <div className="space-y-1">
                                      <p className="font-bold text-accent-cyan uppercase tracking-wider text-[10px]">Desired State</p>
                                      <pre className="bg-background p-3 rounded border border-border/40 overflow-x-auto text-[10px]">
                                        {finding.desired ? JSON.stringify(finding.desired, null, 2) : "null"}
                                      </pre>
                                    </div>
                                    <div className="space-y-1">
                                      <p className="font-bold text-accent-gold uppercase tracking-wider text-[10px]">Observed State</p>
                                      <pre className="bg-background p-3 rounded border border-border/40 overflow-x-auto text-[10px]">
                                        {finding.observed ? JSON.stringify(finding.observed, null, 2) : "null"}
                                      </pre>
                                    </div>
                                  </div>
                                  {(finding.action_taken || finding.action_result) && (
                                    <div className="mt-4 p-3 bg-background rounded border border-border/40">
                                      <p className="font-bold text-text-primary text-[11px] uppercase mb-2">Automated Actions</p>
                                      <p className="text-xs text-text-muted mb-2">Action taken: {finding.action_taken || "None"}</p>
                                      {finding.action_result && (
                                        <pre className="text-[10px] font-mono text-text-secondary overflow-x-auto">
                                          {JSON.stringify(finding.action_result, null, 2)}
                                        </pre>
                                      )}
                                    </div>
                                  )}
                                </td>
                              </tr>
                            )}
                          </React.Fragment>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>
            )}

            {/* Alert ledger: what fired, and what someone decided it was */}
            {activeTab === "alerts" && (
              <div className="space-y-4">
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <p className="text-xs text-text-muted max-w-2xl">
                    Every alert from Alertmanager and the scheduler, kept until someone records what it was.
                    Inhibited alerts are marked explained by the alert that caused them; silenced ones expected.
                    Agents read the same queue with <code className="text-accent-cyan">api/scripts/alert_queue.py</code>.
                  </p>
                  <div className="flex gap-1 rounded-lg border border-border bg-surface p-1">
                    {(["untriaged", "open", "all"] as const).map((view) => (
                      <button
                        key={view}
                        onClick={() => setAlertView(view)}
                        className={cn(
                          "px-3 py-1 rounded-md text-xs font-semibold capitalize",
                          alertView === view ? "bg-card text-text-primary border border-border" : "text-text-muted hover:text-text-primary"
                        )}
                      >
                        {view === "untriaged" ? `Queue (${untriagedAlerts.length})` : view}
                      </button>
                    ))}
                  </div>
                </div>
                {triageError && (
                  <p className="text-xs text-accent-red" role="alert">{triageError}</p>
                )}
                {visibleAlerts.length === 0 ? (
                  <Card className="flex flex-col items-center justify-center py-16 text-center text-text-muted">
                    <CheckCircle className="h-12 w-12 text-emerald mb-3" />
                    <p className="font-bold text-text-primary text-base">
                      {alertView === "untriaged" ? "Nothing waiting for triage" : "No alerts in this view"}
                    </p>
                  </Card>
                ) : (
                  <div className="overflow-x-auto rounded-xl border border-border bg-surface">
                    <table className="w-full text-left border-collapse">
                      <thead>
                        <tr className="bg-surface-hover/80 border-b border-border text-xs font-semibold uppercase tracking-wider text-text-muted">
                          <th className="p-4">Alert</th>
                          <th className="p-4">When</th>
                          <th className="p-4">Triage</th>
                          <th className="p-4 text-right">Record what it was</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-border/60 text-sm">
                        {visibleAlerts.map((a) => (
                          <tr key={a.alert_id} className="hover:bg-surface-hover/30 transition-colors align-top">
                            <td className="p-4 max-w-md">
                              <div className="flex items-center gap-2">
                                <Badge variant={a.severity === "critical" ? "danger" : "warning"}>{a.severity}</Badge>
                                <code className="text-xs text-accent-cyan font-semibold">{a.alertname}</code>
                              </div>
                              <p className="text-xs text-text-primary mt-1">{a.summary}</p>
                              <p className="text-[10px] text-text-muted font-mono mt-1">
                                {a.source} · {Object.entries(a.labels || {})
                                  .filter(([k]) => ["instance", "host", "mountpoint", "service", "subject"].includes(k))
                                  .map(([k, v]) => `${k}=${v}`)
                                  .join(" ")}
                              </p>
                            </td>
                            <td className="p-4 text-xs text-text-muted whitespace-nowrap">
                              <p>{new Date(a.started_at).toLocaleString()}</p>
                              <p>{a.ended_at ? `ended ${new Date(a.ended_at).toLocaleString()}` : <span className="text-accent-gold">firing</span>}</p>
                            </td>
                            <td className="p-4 text-xs">
                              <Badge variant={a.triage_state === "untriaged" ? "warning" : a.triage_state === "noise" ? "danger" : "success"}>
                                {a.triage_state}
                              </Badge>
                              {a.triage_note && <p className="text-text-secondary mt-1 max-w-xs">{a.triage_note}</p>}
                              {a.triaged_by && <p className="text-[10px] text-text-muted mt-1">by {a.triaged_by}</p>}
                            </td>
                            <td className="p-4">
                              <div className="flex flex-col items-end gap-2">
                                <input
                                  autoComplete="off"
                                  type="text"
                                  aria-label={`Note for ${a.alertname}`}
                                  placeholder="What it was, what was done"
                                  value={triageNotes[a.alert_id] || ""}
                                  onChange={(e) => setTriageNotes((notes) => ({ ...notes, [a.alert_id]: e.target.value }))}
                                  className="w-56 px-2 py-1 rounded-md bg-background border border-border text-xs text-text-primary placeholder:text-text-muted focus:outline-none focus:border-accent-cyan"
                                />
                                <div className="flex flex-wrap justify-end gap-1">
                                  {(["fixed", "expected", "noise", "explained"] as const).map((state) => (
                                    <Button
                                      key={state}
                                      onClick={() => handleTriageAlert(a.alert_id, state)}
                                      variant={state === "noise" ? "danger" : "secondary"}
                                      size="sm"
                                      disabled={actionPending !== null}
                                    >
                                      {state}
                                    </Button>
                                  ))}
                                  {a.triage_state !== "untriaged" && (
                                    <Button
                                      onClick={() => handleTriageAlert(a.alert_id, "untriaged")}
                                      variant="outline"
                                      size="sm"
                                      disabled={actionPending !== null}
                                    >
                                      reopen
                                    </Button>
                                  )}
                                </div>
                              </div>
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>
            )}

            {/* 4. Durable Scheduled Tasks Tab */}
            {activeTab === "tasks" && (
              <div className="space-y-6 animate-fadeIn">
                <div className="flex items-center justify-between">
                  <h2 className="text-lg font-bold">Durable Periodic Operations & Watchdogs</h2>
                  <span className="text-xs text-text-muted">Active routines: {tasks.length}</span>
                </div>

                {tasks.length === 0 ? (
                  <Card className="flex flex-col items-center justify-center py-12 text-center text-text-muted">
                    <Database className="h-10 w-10 text-border mb-3" />
                    <p className="font-semibold">No scheduled tasks found</p>
                  </Card>
                ) : (
                  <div className="grid gap-4 sm:grid-cols-2">
                    {tasks.map((task) => {
                      const isSucceeded = task.last_status === "succeeded";
                      return (
                        <Card key={task.task_name} className="border-border/60 flex flex-col justify-between">
                          <div>
                            <div className="flex items-start justify-between mb-3">
                              <div>
                                <h3 className="font-bold text-sm text-text-primary capitalize flex items-center gap-1.5">
                                  <Sliders className="h-4 w-4 text-accent-cyan" />
                                  {task.task_name.replace(/_/g, " ")}
                                </h3>
                                <p className="text-xs font-mono text-text-muted mt-0.5">
                                  {task.task_name}
                                </p>
                              </div>
                              <Badge variant={isSucceeded ? "success" : "danger"}>
                                {task.last_status || "Pending"}
                              </Badge>
                            </div>

                            <div className="grid grid-cols-2 gap-3 text-xs bg-surface-hover/80 p-3 rounded-lg border border-border/40 my-3">
                              <div>
                                <p className="text-[10px] text-text-muted">Interval</p>
                                <p className="font-semibold mt-0.5">{task.interval_seconds} seconds</p>
                              </div>
                              <div>
                                <p className="text-[10px] text-text-muted">Claim Owner</p>
                                <p className="font-mono font-semibold mt-0.5 truncate max-w-[120px]">
                                  {task.claim_owner || "None"}
                                </p>
                              </div>
                              <div className="col-span-2 pt-2 border-t border-border/40">
                                <p className="text-[10px] text-text-muted">Next Run Due</p>
                                <p className="font-semibold mt-0.5 flex items-center gap-1">
                                  <Clock className="h-3 w-3 text-accent-gold" />
                                  {task.next_run_at ? new Date(task.next_run_at).toLocaleString() : "Never"}
                                </p>
                              </div>
                            </div>
                          </div>

                          {task.last_error && (
                            <div className="rounded-lg bg-accent-red/5 border border-accent-red/20 p-2.5 mt-2 flex items-start gap-1.5 text-xs text-accent-red">
                              <AlertTriangle className="h-4 w-4 shrink-0 mt-0.5" />
                              <p className="font-mono truncate max-w-sm" title={task.last_error}>
                                Error: {task.last_error}
                              </p>
                            </div>
                          )}

                          <div className="mt-4 pt-3 border-t border-border/40 flex justify-between text-xs text-text-muted">
                            <span>Last Run: {task.last_run_at ? new Date(task.last_run_at).toLocaleTimeString() : "Never"}</span>
                            <span>Enabled: <strong className={task.enabled ? "text-emerald" : "text-text-muted"}>{task.enabled ? "Yes" : "No"}</strong></span>
                          </div>
                        </Card>
                      );
                    })}
                  </div>
                )}
              </div>
            )}

            {/* 5. MCP Activity Tab */}
            {activeTab === "mcp" && (
              <div className="space-y-6 animate-fadeIn">
                <div className="flex items-center justify-between">
                  <h2 className="text-lg font-bold">MCP Operations & Connected Clients</h2>
                  <span className="text-xs text-text-muted">Active Tools & OAuth Clients</span>
                </div>

                <div className="grid gap-6 lg:grid-cols-2">
                  {/* Section 2: Activation Funnel */}
                  <Card className="border-accent-cyan/20 bg-gradient-to-br from-surface to-background/90">
                    <h3 className="text-sm font-bold flex items-center gap-2 mb-4">
                      <Activity className="h-4 w-4 text-accent-cyan" />
                      Activation Funnel
                    </h3>
                    {!mcpFunnel?.stages ? (
                      <p className="text-xs text-text-muted">No funnel data available.</p>
                    ) : (
                      <div className="space-y-3">
                        {mcpFunnel.stages.map((stage: any, idx: number) => (
                          <div key={stage.name} className="flex items-center justify-between bg-surface-hover p-2 rounded border border-border/40">
                            <span className="text-xs font-semibold">{stage.name}</span>
                            <Badge variant={idx === 0 ? "info" : "success"}>{stage.count}</Badge>
                          </div>
                        ))}
                      </div>
                    )}
                  </Card>

                  {/* Section 3: Connected Clients */}
                  <Card className="border-border/60">
                    <h3 className="text-sm font-bold flex items-center gap-2 mb-4">
                      <User className="h-4 w-4 text-accent-cyan" />
                      Connected OAuth Clients
                    </h3>
                    {mcpClients.length === 0 ? (
                      <p className="text-xs text-text-muted">No connected clients.</p>
                    ) : (
                      <div className="space-y-3">
                        {mcpClients.map(client => (
                          <div key={client.client_id} className="bg-surface p-3 rounded border border-border/50 flex flex-col gap-2">
                            <div className="flex items-start justify-between">
                              <div>
                                <p className="text-sm font-bold text-text-primary">{client.display_name || "Unknown Client"}</p>
                                <p className="text-[10px] font-mono text-text-muted mt-1">ID: {client.client_id}</p>
                              </div>
                              <Button
                                variant="danger"
                                size="sm"
                                onClick={() => handleRevokeClient(client.client_id)}
                                disabled={actionPending !== null}
                              >
                                Revoke
                              </Button>
                            </div>
                            <div className="flex flex-wrap gap-1 mt-1">
                              {(client.scopes || []).map((scope: string) => (
                                <span key={scope} className="text-[9px] px-1.5 py-0.5 rounded bg-surface-hover border border-border text-text-secondary">
                                  {scope}
                                </span>
                              ))}
                            </div>
                            <div className="flex justify-between text-[10px] text-text-muted mt-2 pt-2 border-t border-border/40">
                              <span>Created: {client.created_at ? new Date(client.created_at).toLocaleDateString() : "N/A"}</span>
                              <span>Last Used: {client.last_used_at ? new Date(client.last_used_at).toLocaleDateString() : "Never"}</span>
                            </div>
                          </div>
                        ))}
                      </div>
                    )}
                  </Card>
                </div>

                {/* Section 1: MCP Tool Audit Table */}
                <Card className="border-border/60">
                  <h3 className="text-sm font-bold flex items-center gap-2 mb-4">
                    <Terminal className="h-4 w-4 text-accent-cyan" />
                    MCP Tool Audit Log
                  </h3>
                  {mcpAudits.length === 0 ? (
                    <p className="text-xs text-text-muted py-4 text-center">No tool executions recorded.</p>
                  ) : (
                    <div className="overflow-x-auto rounded border border-border/60">
                      <table className="w-full text-left border-collapse text-xs">
                        <thead>
                          <tr className="bg-surface-hover/80 border-b border-border/60 text-[10px] uppercase tracking-wider text-text-muted">
                            <th className="p-2.5">Time</th>
                            <th className="p-2.5">Tool Name</th>
                            <th className="p-2.5">Outcome</th>
                            <th className="p-2.5">Latency</th>
                            <th className="p-2.5">Transport</th>
                            <th className="p-2.5">API Route</th>
                            <th className="p-2.5">Status</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-border/40">
                          {mcpAudits.map(audit => (
                            <tr key={audit.audit_id || Math.random()} className="hover:bg-surface-hover/30">
                              <td className="p-2.5 text-text-muted whitespace-nowrap">
                                {audit.occurred_at ? new Date(audit.occurred_at).toLocaleString() : "-"}
                              </td>
                              <td className="p-2.5 font-mono text-text-primary font-semibold">
                                {audit.tool_name}
                              </td>
                              <td className="p-2.5">
                                <Badge variant={audit.outcome === "success" ? "success" : "danger"}>
                                  {audit.outcome}
                                </Badge>
                              </td>
                              <td className="p-2.5 font-mono">
                                {audit.latency_ms ? `${audit.latency_ms}ms` : "-"}
                              </td>
                              <td className="p-2.5 text-text-secondary">{audit.transport}</td>
                              <td className="p-2.5 text-text-secondary truncate max-w-[150px]" title={audit.api_route}>
                                {audit.api_route}
                              </td>
                              <td className="p-2.5 font-mono">
                                {audit.api_status}
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  )}
                </Card>
              </div>
            )}
          </>
        )}
      </div>
    </div>
  );
}
