/**
 * The host panel: one machine's health as its owner sees it, the account's
 * hosting figures, the machine's live log and the install sessions started
 * from the page. Shapes follow the backend's model (hosts/host_health.py,
 * hosts/host_issues.py, hosts/host_events.py); every problem arrives as an
 * Issue the server wrote the words for, so the page never invents a reason.
 *
 * The pure helpers below (classes, dots, the panel-or-steps decision, the
 * shield's layer states, the assistant bubble's dismissals) are what the
 * components and their tests share.
 */
import { apiFetch } from "@/lib/api";

// ── Shapes ───────────────────────────────────────────────────────────

export type IssueWho = "you" | "wait" | "renter" | "us";
export type IssueFixOn = "machine" | "site" | "nowhere";
export type IssueAction =
  | "check_again"
  | "confirm_fixed"
  | "update_agent"
  | "resume"
  | "restart_agent"
  | "rerun_install"
  | "contact_support"
  | "none";
export type IssueSeverity = "blocking" | "warning" | "info";
export type Dot = "green" | "amber" | "red";

/** One problem, in the words hosts/host_issues.describe wrote for it. */
export interface HostIssue {
  code: string;
  layer: string | null;
  who: IssueWho;
  who_label: string;
  fix_on: IssueFixOn;
  action: IssueAction;
  action_label: string;
  severity: IssueSeverity;
  title: string;
  /** One to three words: the assistant bubble, the sidebar tooltip. */
  short: string;
  plain: string;
  steps: string[];
  commands: string[];
  /** The machine's own figures (measured, required, versions); `plain` never carries them. */
  facts?: IssueFact[];
  docs_url: string;
  support_email: string;
}

export interface IssueFact {
  key: string;
  label: string;
  value: string;
}

/** The heading id an issue has on the panel and on the help page. */
export function issueAnchor(code: string): string {
  return `issue-${code.replace(/_/g, "-")}`;
}

export type EventSource = "agent" | "server" | "install" | "owner";
export type EventLevel = "info" | "warn" | "error";

/** One line of a machine's (or an install session's) log. */
export interface HostEvent {
  event_id: number;
  host_id: string | null;
  session_id: string | null;
  /** Unix seconds. */
  at: number;
  source: EventSource;
  kind: string;
  level: EventLevel;
  message: string;
  issue_code: string | null;
  data: Record<string, unknown>;
  issue: HostIssue | null;
}

export interface HostSummaryWorst {
  host_id: string;
  name: string;
  code: string;
  title: string;
  short: string;
  fix_on: IssueFixOn;
  who: IssueWho;
}

export interface HostSummaryAssistant {
  alert: boolean;
  /** The issue the bubble is about, on the machine it is about. */
  code: string;
  host_id: string;
  bubble: string;
  prompt: string;
  /** Whether Xcel AI can fix it from the site (a check, an update, a pause). */
  can_fix: boolean;
}

/** The sidebar's, the overview's and Xcel AI's numbers. */
export interface HostSummary {
  machines: number;
  machines_ready: number;
  machines_online: number;
  gpus: number;
  gpus_online: number;
  gpus_ready: number;
  gpus_renting: number;
  problems: number;
  dot: Dot;
  worst: HostSummaryWorst | null;
  assistant: HostSummaryAssistant | null;
}

export type ReadinessState = "ready" | "attention" | "offline" | "setting_up" | "paused";

export interface HostReadiness {
  state: ReadinessState;
  label: string;
  ready: boolean;
  dot: Dot;
}

export type GpuState = "renting" | "free" | "outside_use" | "paused" | "unhealthy" | "offline" | "not_ready";

export interface GpuTelemetry {
  utilization?: number | null;
  memory_util?: number | null;
  memory_used_gb?: number | null;
  memory_total_gb?: number | null;
  temp?: number | null;
  power_draw_w?: number | null;
  power_limit_w?: number | null;
}

export interface HostGpu {
  gpu_device_id: string;
  index: number | null;
  model: string;
  vram_gb: number;
  state: GpuState;
  state_label: string;
  dot: Dot;
  telemetry: GpuTelemetry | null;
}

export interface HostNetwork {
  throughput_mbps: number | null;
  packet_loss_pct: number | null;
  jitter_ms: number | null;
  latency_avg_ms: number | null;
  min_throughput_mbps: number | null;
  max_packet_loss_pct: number | null;
  max_jitter_ms: number | null;
  /** Which measurement of its check this was: a failed network test is measured again. */
  attempt: number;
  status: string;
  measured_at: number | null;
  live_rx_mbps: number | null;
  live_tx_mbps: number | null;
}

export interface HostAgent {
  version: string | null;
  latest: string | null;
  update_available: boolean;
  update_pending: boolean;
  last_update: { status: string; error: string | null; at: number | null } | null;
  update_command: string;
  install_command: string;
}

export type LayerStatus = "pass" | "fail" | "unknown" | "none";

export interface HostLayer {
  code: string;
  name: string;
  purpose: string;
  status: LayerStatus | string;
  measured: string;
  required: string;
  checked_at: number | null;
  issue: HostIssue | null;
}

export interface HostVerificationView {
  state: string;
  freshness: string;
  score: number | null;
  last_check_at: number | null;
  next_check_at: number | null;
  checking: boolean;
  hold: { reason: string; until: number | null } | null;
  layers: HostLayer[];
}

export type CheckBlockedReason = "" | "offline" | "checking" | "held" | "allowance" | "renting";
export type UpdateBlockedReason = "" | "offline" | "updating" | "current";

export interface HostActions {
  check_again: {
    allowed: boolean;
    reason: CheckBlockedReason;
    label: string;
    confirms_fix: boolean;
    left_this_hour: number;
  };
  update_agent: { allowed: boolean; reason: UpdateBlockedReason; label: string; command: string };
  pause: { allowed: boolean; paused: boolean; label: string };
}

/** One machine, as hosts/host_health.host_views builds it. */
export interface HostView {
  host_id: string;
  name: string;
  gpu_model: string;
  status: string;
  /** The hosts row version, for PATCH /api/hosts/{id}/availability. */
  version: number | null;
  online: boolean;
  last_seen_at: number | null;
  admitted: boolean;
  paused: boolean;
  readiness: HostReadiness;
  issues: HostIssue[];
  gpus: HostGpu[];
  gpus_online: number;
  gpus_renting: number;
  network: HostNetwork | null;
  agent: HostAgent;
  verification: HostVerificationView;
  failures: { job_id: string; at: number | null; reason: string }[];
  actions: HostActions;
}

export interface HostAccount {
  hours_served: number | null;
  hours_served_7d: number | null;
  earned_micros: number | null;
  earned_7d_micros: number | null;
  uptime_30d_pct: number | null;
  jobs_run: number | null;
  tier: { key: string; name: string; payout_weekdays: number[] } | null;
  balance_micros: number | null;
  currency: string;
}

export interface HostPanel {
  summary: HostSummary;
  hosts: HostView[];
  account: HostAccount | null;
  tips: string[];
  support_email: string;
  faq_url: string;
}

export interface SetupSession {
  session_id: string;
  state: "waiting" | "running" | "failed" | "finished";
  host_id: string | null;
  created_at: number;
  expires_at: number;
  last_event_at: number | null;
}

export interface NewSetupSession {
  session_id: string;
  token: string;
  expires_at: number;
  command: string;
}

export type TicketCategory = "hosting" | "renting" | "billing" | "account" | "other";

export interface SupportTicket {
  ticket_id: string;
  number: number;
  category: TicketCategory;
  subject: string;
  status: "open" | "answered" | "closed";
  host_id: string | null;
  issue_code: string | null;
  created_at: number;
  updated_at: number;
  closed_at: number | null;
}

// ── The live push ────────────────────────────────────────────────────

/**
 * The name new log lines are announced under on `GET /api/stream`
 * (hosts/host_events.STREAM_EVENT; a test keeps the two the same). Only the
 * machine's owner hears it. It carries no line's text: a page that hears it
 * reads its own lines, panel and counts at once instead of at its next poll.
 */
export const HOST_STREAM_EVENT = "host_event";

export interface HostPush {
  host_id: string | null;
  session_id: string | null;
  /** The newest line's id. */
  event_id: number;
  kinds: string[];
  /** The most severe of the new lines. */
  level: EventLevel;
  issue_code: string | null;
}

export function readHostPush(data: Record<string, unknown> | null | undefined): HostPush | null {
  if (!data || typeof data !== "object") return null;
  const text = (value: unknown) => (typeof value === "string" && value ? value : null);
  const host = text(data.host_id);
  const session = text(data.session_id);
  if (!host && !session) return null;
  const level = data.level === "warn" || data.level === "error" ? data.level : "info";
  return {
    host_id: host,
    session_id: session,
    event_id: typeof data.event_id === "number" ? data.event_id : 0,
    kinds: Array.isArray(data.kinds) ? data.kinds.filter((k): k is string => typeof k === "string") : [],
    level,
    issue_code: text(data.issue_code),
  };
}

/**
 * Issues that say why a machine is offline (`host_health.OFFLINE_CAUSE_CODES`;
 * a Python test holds the two equal). With one listed, the plain "offline"
 * card adds nothing: the cause says the machine shows offline, and its fix is
 * the one to follow.
 */
export const OFFLINE_CAUSES = new Set(["credentials_refused", "gpu_lost", "driver_mismatch"]);

/**
 * Log lines after which a machine's panel is read again: they change what it
 * shows above the log (an issue, a state, the shield). Every check,
 * offline-cause and machine-condition kind the server reads
 * (`host_health.CHECK_KINDS`, `OFFLINE_CAUSE_KINDS`, `MACHINE_KINDS`) is here;
 * a Python test holds that.
 */
export const PANEL_REFRESH_KINDS = new Set([
  "verification.result",
  "verification.retry",
  "check.started",
  "check.stage",
  "check.finished",
  "check.network_retry",
  "check.requested",
  "check.deferred",
  "credentials.refused",
  "agent.gpu_lost",
  "hold.started",
  "hold.cleared",
  "host.online",
  "host.offline",
  "host.paused",
  "host.resumed",
  "agent.update.requested",
  "agent.update.applied",
  "agent.update.failed",
  "agent.upgrade.started",
  "agent.upgrade.applied",
  "agent.upgrade.failed",
  "agent.rollback",
  "agent.started",
  "notice.sent",
  "rental.failed",
  "machine.warning",
  "machine.ok",
]);

/** Whether new lines change what the panel shows beyond the log itself. */
export function changesPanel(lines: { kinds?: string[]; kind?: string; level?: string }): boolean {
  if (lines.level === "warn" || lines.level === "error") return true;
  const kinds = lines.kinds ?? (lines.kind ? [lines.kind] : []);
  return kinds.some((k) => PANEL_REFRESH_KINDS.has(k));
}

// ── Requests ─────────────────────────────────────────────────────────

const enc = encodeURIComponent;

function langQuery(lang?: string): string {
  return lang ? `lang=${enc(lang)}` : "";
}

export function fetchHostPanel(lang?: string) {
  const q = langQuery(lang);
  return apiFetch<HostPanel>(`/api/host-panel${q ? `?${q}` : ""}`);
}

export function fetchHostPanelSummary(lang?: string) {
  const q = langQuery(lang);
  return apiFetch<HostSummary>(`/api/host-panel/summary${q ? `?${q}` : ""}`);
}

export function fetchHostView(hostId: string, lang?: string) {
  const q = langQuery(lang);
  return apiFetch<HostView>(`/api/host-panel/hosts/${enc(hostId)}${q ? `?${q}` : ""}`);
}

export function fetchHostEvents(hostId: string, opts: { after?: number; limit?: number; lang?: string } = {}) {
  const params = new URLSearchParams();
  if (opts.after) params.set("after", String(opts.after));
  if (opts.limit) params.set("limit", String(opts.limit));
  if (opts.lang) params.set("lang", opts.lang);
  const q = params.toString();
  return apiFetch<{ events: HostEvent[]; last_id: number }>(
    `/api/host-panel/hosts/${enc(hostId)}/events${q ? `?${q}` : ""}`,
  );
}

export function requestHostCheck(hostId: string) {
  return apiFetch<{ ok: boolean; queued: boolean; confirms_fix: boolean; scope: "full" | "network"; message: string }>(
    `/api/host-panel/hosts/${enc(hostId)}/check`,
    { method: "POST", body: "{}" },
  );
}

export function requestAgentUpdate(hostId: string) {
  return apiFetch<{ ok: boolean; version: string; message: string }>(
    `/api/host-panel/hosts/${enc(hostId)}/update-agent`,
    { method: "POST", body: "{}" },
  );
}

export function createSetupSession() {
  return apiFetch<NewSetupSession>("/api/host-panel/setup-sessions", { method: "POST", body: "{}" });
}

export function fetchSetupSession(sessionId: string, opts: { after?: number; lang?: string } = {}) {
  const params = new URLSearchParams();
  if (opts.after) params.set("after", String(opts.after));
  if (opts.lang) params.set("lang", opts.lang);
  const q = params.toString();
  return apiFetch<{ session: SetupSession; events: HostEvent[]; last_id: number }>(
    `/api/host-panel/setup-sessions/${enc(sessionId)}${q ? `?${q}` : ""}`,
  );
}

export function createSupportTicket(body: {
  category: TicketCategory;
  subject: string;
  body: string;
  host_id?: string;
  issue_code?: string;
}) {
  return apiFetch<{ ticket: SupportTicket }>("/api/support/tickets", {
    method: "POST",
    body: JSON.stringify(body),
  });
}

/** The catalog's public copy (no machine's figures), for a ?issue= link with no machine. */
export function fetchHelpIssues(lang?: string) {
  const q = langQuery(lang);
  return apiFetch<{ issues: HostIssue[]; layers: { code: string; name: string; purpose: string }[] }>(
    `/api/help/host-issues${q ? `?${q}` : ""}`,
  );
}

// ── What the page decides ────────────────────────────────────────────

/**
 * The four classes the owner asked every problem to fall into, plus "here"
 * for a fix the page itself makes (a button, or Xcel AI):
 * try again / fix your internet / something is missing on the machine /
 * fix it here / it's the renter / we look at it.
 */
export type IssueClass = "retry" | "internet" | "machine" | "here" | "renter" | "us";

const INTERNET_CODES = new Set(["network_quality", "install_network"]);

export function issueClass(issue: Pick<HostIssue, "code" | "who" | "fix_on">): IssueClass {
  if (issue.who === "wait") return "retry";
  if (issue.who === "renter") return "renter";
  if (issue.who === "us") return "us";
  if (INTERNET_CODES.has(issue.code)) return "internet";
  return issue.fix_on === "site" ? "here" : "machine";
}

/** Tailwind colour classes for a status dot. */
export function dotClass(dot: Dot | string | null | undefined): string {
  if (dot === "green") return "bg-emerald";
  if (dot === "red") return "bg-accent-red";
  return "bg-accent-gold";
}

/** How a shield layer is drawn: green passed, a red band failed, neutral otherwise. */
export type ShieldLayerState = "ok" | "fail" | "none";

export function shieldLayerState(status: string | null | undefined): ShieldLayerState {
  if (status === "pass") return "ok";
  if (status === "fail") return "fail";
  return "none";
}

export interface ShieldSummary {
  ok: number;
  failed: number;
  none: number;
  total: number;
  /** The layer to open first: the first failed one, outermost first. */
  firstFailed: number;
}

export function shieldSummary(layers: Pick<HostLayer, "status">[]): ShieldSummary {
  const states = layers.map((l) => shieldLayerState(l.status));
  return {
    ok: states.filter((s) => s === "ok").length,
    failed: states.filter((s) => s === "fail").length,
    none: states.filter((s) => s === "none").length,
    total: states.length,
    firstFailed: states.indexOf("fail"),
  };
}

/** The deep links the installer and the notices send hosts to. */
export interface PanelParams {
  host: string | null;
  session: string | null;
  issue: string | null;
  /** The owner pressed "Set up another machine". */
  setup: boolean;
}

export function readPanelParams(search: Pick<URLSearchParams, "get">): PanelParams {
  const clean = (value: string | null) => {
    const text = (value ?? "").trim();
    return text && text.length <= 128 && /^[\w.:-]+$/.test(text) ? text : null;
  };
  return {
    host: clean(search.get("host")),
    session: clean(search.get("session")),
    issue: clean(search.get("issue")),
    setup: search.get("setup") === "another",
  };
}

/**
 * The panel replaces the setup steps once a machine has passed its first
 * check, or when a link names a machine, an install session or an issue.
 * "Set up another machine" brings the steps back.
 */
export function showPanel(
  views: Pick<HostView, "admitted" | "verification">[],
  params: PanelParams,
): boolean {
  if (params.setup) return false;
  if (params.host || params.session || params.issue) return true;
  return views.some((v) => passedFirstCheck(v));
}

export function passedFirstCheck(view: Pick<HostView, "admitted" | "verification">): boolean {
  const state = view.verification?.state;
  // Verified now, or verified once (a lost verification is still past setup).
  return view.admitted && (state === "verified" || state === "deverified" || Boolean(view.verification?.last_check_at));
}

/** The machine a link or the first problem points at. */
export function pickHost(views: HostView[], params: PanelParams, current: string | null): string | null {
  if (current && views.some((v) => v.host_id === current)) return current;
  if (params.host && views.some((v) => v.host_id === params.host)) return params.host;
  if (params.issue) {
    const withIssue = views.find((v) => v.issues.some((i) => i.code === params.issue));
    if (withIssue) return withIssue.host_id;
  }
  const attention = views.find((v) => !v.readiness.ready && v.readiness.state !== "paused");
  return (attention ?? views[0])?.host_id ?? null;
}

// ── The assistant bubble's dismissals ────────────────────────────────

export const BUBBLE_DISMISS_KEY = "xcelsior-host-alert-dismissed";

/** The key one alert is dismissed under: the machine and the issue. */
export function alertKey(worst: Pick<HostSummaryWorst, "host_id" | "code"> | null | undefined): string | null {
  return worst ? `${worst.host_id}:${worst.code}` : null;
}

function readDismissed(storage: Pick<Storage, "getItem">): string[] {
  try {
    const raw = JSON.parse(storage.getItem(BUBBLE_DISMISS_KEY) || "[]");
    return Array.isArray(raw) ? raw.filter((x): x is string => typeof x === "string").slice(-50) : [];
  } catch {
    return [];
  }
}

export function isAlertDismissed(storage: Pick<Storage, "getItem">, key: string | null): boolean {
  return Boolean(key && readDismissed(storage).includes(key));
}

export function dismissAlert(storage: Pick<Storage, "getItem" | "setItem">, key: string | null): void {
  if (!key) return;
  const list = readDismissed(storage).filter((k) => k !== key);
  list.push(key);
  try {
    storage.setItem(BUBBLE_DISMISS_KEY, JSON.stringify(list.slice(-50)));
  } catch {
    /* storage full or blocked: the bubble simply shows again */
  }
}

/**
 * Forget dismissals of problems that are gone, so a machine that goes offline
 * again tomorrow gets a fresh bubble.
 */
export function pruneDismissed(storage: Pick<Storage, "getItem" | "setItem">, active: string | null): void {
  const list = readDismissed(storage);
  const kept = list.filter((k) => k === active);
  if (kept.length === list.length) return;
  try {
    storage.setItem(BUBBLE_DISMISS_KEY, JSON.stringify(kept));
  } catch {
    /* ignore */
  }
}

/** Whether the sparkle button should flash and show the bubble. */
export function assistantAlertShown(
  summary: Pick<HostSummary, "assistant" | "worst"> | null,
  storage: Pick<Storage, "getItem"> | null,
): boolean {
  if (!summary?.assistant?.alert || !summary.worst) return false;
  return !(storage && isAlertDismissed(storage, alertKey(summary.worst)));
}

// ── A check, stage by stage ──────────────────────────────────────────

export type CheckStageKey = "gpu" | "network" | "result";
export type CheckStageState = "todo" | "active" | "done" | "failed";
export type CheckOutcome = "running" | "verified" | "failed" | "stopped";

export interface CheckProgress {
  scope: "full" | "network";
  /** Unix seconds the worker started the check. */
  startedAt: number;
  /** Unix seconds the GPU stage ended, once it has. */
  gpuDoneAt: number | null;
  /** How long the worker holds every GPU at full load. */
  gpuSeconds: number | null;
  stages: { key: CheckStageKey; state: CheckStageState }[];
  /** The network test is measured again: which measurement, and when the next starts. */
  retry: { attempt: number; of: number; afterSec: number; at: number } | null;
  outcome: CheckOutcome;
  /** Unix seconds the outcome was known. */
  endedAt: number | null;
  /** The issue that ended a check early or failed it (gpus_busy, network_quality). */
  issueCode: string | null;
}

function num(value: unknown): number | null {
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

/**
 * The newest check in a machine's log, stage by stage: the GPU under load,
 * the internet test (measured again when it falls short), and the server's
 * result. Read from the lines the worker (2.6.6) and the server write, so the
 * stages move the moment those lines arrive. Null before any check started.
 */
export function checkProgress(events: HostEvent[]): CheckProgress | null {
  let start = -1;
  for (let i = events.length - 1; i >= 0; i--) {
    if (events[i].kind === "check.started") {
      start = i;
      break;
    }
  }
  if (start < 0) return null;
  const started = events[start];
  const scope = started.data?.scope === "network" ? "network" : "full";
  let gpu: CheckStageState = scope === "full" ? "active" : "done";
  let gpuDoneAt: number | null = null;
  let network: CheckStageState = scope === "full" ? "todo" : "active";
  let result: CheckStageState = "todo";
  let retry: CheckProgress["retry"] = null;
  let outcome: CheckOutcome = "running";
  let endedAt: number | null = null;
  let issueCode: string | null = null;

  for (const e of events.slice(start + 1)) {
    const data = e.data ?? {};
    if (e.kind === "check.stage" && data.stage === "network") {
      const tested = num(data.gpus_tested) ?? 0;
      const failed = num(data.gpus_failed) ?? 0;
      gpu = failed > 0 && tested === 0 ? "failed" : "done";
      gpuDoneAt = e.at;
      network = "active";
    } else if (e.kind === "check.network_retry" || e.kind === "verification.retry") {
      gpu = gpu === "active" ? "done" : gpu;
      network = "active";
      const attempt = num(data.attempt);
      const of = num(data.of);
      const after = num(data.after_sec);
      // The worker's line and the server's say the same; the worker's comes
      // from the machine that waits, so it wins when both are there.
      if (attempt !== null && of !== null && after !== null && (!retry || e.kind === "check.network_retry" || e.at > retry.at)) {
        retry = { attempt, of, afterSec: after, at: e.at };
      }
    } else if (e.kind === "verification.result") {
      const failedCodes = Array.isArray(data.failed) ? data.failed.filter((c): c is string => typeof c === "string") : [];
      const verified = data.state === "verified";
      if (gpu === "active") gpu = "done";
      network = failedCodes.some((c) => c.startsWith("network")) ? "failed" : "done";
      result = verified ? "done" : "failed";
      outcome = verified ? "verified" : "failed";
      endedAt = e.at;
      issueCode = verified ? null : (failedCodes[0] ?? e.issue_code ?? null);
      retry = null;
    } else if (e.kind === "check.finished" && outcome === "running") {
      const state = typeof data.state === "string" ? data.state : "";
      if (state === "waiting" || state === "not_run" || state === "unreported") {
        if (gpu === "active") gpu = "failed";
        else if (network === "active") network = "failed";
        outcome = "stopped";
        endedAt = e.at;
        issueCode = e.issue_code;
      }
    } else if (e.kind === "check.deferred" && outcome === "running") {
      outcome = "stopped";
      endedAt = e.at;
      issueCode = e.issue_code;
    }
  }
  const stages: CheckProgress["stages"] = [
    ...(scope === "full" ? [{ key: "gpu" as const, state: gpu }] : []),
    { key: "network", state: network },
    { key: "result", state: result === "todo" && outcome === "running" && network === "done" ? "active" : result },
  ];
  return {
    scope,
    startedAt: started.at,
    gpuDoneAt,
    gpuSeconds: num(started.data?.seconds),
    stages,
    retry,
    outcome,
    endedAt,
    issueCode,
  };
}

/** How far the running stage is, 0 to 1, from its expected length; null when unknown. */
export function stageFraction(progress: CheckProgress, now: number): number | null {
  const active = progress.stages.find((s) => s.state === "active");
  if (!active || progress.outcome !== "running") return null;
  if (active.key === "gpu" && progress.gpuSeconds) {
    // The load itself, plus about 20 s to start the benchmark and cool down.
    return Math.min(0.96, Math.max(0, (now - progress.startedAt) / (progress.gpuSeconds + 20)));
  }
  if (active.key === "network") {
    const from = progress.retry ? progress.retry.at : (progress.gpuDoneAt ?? progress.startedAt);
    // A measurement takes about 30 s; a retry waits its interval first.
    const length = (progress.retry ? progress.retry.afterSec : 0) + 30;
    return Math.min(0.96, Math.max(0, (now - from) / length));
  }
  return null;
}

/** The first machine to go live on this device is celebrated once (per machine). */
export const LIVE_CELEBRATED_KEY = "xcelsior-host-live-celebrated";

export function wasCelebrated(storage: Pick<Storage, "getItem"> | null, hostId: string): boolean {
  try {
    const raw = storage?.getItem(LIVE_CELEBRATED_KEY);
    const ids = raw ? (JSON.parse(raw) as unknown) : [];
    return Array.isArray(ids) && ids.includes(hostId);
  } catch {
    return false;
  }
}

export function markCelebrated(storage: Pick<Storage, "getItem" | "setItem"> | null, hostId: string): void {
  if (!storage) return;
  try {
    const raw = storage.getItem(LIVE_CELEBRATED_KEY);
    const parsed = raw ? (JSON.parse(raw) as unknown) : [];
    const ids = Array.isArray(parsed) ? parsed.filter((v): v is string => typeof v === "string") : [];
    if (!ids.includes(hostId)) ids.push(hostId);
    storage.setItem(LIVE_CELEBRATED_KEY, JSON.stringify(ids.slice(-50)));
  } catch {
    /* storage blocked: celebrated for this page only */
  }
}

/** The owner (or the schedule) asked for a check the machine has not started yet. */
export function checkQueued(events: Pick<HostEvent, "kind">[]): boolean {
  for (let i = events.length - 1; i >= 0; i--) {
    const kind = events[i].kind;
    if (kind === "check.requested") return true;
    if (kind === "check.started" || kind === "check.deferred" || kind === "check.finished" || kind === "verification.result") return false;
  }
  return false;
}

/** How long a finished check stays on the panel with its stages. */
export const CHECK_RESULT_SHOWN_SEC = 180;
/** A check that started longer ago than this and never ended is not drawn as running. */
export const CHECK_RUNNING_SHOWN_SEC = 20 * 60;

/** Whether the panel shows the check's stages now. */
export function showCheckProgress(progress: CheckProgress | null, queued: boolean, now: number): boolean {
  if (queued) return true;
  if (!progress) return false;
  if (progress.outcome === "running") return now - progress.startedAt < CHECK_RUNNING_SHOWN_SEC;
  return progress.endedAt !== null && now - progress.endedAt < CHECK_RESULT_SHOWN_SEC;
}
