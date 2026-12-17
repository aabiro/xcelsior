/**
 * Spending limits, in the words an agent has to say to a person.
 *
 * An agent told a user "10-minute GPU smoke test, CA$0.0133" while the plan it
 * prepared authorized an hour, and nothing stopped the instance at ten minutes.
 * The server now enforces a limit on every launch (`max_spend_micros`, or
 * `max_runtime_minutes` converted at the quoted rate) and stops the instance
 * before it is reached. What is left for this layer is making sure the agent
 * asks for one and cannot misreport it: every result that creates or changes a
 * limit states the amount, the time it buys, that the instance stops itself,
 * and when the approval expires, with a link the user can open.
 *
 * Money arrives from the API as integer micros of CAD and leaves here as text.
 * Nothing in this module does arithmetic on money other than dividing for
 * display, and the one CAD → micros conversion for inputs.
 */
import { loadConfig } from "../config.js";

/** The dashboard is served from the public site's origin. */
const { siteUrl } = loadConfig();

/** The server's bounds (control_plane/launch/spend_cap.py). */
export const MAX_RUNTIME_MINUTES = 43_200;
export const MAX_SPEND_CAD = 1_000_000;

const MICROS_PER_CAD = 1_000_000;

/**
 * Pipeline stage action types that launch an instance, and so must carry a
 * spending limit (control_plane/pipelines.py `INSTANCE_LAUNCHING_ACTIONS`).
 */
export const LAUNCHING_STAGE_ACTIONS: ReadonlySet<string> = new Set(["create_instance"]);

/** Plan states in which nobody needs to approve anything any more. */
const APPROVED_STATES = new Set(["approved", "executing", "succeeded"]);

/** Whether a plan in `state` has been approved (or has run since). */
export function isApprovedState(state: unknown): boolean {
  return APPROVED_STATES.has(String(state ?? ""));
}

export function cadToMicros(cad: number): number {
  return Math.round(cad * MICROS_PER_CAD);
}

/** A finite number from an API field, or null. */
export function numberOrNull(value: unknown): number | null {
  if (typeof value === "number" && Number.isFinite(value)) return value;
  if (typeof value === "string" && value.trim() !== "" && Number.isFinite(Number(value))) {
    return Number(value);
  }
  return null;
}

/**
 * `CA$0.0133`, `CA$0.08`, `CA$1,234.50`.
 *
 * Amounts under a dollar keep three significant digits. Rounding a ten-minute
 * limit of CA$0.0133 to "CA$0.01" is the kind of figure that let the original
 * report be wrong without anyone noticing.
 */
export function formatCad(micros: number): string {
  const cad = micros / MICROS_PER_CAD;
  const size = Math.abs(cad);
  const decimals = size === 0 || size >= 1
    ? 2
    : Math.min(6, Math.max(2, 2 - Math.floor(Math.log10(size))));
  const text = new Intl.NumberFormat("en-CA", {
    minimumFractionDigits: 2,
    maximumFractionDigits: decimals,
  }).format(Math.abs(cad));
  return `${cad < 0 ? "-" : ""}CA$${text}`;
}

/** `10 minutes`, `1 hour 30 minutes`, `30 days`. */
export function formatDuration(minutes: number): string {
  if (!Number.isFinite(minutes) || minutes < 1) return "less than a minute";
  const total = Math.round(minutes);
  const days = Math.floor(total / 1440);
  const hours = Math.floor((total % 1440) / 60);
  const mins = total % 60;
  const parts: string[] = [];
  if (days) parts.push(`${days} ${days === 1 ? "day" : "days"}`);
  if (hours) parts.push(`${hours} ${hours === 1 ? "hour" : "hours"}`);
  if (mins) parts.push(`${mins} ${mins === 1 ? "minute" : "minutes"}`);
  return parts.join(" ");
}

/**
 * An approval link a person can open from wherever the agent shows it.
 *
 * The API returns `/dashboard/launch-plans/{id}`. Relative to what? The agent
 * has no origin to resolve it against, so it either pasted a path the user
 * could not click or guessed a host.
 */
export function absoluteUrl(url: unknown): string | null {
  if (typeof url !== "string" || !url) return null;
  if (/^https?:\/\//i.test(url)) return url;
  if (url.startsWith("/")) return `${siteUrl}${url}`;
  return null;
}

/** When a plan expires: `2026-12-06 16:20 UTC`, and `in about 15 minutes`. */
export interface Expiry {
  stamp: string;
  relative: string | null;
}

export function describeExpiry(iso: unknown, now: number = Date.now()): Expiry | null {
  if (typeof iso !== "string" || !iso) return null;
  const at = Date.parse(iso);
  if (Number.isNaN(at)) return { stamp: iso, relative: null };
  const stamp = `${new Date(at).toISOString().slice(0, 16).replace("T", " ")} UTC`;
  const left = (at - now) / 60_000;
  return { stamp, relative: left > 0 ? `in about ${formatDuration(left)}` : "already passed" };
}

/**
 * Whether a person still has to approve this plan.
 *
 * The old answer was `confirm && !plan_id` — a fact about the *call*, not the
 * plan — so a preview reported `approval_required: false` beside
 * `approval_mode: "human"`. An unknown mode is treated as needing approval:
 * saying "no approval needed" wrongly sends the agent to execute a plan that
 * will be refused, and the user never sees the link.
 */
export function approvalRequired(plan: Record<string, unknown>): boolean {
  const state = String(plan.status ?? plan.approval_state ?? "");
  if (APPROVED_STATES.has(state)) return false;
  if (plan.passphrase_required === true) return true;
  const mode = plan.approval_mode;
  return mode !== "standing_policy" && mode !== "none";
}

/** What a prepared plan asks of the user, and by when. */
export interface PlanApproval {
  planId: string;
  needsApproval: boolean;
  approvalUrl: string | null;
  expiry: Expiry | null;
  /** When the plan expires, in epoch milliseconds, or null when unknown. */
  expiresAtMs: number | null;
  /** The approval and expiry sentences, ready to show. */
  lines: string[];
}

export function planApproval(plan: Record<string, unknown>): PlanApproval {
  const planId = String(plan.plan_id ?? "");
  const needsApproval = approvalRequired(plan);
  // A protected prompt can only open this plan at the configured HTTPS site.
  // Never copy a redirect, query string or foreign URL supplied by a tool.
  const approvalUrl = plan.passphrase_required === true
    ? /^https:\/\//i.test(siteUrl) && /^[a-zA-Z0-9_-]+$/.test(planId)
      ? `${siteUrl}/dashboard/launch-plans/${encodeURIComponent(planId)}` : null
    : absoluteUrl(plan.approval_url);
  const expiry = describeExpiry(plan.expires_at);
  const parsedExpiry = typeof plan.expires_at === "string" ? Date.parse(plan.expires_at) : NaN;
  const expiresAtMs = Number.isNaN(parsedExpiry) ? null : parsedExpiry;
  const when = expiry ? `${expiry.stamp}${expiry.relative ? ` (${expiry.relative})` : ""}` : "";
  const lines: string[] = [];
  if (needsApproval) {
    lines.push(
      approvalUrl
        ? `It needs the user's approval. Approval link: ${approvalUrl}`
        : "It needs the user's approval, in the Xcelsior dashboard under launch plans.",
    );
    if (expiry) {
      lines.push(
        `The approval expires at ${when}. After that this plan cannot be used and a new one ` +
          "has to be prepared.",
      );
    }
  } else {
    const state = String(plan.status ?? plan.approval_state ?? "");
    lines.push(
      APPROVED_STATES.has(state)
        ? "It is already approved."
        : `No person needs to approve it (approval_mode: ${String(plan.approval_mode)}).`,
    );
    if (expiry) lines.push(`The plan expires at ${when}; use it before then.`);
  }
  return { planId, needsApproval, approvalUrl, expiry, expiresAtMs, lines };
}

/**
 * `Tell the user A, B and C, and give them the approval link. `
 *
 * The facts are given as phrases so each tool names its own; the expiry is
 * appended here because every plan has one and leaving it out is how a user
 * comes back to a link that no longer works.
 */
export function tellTheUser(facts: string[], approval: PlanApproval): string {
  const all = [...facts];
  if (approval.expiry) {
    all.push(`when the ${approval.needsApproval ? "approval" : "plan"} expires (${approval.expiry.stamp})`);
  }
  if (!all.length) return "";
  const list = all.length > 1 ? `${all.slice(0, -1).join(", ")} and ${all.at(-1)}` : all[0];
  const link = approval.needsApproval && approval.approvalUrl ? ", and give them the approval link" : "";
  return `Tell the user ${list}${link}. `;
}

/** Exactly one of a time limit and a money limit, or why not. */
export type LimitChoice =
  | { kind: "minutes"; minutes: number }
  | { kind: "micros"; micros: number }
  | { kind: "missing" }
  | { kind: "both" };

export function chooseLimit(minutes: number | undefined, cad: number | undefined): LimitChoice {
  const hasMinutes = minutes !== undefined && minutes !== null;
  const hasCad = cad !== undefined && cad !== null;
  if (hasMinutes && hasCad) return { kind: "both" };
  if (hasMinutes) return { kind: "minutes", minutes: minutes as number };
  if (hasCad) return { kind: "micros", micros: cadToMicros(cad as number) };
  return { kind: "missing" };
}

/** The limit fields of a `spend_cap` object, read defensively. */
export interface SpendCapFacts {
  limitMicros: number | null;
  hourlyMicros: number | null;
  minutes: number | null;
  stopMarginSeconds: number | null;
}

export function spendCapFacts(plan: Record<string, unknown>): SpendCapFacts {
  const cap = (plan.spend_cap ?? null) as Record<string, unknown> | null;
  const estimate = (plan.estimate ?? null) as Record<string, unknown> | null;
  const limitMicros = numberOrNull(cap?.max_spend_micros);
  const hourlyMicros = numberOrNull(cap?.hourly_burn_micros) ?? numberOrNull(estimate?.hourly_burn_micros);
  const minutes = numberOrNull(cap?.runway_minutes)
    ?? (limitMicros !== null && hourlyMicros ? (limitMicros * 60) / hourlyMicros : null);
  return {
    limitMicros: limitMicros && limitMicros > 0 ? limitMicros : null,
    hourlyMicros: hourlyMicros && hourlyMicros > 0 ? hourlyMicros : null,
    minutes,
    stopMarginSeconds: numberOrNull(cap?.stop_margin_seconds),
  };
}

/** `about 10 minutes at CA$0.08/hr`, or "" when the rate is unknown. */
export function runwayPhrase(minutes: number | null, hourlyMicros: number | null): string {
  if (minutes === null) return "";
  const rate = hourlyMicros ? ` at ${formatCad(hourlyMicros)}/hr` : "";
  return `about ${formatDuration(minutes)}${rate}`;
}
