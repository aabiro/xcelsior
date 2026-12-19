/**
 * Help and support tickets: the API the help page (/faq), "My tickets" and the
 * admin queue use.
 *
 * A ticket is `open` while it waits on Xcelsior, `answered` while it waits on
 * the person who opened it, and `closed` when either side closed it. A ticket
 * opened from a machine (`host_id`) carries that machine's state and its last
 * log lines, which only staff see (`context`).
 */

import { ApiError, apiFetch } from "./api";
import releaseFacts from "./release-facts.json";

export type TicketCategory = "hosting" | "renting" | "billing" | "account" | "other";
/** What a ticket can be about, in the order the form offers them (`CATEGORIES` in core/support_tickets.py). */
export const TICKET_CATEGORIES = releaseFacts.supportTicket.categories as TicketCategory[];

export const TICKET_STATUSES = ["open", "answered", "closed"] as const;
export type TicketStatus = (typeof TICKET_STATUSES)[number];

/** The longest subject and message the API takes (`MAX_SUBJECT`, `MAX_BODY` in core/support_tickets.py). */
export const TICKET_SUBJECT_MAX = releaseFacts.supportTicket.subjectMax;
export const TICKET_BODY_MAX = releaseFacts.supportTicket.bodyMax;

export interface SupportTicket {
  ticket_id: string;
  number: number;
  category: TicketCategory;
  subject: string;
  status: TicketStatus;
  host_id: string | null;
  issue_code: string | null;
  created_at: number;
  updated_at: number;
  closed_at: number | null;
  /** On the admin queue only: who opened it. */
  email?: string;
}

export interface TicketMessage {
  message_id: number;
  author: "user" | "staff" | "system";
  body: string;
  created_at: number;
}

/** A machine's log line as a ticket's context carries it. */
export interface TicketContextEvent {
  event_id?: number;
  at?: number;
  source?: string;
  kind?: string;
  level?: string;
  message?: string;
  issue_code?: string | null;
}

/** What staff see beside a ticket opened from a machine. Every field is optional. */
export interface TicketContext {
  host?: Record<string, unknown> | null;
  events?: TicketContextEvent[];
  [key: string]: unknown;
}

export interface TicketThread {
  ticket: SupportTicket;
  messages: TicketMessage[];
  context?: TicketContext | null;
}

export interface NewTicket {
  category: TicketCategory;
  subject: string;
  body: string;
  host_id?: string;
  issue_code?: string;
}

export function createTicket(ticket: NewTicket) {
  return apiFetch<{ ticket: SupportTicket }>("/api/support/tickets", {
    method: "POST",
    body: JSON.stringify(ticket),
  });
}

export function fetchMyTickets() {
  return apiFetch<{ tickets: SupportTicket[] }>("/api/support/tickets");
}

export function fetchTicket(ticketId: string) {
  return apiFetch<TicketThread>(`/api/support/tickets/${encodeURIComponent(ticketId)}`);
}

export function replyToTicket(ticketId: string, body: string) {
  return apiFetch<{ message: TicketMessage }>(
    `/api/support/tickets/${encodeURIComponent(ticketId)}/messages`,
    { method: "POST", body: JSON.stringify({ body }) },
  );
}

export function closeTicket(ticketId: string) {
  return apiFetch<{ ticket: SupportTicket }>(
    `/api/support/tickets/${encodeURIComponent(ticketId)}/close`,
    { method: "POST" },
  );
}

export type AdminTicketFilter = TicketStatus | "all";

export function fetchAdminTickets(status: AdminTicketFilter = "open") {
  return apiFetch<{ tickets: SupportTicket[] }>(
    `/api/admin/support/tickets?status=${encodeURIComponent(status)}`,
  );
}

export function fetchAdminTicket(ticketId: string) {
  return apiFetch<TicketThread>(`/api/admin/support/tickets/${encodeURIComponent(ticketId)}`);
}

export function replyAsStaff(ticketId: string, body: string) {
  return apiFetch<{ message: TicketMessage }>(
    `/api/admin/support/tickets/${encodeURIComponent(ticketId)}/messages`,
    { method: "POST", body: JSON.stringify({ body }) },
  );
}

export function closeAsStaff(ticketId: string) {
  return apiFetch<{ ticket: SupportTicket }>(
    `/api/admin/support/tickets/${encodeURIComponent(ticketId)}/close`,
    { method: "POST" },
  );
}

/**
 * The plain words a ticket call was refused with, when the server gave some:
 * `{"ok": false, "error": {"code": "http_error", "message": "..."}}`. A form
 * that failed field validation (`validation_error`) has no words for a person.
 */
export function ticketRefusal(error: unknown): string | undefined {
  if (!(error instanceof ApiError) || error.status < 400 || error.status >= 500) return undefined;
  const body = error.body as { error?: { code?: unknown; message?: unknown }; detail?: unknown } | undefined;
  const refusal = body?.error;
  if (refusal && refusal.code !== "validation_error" && typeof refusal.message === "string" && refusal.message.trim()) {
    return refusal.message.trim();
  }
  if (typeof body?.detail === "string" && body.detail.trim()) return body.detail.trim();
  return undefined;
}

// ── Public help content ──────────────────────────────────────────────

/** One host issue, as hosts/host_issues.describe() writes it. */
export interface HelpIssue {
  code: string;
  layer: string | null;
  who: "you" | "wait" | "renter" | "us";
  who_label: string;
  fix_on: "machine" | "site" | "nowhere";
  action: string;
  action_label: string;
  severity: "blocking" | "warning" | "info";
  title: string;
  short?: string;
  plain: string;
  steps: string[];
  /** What was measured on one machine. The help page's issues are about any machine, so it is empty there. */
  facts?: { key: string; label: string; value: string }[];
  commands: string[];
  /** The section id on the help page (`issue-network-quality`); `issueAnchor()` gives the same. */
  anchor?: string;
  docs_url: string;
  support_email: string;
}

export interface HostIssueHelp {
  issues: HelpIssue[];
  layers: { code: string; name: string; purpose: string }[];
  who_labels: Record<string, string>;
}

export function fetchHostIssueHelp(lang: "en" | "fr") {
  return apiFetch<HostIssueHelp>(`/api/help/host-issues?lang=${lang}`);
}

/** The heading id of an issue's section on the help page: `issue-network-quality`. */
export function issueAnchor(code: string): string {
  return `issue-${code.replace(/_/g, "-")}`;
}
