"use client";

import { useState, type FormEvent } from "react";
import { Bot, Cpu, Headphones, Loader2, Lock, Send, User } from "lucide-react";
import { useLocale } from "@/lib/locale";
import {
  TICKET_BODY_MAX,
  ticketRefusal,
  type SupportTicket,
  type TicketContext,
  type TicketContextEvent,
  type TicketMessage,
  type TicketStatus,
  type TicketThread,
} from "@/lib/support-api";
import { cn } from "@/lib/utils";

export const STATUS_TONE: Record<TicketStatus, string> = {
  open: "border-accent-gold/30 bg-accent-gold/10 text-accent-gold",
  answered: "border-accent-cyan/30 bg-accent-cyan/10 text-accent-cyan",
  closed: "border-border bg-surface text-text-muted",
};

export function TicketStatusBadge({ status }: { status: TicketStatus }) {
  const { t } = useLocale();
  return (
    <span className={cn("inline-flex items-center rounded-full border px-2.5 py-0.5 text-xs font-medium", STATUS_TONE[status])}>
      {t(`dash.tickets.status_${status}`)}
    </span>
  );
}

export function formatTicketTime(seconds: number | null | undefined, locale: string): string {
  if (!seconds || !Number.isFinite(seconds)) return "";
  return new Date(seconds * 1000).toLocaleString(locale === "fr" ? "fr-CA" : "en-CA", {
    dateStyle: "medium",
    timeStyle: "short",
  });
}

function Author({ message }: { message: TicketMessage }) {
  const { t } = useLocale();
  const Icon = message.author === "staff" ? Headphones : message.author === "system" ? Bot : User;
  const name =
    message.author === "staff" ? t("dash.tickets.staff") : message.author === "system" ? t("dash.tickets.system") : t("dash.tickets.you");
  return (
    <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-text-secondary">
      <Icon className="h-3.5 w-3.5" aria-hidden />
      {name}
    </span>
  );
}

function ContextEvents({ events }: { events: TicketContextEvent[] }) {
  const { t, locale } = useLocale();
  if (!events.length) return null;
  return (
    <div className="space-y-2">
      <h4 className="text-xs font-semibold uppercase tracking-wide text-text-muted">{t("dash.tickets.admin_context_log")}</h4>
      <ol className="max-h-72 space-y-1 overflow-y-auto rounded-lg border border-border bg-navy p-3 font-mono text-xs">
        {events.map((event, index) => (
          <li
            key={event.event_id ?? index}
            className={cn(
              "whitespace-pre-wrap break-words",
              event.level === "error" ? "text-accent-red" : event.level === "warn" ? "text-accent-gold" : "text-text-secondary",
            )}
          >
            <span className="text-text-muted">{formatTicketTime(event.at, locale)}</span>{" "}
            {event.source ? <span className="text-text-muted">[{event.source}]</span> : null} {event.message}
            {event.issue_code ? <span className="text-text-muted"> ({event.issue_code})</span> : null}
          </li>
        ))}
      </ol>
    </div>
  );
}

/** What staff see beside a ticket opened from a machine: its state, its log, and the rest raw. */
export function TicketContextPanel({ ticket, context }: { ticket: SupportTicket; context?: TicketContext | null }) {
  const { t } = useLocale();
  if (!context || Object.keys(context).length === 0) return null;
  const host = (context.host ?? null) as Record<string, unknown> | null;
  const events = Array.isArray(context.events) ? context.events : [];
  const readiness = host && typeof host.readiness === "object" && host.readiness ? (host.readiness as Record<string, unknown>) : null;
  const issues = host && Array.isArray(host.issues) ? (host.issues as Record<string, unknown>[]) : [];
  return (
    <section className="space-y-3 rounded-xl border border-border bg-surface p-4" aria-label={t("dash.tickets.admin_context")}>
      <h3 className="flex items-center gap-2 text-sm font-semibold">
        <Cpu className="h-4 w-4 text-accent-cyan" aria-hidden />
        {t("dash.tickets.admin_context")}
      </h3>
      {host ? (
        <dl className="grid gap-x-4 gap-y-1 text-sm sm:grid-cols-[auto_1fr]">
          {typeof host.name === "string" ? (<><dt className="text-text-muted">Name</dt><dd>{host.name}</dd></>) : null}
          {ticket.host_id ? (<><dt className="text-text-muted">Host</dt><dd className="font-mono text-xs">{ticket.host_id}</dd></>) : null}
          {readiness && typeof readiness.label === "string" ? (<><dt className="text-text-muted">State</dt><dd>{readiness.label}</dd></>) : null}
          {issues.length ? (
            <>
              <dt className="text-text-muted">Issues</dt>
              <dd>
                <ul className="list-disc pl-4">
                  {issues.map((issue, index) => (
                    <li key={String(issue.code ?? index)}>
                      {String(issue.title ?? issue.code ?? "")}
                      {issue.code ? <span className="text-text-muted"> ({String(issue.code)})</span> : null}
                    </li>
                  ))}
                </ul>
              </dd>
            </>
          ) : null}
        </dl>
      ) : null}
      {ticket.issue_code ? <p className="text-xs text-text-muted">{t("dash.tickets.admin_issue", { code: ticket.issue_code })}</p> : null}
      <ContextEvents events={events} />
      <details className="text-xs">
        <summary className="cursor-pointer text-text-muted">{t("dash.tickets.admin_context_raw")}</summary>
        <pre className="mt-2 max-h-80 overflow-auto rounded-lg border border-border bg-navy p-3">{JSON.stringify(context, null, 2)}</pre>
      </details>
    </section>
  );
}

/**
 * A ticket's thread with its reply box and close button. `staff` shows the
 * attached machine state and words the reply for the person who reads it.
 */
export function TicketThreadView({
  thread,
  staff = false,
  onReply,
  onClose,
}: {
  thread: TicketThread;
  staff?: boolean;
  onReply: (body: string) => Promise<void>;
  onClose: () => Promise<void>;
}) {
  const { t, locale } = useLocale();
  const { ticket, messages } = thread;
  const [reply, setReply] = useState("");
  const [busy, setBusy] = useState<"" | "send" | "close">("");
  const [error, setError] = useState("");
  const closed = ticket.status === "closed";

  async function send(event: FormEvent) {
    event.preventDefault();
    const body = reply.trim();
    if (!body) return;
    setBusy("send");
    setError("");
    try {
      await onReply(body);
      setReply("");
    } catch (err) {
      setError(ticketRefusal(err) ?? t("dash.tickets.send_error"));
    } finally {
      setBusy("");
    }
  }

  async function close() {
    setBusy("close");
    setError("");
    try {
      await onClose();
    } catch (err) {
      setError(ticketRefusal(err) ?? t("dash.tickets.close_error"));
    } finally {
      setBusy("");
    }
  }

  return (
    <div className="space-y-4">
      <header className="space-y-2">
        <div className="flex flex-wrap items-center gap-2 text-xs text-text-muted">
          <span className="font-mono">{t("dash.tickets.number", { number: ticket.number })}</span>
          <TicketStatusBadge status={ticket.status} />
          <span>{t(`faq.ticket_cat_${ticket.category}`)}</span>
          {ticket.host_id ? <span>{t("dash.tickets.machine", { host: ticket.host_id })}</span> : null}
          {staff && ticket.email ? <span>{t("dash.tickets.admin_from", { email: ticket.email })}</span> : null}
        </div>
        <h2 className="text-lg font-semibold text-text-primary">{ticket.subject}</h2>
        <p className="text-xs text-text-muted">{t("dash.tickets.opened", { time: formatTicketTime(ticket.created_at, locale) })}</p>
      </header>

      {staff ? <TicketContextPanel ticket={ticket} context={thread.context} /> : null}

      <ol className="space-y-3" aria-label={ticket.subject}>
        {messages.map((message) => (
          <li
            key={message.message_id}
            className={cn(
              "rounded-xl border p-4",
              message.author === "staff" ? "border-accent-cyan/25 bg-accent-cyan/5" : message.author === "system" ? "border-border bg-navy" : "border-border bg-surface",
            )}
          >
            <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
              <Author message={message} />
              <time className="text-xs text-text-muted" dateTime={new Date(message.created_at * 1000).toISOString()}>
                {formatTicketTime(message.created_at, locale)}
              </time>
            </div>
            <p className="whitespace-pre-wrap break-words text-sm leading-relaxed text-text-primary">{message.body}</p>
          </li>
        ))}
      </ol>

      {closed ? (
        <p className="flex items-center gap-2 rounded-lg border border-border bg-surface p-3 text-sm text-text-secondary">
          <Lock className="h-4 w-4" aria-hidden />
          {t("dash.tickets.closed_note")}
        </p>
      ) : (
        <form className="space-y-3" onSubmit={send}>
          <label htmlFor={`reply-${ticket.ticket_id}`} className="text-sm font-medium text-text-secondary">
            {t("dash.tickets.reply_label")}
          </label>
          <textarea
            id={`reply-${ticket.ticket_id}`}
            className="min-h-[120px] w-full rounded-lg border border-border bg-navy px-3 py-2 text-sm text-text-primary placeholder:text-text-muted focus:outline-none focus:ring-2 focus:ring-ice-blue"
            value={reply}
            maxLength={TICKET_BODY_MAX}
            placeholder={t(staff ? "dash.tickets.admin_reply_placeholder" : "dash.tickets.reply_placeholder")}
            onChange={(event) => setReply(event.target.value)}
            disabled={busy !== ""}
          />
          {error ? <p role="alert" className="text-sm text-accent-red">{error}</p> : null}
          <div className="flex flex-wrap items-center gap-3">
            <button
              type="submit"
              disabled={busy !== "" || !reply.trim()}
              className="inline-flex items-center gap-2 rounded-lg bg-accent-cyan px-4 py-2 text-sm font-semibold text-navy disabled:opacity-60"
            >
              {busy === "send" ? <Loader2 className="h-4 w-4 animate-spin" aria-hidden /> : <Send className="h-4 w-4" aria-hidden />}
              {t(busy === "send" ? "dash.tickets.sending" : staff ? "dash.tickets.admin_send" : "dash.tickets.send")}
            </button>
            <button
              type="button"
              onClick={close}
              disabled={busy !== ""}
              className="inline-flex items-center gap-2 rounded-lg border border-border px-4 py-2 text-sm font-medium text-text-secondary hover:bg-surface-hover disabled:opacity-60"
            >
              {busy === "close" ? <Loader2 className="h-4 w-4 animate-spin" aria-hidden /> : <Lock className="h-4 w-4" aria-hidden />}
              {t(busy === "close" ? "dash.tickets.closing" : "dash.tickets.close")}
            </button>
          </div>
        </form>
      )}
    </div>
  );
}
