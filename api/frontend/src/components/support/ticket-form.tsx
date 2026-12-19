"use client";

import { useId, useState, type FormEvent } from "react";
import Link from "next/link";
import { CheckCircle2, Loader2, LogIn, Send } from "lucide-react";
import { useAuth } from "@/lib/auth";
import { useLocale } from "@/lib/locale";
import { ApiError } from "@/lib/api";
import {
  TICKET_BODY_MAX,
  TICKET_CATEGORIES,
  TICKET_SUBJECT_MAX,
  createTicket,
  ticketRefusal,
  type SupportTicket,
  type TicketCategory,
} from "@/lib/support-api";
import { cn } from "@/lib/utils";

const SUBJECT_MIN = 3;
const BODY_MIN = 10;

type Phase = "idle" | "submitting" | "sent";

/**
 * The words a failed ticket shows. A day's limit and an expired session have
 * their own (translated) words; any other refusal shows the server's reason.
 */
export function ticketError(error: unknown): { key: string } | { message: string } {
  if (error instanceof ApiError) {
    if (error.status === 429) return { key: "faq.ticket_error_limit" };
    if (error.status === 401) return { key: "faq.ticket_error_session" };
  }
  const refusal = ticketRefusal(error);
  return refusal ? { message: refusal } : { key: "faq.ticket_error_generic" };
}

/**
 * Open a support ticket. Signed out, it offers sign-in (back to `returnTo`).
 * `variant` picks the look: the marketing site's, or the dashboard's.
 */
export function TicketForm({
  variant = "site",
  returnTo = "/faq#ask",
  defaultCategory = "hosting",
  hostId,
  issueCode,
  onCreated,
}: {
  variant?: "site" | "dashboard";
  returnTo?: string;
  defaultCategory?: TicketCategory;
  hostId?: string;
  issueCode?: string;
  onCreated?: (ticket: SupportTicket) => void;
}) {
  const { user, loading } = useAuth();
  const { t } = useLocale();
  const id = useId();
  const [category, setCategory] = useState<TicketCategory>(defaultCategory);
  const [subject, setSubject] = useState("");
  const [body, setBody] = useState("");
  const [phase, setPhase] = useState<Phase>("idle");
  const [error, setError] = useState<string>("");
  const [sent, setSent] = useState<SupportTicket | null>(null);
  const site = variant === "site";

  const field = site
    ? "site-field"
    : "w-full rounded-lg border border-border bg-navy px-3 py-2 text-sm text-text-primary placeholder:text-text-muted focus:outline-none focus:ring-2 focus:ring-ice-blue";
  const label = site ? "faq-ticket-label" : "text-sm font-medium text-text-secondary";
  const primary = site
    ? "site-button site-button-primary"
    : "inline-flex items-center gap-2 rounded-lg bg-accent-cyan px-4 py-2 text-sm font-semibold text-navy disabled:opacity-60";
  const ghost = site
    ? "site-button site-button-ghost"
    : "inline-flex items-center gap-2 rounded-lg border border-border px-4 py-2 text-sm font-medium text-text-primary hover:bg-surface-hover";

  if (loading) {
    return (
      <div className={site ? "faq-ticket-card" : "rounded-xl border border-border bg-surface p-5"} aria-busy="true">
        <Loader2 className="h-4 w-4 animate-spin" aria-hidden />
      </div>
    );
  }

  if (!user) {
    return (
      <div
        className={site ? "faq-ticket-card" : "rounded-xl border border-border bg-surface p-5"}
        data-state="signed-out"
      >
        <h3 className={site ? "site-card-title" : "font-semibold"}>{t("faq.ask_signed_out_title")}</h3>
        <p className={site ? "site-card-copy" : "mt-1 text-sm text-text-secondary"}>{t("faq.ask_signed_out_desc")}</p>
        <Link
          href={`/login?redirect=${encodeURIComponent(returnTo)}`}
          className={cn(primary, "faq-ticket-action")}
        >
          <LogIn className="h-4 w-4" aria-hidden />
          {t("faq.ask_sign_in")}
        </Link>
      </div>
    );
  }

  if (phase === "sent" && sent) {
    return (
      <div
        className={site ? "faq-ticket-card" : "rounded-xl border border-emerald/30 bg-emerald/5 p-5"}
        role="status"
        data-state="sent"
      >
        <div className="faq-ticket-sent-head flex items-center gap-2">
          <CheckCircle2 className="h-5 w-5 text-emerald" aria-hidden />
          <h3 className={site ? "site-card-title" : "font-semibold"}>
            {t("faq.ticket_sent_title", { number: sent.number })}
          </h3>
        </div>
        <p className={site ? "site-card-copy" : "mt-1 text-sm text-text-secondary"}>{t("faq.ticket_sent_body")}</p>
        <div className="faq-ticket-actions mt-4 flex flex-wrap gap-3">
          <Link href={`/dashboard/support?ticket=${encodeURIComponent(sent.ticket_id)}`} className={primary}>
            {t("faq.ticket_view")}
          </Link>
          <button
            type="button"
            className={ghost}
            onClick={() => {
              setSent(null);
              setSubject("");
              setBody("");
              setPhase("idle");
            }}
          >
            {t("faq.ticket_another")}
          </button>
        </div>
      </div>
    );
  }

  async function submit(event: FormEvent) {
    event.preventDefault();
    const cleanSubject = subject.trim();
    const cleanBody = body.trim();
    if (cleanSubject.length < SUBJECT_MIN) {
      setError(t("faq.ticket_error_subject"));
      return;
    }
    if (cleanBody.length < BODY_MIN) {
      setError(t("faq.ticket_error_body"));
      return;
    }
    setError("");
    setPhase("submitting");
    try {
      const { ticket } = await createTicket({
        category,
        subject: cleanSubject,
        body: cleanBody,
        ...(hostId ? { host_id: hostId } : {}),
        ...(issueCode ? { issue_code: issueCode } : {}),
      });
      setSent(ticket);
      setPhase("sent");
      onCreated?.(ticket);
    } catch (err) {
      const shown = ticketError(err);
      setError("message" in shown ? shown.message : t(shown.key));
      setPhase("idle");
    }
  }

  const submitting = phase === "submitting";
  return (
    <form
      className={site ? "faq-ticket-card faq-ticket-form" : "space-y-4 rounded-xl border border-border bg-surface p-5"}
      onSubmit={submit}
      noValidate
      data-state={submitting ? "submitting" : "idle"}
    >
      <div className={site ? "faq-ticket-row" : "space-y-1.5"}>
        <label htmlFor={`${id}-category`} className={label}>
          {t("faq.ticket_category")}
        </label>
        <select
          id={`${id}-category`}
          className={field}
          value={category}
          onChange={(event) => setCategory(event.target.value as TicketCategory)}
          disabled={submitting}
        >
          {TICKET_CATEGORIES.map((value) => (
            <option key={value} value={value}>
              {t(`faq.ticket_cat_${value}`)}
            </option>
          ))}
        </select>
      </div>
      <div className={site ? "faq-ticket-row" : "space-y-1.5"}>
        <label htmlFor={`${id}-subject`} className={label}>
          {t("faq.ticket_subject")}
        </label>
        <input
          id={`${id}-subject`}
          className={field}
          value={subject}
          maxLength={TICKET_SUBJECT_MAX}
          placeholder={t("faq.ticket_subject_placeholder")}
          onChange={(event) => setSubject(event.target.value)}
          disabled={submitting}
          autoComplete="off"
        />
      </div>
      <div className={site ? "faq-ticket-row" : "space-y-1.5"}>
        <label htmlFor={`${id}-body`} className={label}>
          {t("faq.ticket_body")}
        </label>
        <textarea
          id={`${id}-body`}
          className={cn(field, "faq-ticket-body min-h-[140px]")}
          value={body}
          maxLength={TICKET_BODY_MAX}
          rows={6}
          placeholder={t("faq.ticket_body_placeholder")}
          onChange={(event) => setBody(event.target.value)}
          disabled={submitting}
          aria-describedby={`${id}-hint`}
        />
        <p id={`${id}-hint`} className={site ? "faq-ticket-hint" : "text-xs text-text-muted"}>
          {t("faq.ticket_body_hint")}{" "}
          <span className="faq-ticket-count">
            {t("faq.ticket_count", { count: body.length, max: TICKET_BODY_MAX })}
          </span>
        </p>
      </div>
      {error ? (
        <p role="alert" className={site ? "faq-ticket-error" : "text-sm text-accent-red"}>
          {error}
        </p>
      ) : null}
      <button type="submit" className={cn(primary, "faq-ticket-action")} disabled={submitting}>
        {submitting ? <Loader2 className="h-4 w-4 animate-spin" aria-hidden /> : <Send className="h-4 w-4" aria-hidden />}
        {t(submitting ? "faq.ticket_submitting" : "faq.ticket_submit")}
      </button>
    </form>
  );
}
