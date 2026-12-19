"use client";

import { Suspense, useCallback, useEffect, useState } from "react";
import Link from "next/link";
import { useRouter, useSearchParams } from "next/navigation";
import { ArrowLeft, BookOpen, ChevronRight, LifeBuoy, Loader2, Plus, X } from "lucide-react";
import { useLocale } from "@/lib/locale";
import { ApiError } from "@/lib/api";
import {
  closeTicket,
  fetchMyTickets,
  fetchTicket,
  replyToTicket,
  type SupportTicket,
  type TicketThread,
} from "@/lib/support-api";
import { TicketForm } from "@/components/support/ticket-form";
import { TicketStatusBadge, TicketThreadView, formatTicketTime } from "@/components/support/ticket-thread";

function TicketList({ tickets }: { tickets: SupportTicket[] }) {
  const { t, locale } = useLocale();
  return (
    <ul className="divide-y divide-border overflow-hidden rounded-xl border border-border bg-surface">
      {tickets.map((ticket) => (
        <li key={ticket.ticket_id}>
          <Link
            href={`/dashboard/support?ticket=${encodeURIComponent(ticket.ticket_id)}`}
            className="flex items-center gap-4 p-4 transition-colors hover:bg-surface-hover"
          >
            <div className="min-w-0 flex-1 space-y-1">
              <div className="flex flex-wrap items-center gap-2 text-xs text-text-muted">
                <span className="font-mono">{t("dash.tickets.number", { number: ticket.number })}</span>
                <TicketStatusBadge status={ticket.status} />
                <span>{t(`faq.ticket_cat_${ticket.category}`)}</span>
              </div>
              <p className="truncate text-sm font-medium text-text-primary">{ticket.subject}</p>
              <p className="text-xs text-text-muted">
                {t("dash.tickets.updated", { time: formatTicketTime(ticket.updated_at, locale) })}
              </p>
            </div>
            <ChevronRight className="h-4 w-4 shrink-0 text-text-muted" aria-hidden />
          </Link>
        </li>
      ))}
    </ul>
  );
}

function Thread({ ticketId }: { ticketId: string }) {
  const { t } = useLocale();
  const [thread, setThread] = useState<TicketThread | null>(null);
  const [state, setState] = useState<"loading" | "ready" | "missing" | "error">("loading");

  const load = useCallback(async () => {
    try {
      setThread(await fetchTicket(ticketId));
      setState("ready");
    } catch (error) {
      setState(error instanceof ApiError && error.status === 404 ? "missing" : "error");
    }
  }, [ticketId]);

  useEffect(() => {
    let active = true;
    fetchTicket(ticketId)
      .then((next) => {
        if (!active) return;
        setThread(next);
        setState("ready");
      })
      .catch((error) => {
        if (active) setState(error instanceof ApiError && error.status === 404 ? "missing" : "error");
      });
    return () => {
      active = false;
    };
  }, [ticketId]);

  if (state === "loading") {
    return (
      <p role="status" className="flex items-center gap-2 text-sm text-text-secondary">
        <Loader2 className="h-4 w-4 animate-spin" aria-hidden /> {t("dash.tickets.loading")}
      </p>
    );
  }
  if (state === "missing") return <p className="text-sm text-text-secondary">{t("dash.tickets.not_found")}</p>;
  if (state === "error" || !thread) {
    return (
      <div role="alert" className="space-y-3 rounded-xl border border-accent-red/30 p-4">
        <p className="text-sm text-accent-red">{t("dash.tickets.load_error")}</p>
        <button type="button" onClick={() => void load()} className="text-sm font-medium text-accent-cyan">
          {t("dash.tickets.retry")}
        </button>
      </div>
    );
  }
  return (
    <TicketThreadView
      thread={thread}
      onReply={async (body) => {
        try {
          await replyToTicket(ticketId, body);
        } catch (error) {
          // Closed meanwhile (409): show the thread as it is now, with the reason.
          if (error instanceof ApiError && error.status === 409) await load();
          throw error;
        }
        await load();
      }}
      onClose={async () => {
        await closeTicket(ticketId);
        await load();
      }}
    />
  );
}

function SupportPageBody() {
  const { t } = useLocale();
  const router = useRouter();
  const ticketId = useSearchParams().get("ticket");
  const [tickets, setTickets] = useState<SupportTicket[]>([]);
  const [state, setState] = useState<"loading" | "ready" | "error">("loading");
  const [composing, setComposing] = useState(false);

  const load = useCallback(async () => {
    setState("loading");
    try {
      const response = await fetchMyTickets();
      setTickets(Array.isArray(response.tickets) ? response.tickets : []);
      setState("ready");
    } catch {
      setState("error");
    }
  }, []);

  useEffect(() => {
    if (ticketId) return;
    let active = true;
    fetchMyTickets()
      .then((response) => {
        if (!active) return;
        setTickets(Array.isArray(response.tickets) ? response.tickets : []);
        setState("ready");
      })
      .catch(() => {
        if (active) setState("error");
      });
    return () => {
      active = false;
    };
  }, [ticketId]);

  return (
    <div className="mx-auto max-w-4xl space-y-6">
      <header className="flex flex-wrap items-start justify-between gap-4">
        <div className="space-y-2">
          <p className="flex items-center gap-2 text-xs font-semibold uppercase tracking-widest text-accent-cyan">
            <LifeBuoy className="h-4 w-4" aria-hidden />
            {t("dash.tickets.title")}
          </p>
          <p className="max-w-2xl text-sm text-text-secondary">{t("dash.tickets.subtitle")}</p>
        </div>
        <div className="flex flex-wrap items-center gap-3">
          <Link href="/faq" className="inline-flex items-center gap-2 text-sm font-medium text-accent-cyan">
            <BookOpen className="h-4 w-4" aria-hidden />
            {t("dash.tickets.help_link")}
          </Link>
          {!ticketId ? (
            <button
              type="button"
              onClick={() => setComposing((open) => !open)}
              aria-expanded={composing}
              className="inline-flex items-center gap-2 rounded-lg border border-border px-3 py-2 text-sm font-medium text-text-primary hover:bg-surface-hover"
            >
              {composing ? <X className="h-4 w-4" aria-hidden /> : <Plus className="h-4 w-4" aria-hidden />}
              {t(composing ? "dash.tickets.new_close" : "dash.tickets.new")}
            </button>
          ) : null}
        </div>
      </header>

      {ticketId ? (
        <div className="space-y-4">
          <Link href="/dashboard/support" className="inline-flex items-center gap-2 text-sm text-text-secondary hover:text-text-primary">
            <ArrowLeft className="h-4 w-4" aria-hidden />
            {t("dash.tickets.back")}
          </Link>
          <Thread key={ticketId} ticketId={ticketId} />
        </div>
      ) : (
        <>
          {composing ? (
            <TicketForm
              variant="dashboard"
              returnTo="/dashboard/support"
              onCreated={(ticket) => {
                setComposing(false);
                router.push(`/dashboard/support?ticket=${encodeURIComponent(ticket.ticket_id)}`);
              }}
            />
          ) : null}
          {state === "loading" ? (
            <p role="status" className="flex items-center gap-2 text-sm text-text-secondary">
              <Loader2 className="h-4 w-4 animate-spin" aria-hidden /> {t("dash.tickets.loading")}
            </p>
          ) : state === "error" ? (
            <div role="alert" className="space-y-3 rounded-xl border border-accent-red/30 p-4">
              <p className="text-sm text-accent-red">{t("dash.tickets.load_error")}</p>
              <button type="button" onClick={() => void load()} className="text-sm font-medium text-accent-cyan">
                {t("dash.tickets.retry")}
              </button>
            </div>
          ) : tickets.length === 0 ? (
            <div className="rounded-xl border border-dashed border-border p-8 text-center">
              <h2 className="font-semibold">{t("dash.tickets.empty_title")}</h2>
              <p className="mt-1 text-sm text-text-secondary">{t("dash.tickets.empty_body")}</p>
            </div>
          ) : (
            <TicketList tickets={tickets} />
          )}
        </>
      )}
    </div>
  );
}

export default function SupportPage() {
  return (
    <Suspense fallback={null}>
      <SupportPageBody />
    </Suspense>
  );
}
