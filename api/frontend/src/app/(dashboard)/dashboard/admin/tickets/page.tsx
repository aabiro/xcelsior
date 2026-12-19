"use client";

import { Suspense, useCallback, useEffect, useState } from "react";
import Link from "next/link";
import { useRouter, useSearchParams } from "next/navigation";
import { LifeBuoy, Loader2, RefreshCw } from "lucide-react";
import { useLocale } from "@/lib/locale";
import { ApiError } from "@/lib/api";
import {
  closeAsStaff,
  fetchAdminTicket,
  fetchAdminTickets,
  replyAsStaff,
  type AdminTicketFilter,
  type SupportTicket,
  type TicketThread,
} from "@/lib/support-api";
import { TicketStatusBadge, TicketThreadView, formatTicketTime } from "@/components/support/ticket-thread";
import { cn } from "@/lib/utils";

const FILTERS: { value: AdminTicketFilter; labelKey: string }[] = [
  { value: "open", labelKey: "dash.tickets.admin_filter_open" },
  { value: "answered", labelKey: "dash.tickets.admin_filter_answered" },
  { value: "closed", labelKey: "dash.tickets.admin_filter_closed" },
  { value: "all", labelKey: "dash.tickets.admin_filter_all" },
];

function isFilter(value: string | null): value is AdminTicketFilter {
  return FILTERS.some((filter) => filter.value === value);
}

function AdminThread({ ticketId, onChanged }: { ticketId: string; onChanged: () => void }) {
  const { t } = useLocale();
  const [thread, setThread] = useState<TicketThread | null>(null);
  const [state, setState] = useState<"loading" | "ready" | "error">("loading");

  const load = useCallback(async () => {
    try {
      setThread(await fetchAdminTicket(ticketId));
      setState("ready");
    } catch {
      setState("error");
    }
  }, [ticketId]);

  useEffect(() => {
    let active = true;
    fetchAdminTicket(ticketId)
      .then((next) => {
        if (!active) return;
        setThread(next);
        setState("ready");
      })
      .catch(() => {
        if (active) setState("error");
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
      staff
      thread={thread}
      onReply={async (body) => {
        try {
          await replyAsStaff(ticketId, body);
        } catch (error) {
          // Closed meanwhile (409): show the thread as it is now, with the reason.
          if (error instanceof ApiError && error.status === 409) await load();
          throw error;
        }
        await load();
        onChanged();
      }}
      onClose={async () => {
        await closeAsStaff(ticketId);
        await load();
        onChanged();
      }}
    />
  );
}

function AdminTicketsBody() {
  const { t, locale } = useLocale();
  const router = useRouter();
  const params = useSearchParams();
  const ticketId = params.get("ticket");
  const statusParam = params.get("status");
  const filter: AdminTicketFilter = isFilter(statusParam) ? statusParam : "open";
  const [tickets, setTickets] = useState<SupportTicket[]>([]);
  const [state, setState] = useState<"loading" | "ready" | "error">("loading");

  const load = useCallback(async () => {
    try {
      const response = await fetchAdminTickets(filter);
      setTickets(Array.isArray(response.tickets) ? response.tickets : []);
      setState("ready");
    } catch {
      setState("error");
    }
  }, [filter]);

  useEffect(() => {
    let active = true;
    fetchAdminTickets(filter)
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
  }, [filter]);

  const href = (next: { status?: AdminTicketFilter; ticket?: string | null }) => {
    const query = new URLSearchParams();
    const status = next.status ?? filter;
    if (status !== "open") query.set("status", status);
    const ticket = next.ticket === undefined ? ticketId : next.ticket;
    if (ticket) query.set("ticket", ticket);
    const qs = query.toString();
    return `/dashboard/admin/tickets${qs ? `?${qs}` : ""}`;
  };

  return (
    <div className="space-y-4">
      <header className="flex flex-wrap items-start justify-between gap-3">
        <div className="space-y-1">
          <h1 className="flex items-center gap-2 text-xl font-semibold">
            <LifeBuoy className="h-5 w-5 text-accent-cyan" aria-hidden />
            {t("dash.tickets.admin_title")}
          </h1>
          <p className="max-w-2xl text-sm text-text-secondary">{t("dash.tickets.admin_subtitle")}</p>
        </div>
        <button
          type="button"
          onClick={() => void load()}
          className="inline-flex items-center gap-2 rounded-lg border border-border px-3 py-1.5 text-sm text-text-secondary hover:bg-surface-hover"
        >
          <RefreshCw className="h-4 w-4" aria-hidden />
          {t("dash.tickets.retry")}
        </button>
      </header>

      <nav className="flex gap-1 rounded-lg bg-surface p-1" aria-label={t("dash.tickets.admin_title")}>
        {FILTERS.map((option) => (
          <button
            key={option.value}
            type="button"
            aria-pressed={filter === option.value}
            onClick={() => router.replace(href({ status: option.value, ticket: null }))}
            className={cn(
              "rounded-md px-3 py-1.5 text-sm font-medium transition-colors",
              filter === option.value ? "bg-card text-text-primary shadow-sm" : "text-text-muted hover:text-text-primary",
            )}
          >
            {t(option.labelKey)}
          </button>
        ))}
      </nav>

      <div className="grid gap-4 lg:grid-cols-[minmax(0,22rem)_minmax(0,1fr)]">
        <section aria-label={t("dash.tickets.admin_title")}>
          {state === "loading" ? (
            <p role="status" className="flex items-center gap-2 text-sm text-text-secondary">
              <Loader2 className="h-4 w-4 animate-spin" aria-hidden /> {t("dash.tickets.loading")}
            </p>
          ) : state === "error" ? (
            <p role="alert" className="text-sm text-accent-red">{t("dash.tickets.load_error")}</p>
          ) : tickets.length === 0 ? (
            <p className="rounded-xl border border-dashed border-border p-6 text-center text-sm text-text-secondary">
              {t("dash.tickets.admin_empty")}
            </p>
          ) : (
            <ul className="divide-y divide-border overflow-hidden rounded-xl border border-border bg-surface">
              {tickets.map((ticket) => (
                <li key={ticket.ticket_id}>
                  <Link
                    href={href({ ticket: ticket.ticket_id })}
                    aria-current={ticket.ticket_id === ticketId ? "true" : undefined}
                    className={cn(
                      "block space-y-1 p-3 transition-colors hover:bg-surface-hover",
                      ticket.ticket_id === ticketId && "bg-accent-cyan/5",
                    )}
                  >
                    <div className="flex flex-wrap items-center gap-2 text-xs text-text-muted">
                      <span className="font-mono">{t("dash.tickets.number", { number: ticket.number })}</span>
                      <TicketStatusBadge status={ticket.status} />
                      <span>{t(`faq.ticket_cat_${ticket.category}`)}</span>
                    </div>
                    <p className="truncate text-sm font-medium">{ticket.subject}</p>
                    <p className="truncate text-xs text-text-muted">
                      {ticket.email ? `${ticket.email} · ` : ""}
                      {formatTicketTime(ticket.updated_at, locale)}
                    </p>
                  </Link>
                </li>
              ))}
            </ul>
          )}
        </section>
        <section className="min-w-0 rounded-xl border border-border bg-card p-4">
          {ticketId ? (
            <AdminThread key={ticketId} ticketId={ticketId} onChanged={() => void load()} />
          ) : (
            <p className="text-sm text-text-secondary">{t("dash.tickets.admin_pick")}</p>
          )}
        </section>
      </div>
    </div>
  );
}

export default function AdminTicketsPage() {
  return (
    <Suspense fallback={null}>
      <AdminTicketsBody />
    </Suspense>
  );
}
