"use client";

import Link from "next/link";
import { AlertCircle, Archive, Inbox as InboxIcon, Loader2, RotateCw } from "lucide-react";
import { Button } from "@/components/ui/button";
import { useLocale } from "@/lib/locale";
import { cn } from "@/lib/utils";
import type { ConversationSummary } from "@/lib/messages-api";
import { PeerAvatar } from "@/features/messages/PeerAvatar";
import { agoText, useNow } from "@/features/messages/time";
import type { InboxState, InboxTab } from "@/features/messages/use-inbox";

const TABS: InboxTab[] = ["inbox", "archived"];

/** The conversation list: Inbox and Archived tabs, newest conversation first. */
export function Inbox({ state, selectedId }: { state: InboxState; selectedId: string | null }) {
  const { t } = useLocale();
  const now = useNow();

  return (
    <div className="flex h-full min-h-0 flex-col">
      <div className="border-b border-border px-4 pb-3 pt-4">
        <h1 className="text-xl font-bold text-text-primary">{t("dash.messages.title")}</h1>
        <div
          role="tablist"
          aria-label={t("dash.messages.tabs_label")}
          className="mt-3 inline-flex rounded-lg border border-border bg-navy-light p-1 text-sm"
        >
          {TABS.map((tab) => (
            <button
              key={tab}
              type="button"
              role="tab"
              id={`messages-tab-${tab}`}
              aria-selected={state.tab === tab}
              aria-controls="messages-tabpanel"
              onClick={() => state.setTab(tab)}
              className={cn(
                "rounded-md px-3 py-1.5 font-medium transition-colors",
                state.tab === tab
                  ? "bg-surface text-text-primary shadow-sm"
                  : "text-text-muted hover:text-text-primary",
              )}
            >
              {t(tab === "inbox" ? "dash.messages.tab_inbox" : "dash.messages.tab_archived")}
            </button>
          ))}
        </div>
      </div>

      <div
        id="messages-tabpanel"
        role="tabpanel"
        aria-labelledby={`messages-tab-${state.tab}`}
        aria-busy={state.status === "loading"}
        className="min-h-0 flex-1 overflow-y-auto"
      >
        {state.status === "loading" ? (
          <InboxSkeleton label={t("dash.messages.loading")} />
        ) : state.status === "error" ? (
          <div className="flex flex-col items-center gap-3 px-6 py-12 text-center">
            <AlertCircle className="h-6 w-6 text-accent-red" aria-hidden="true" />
            <p className="text-sm text-text-secondary">{t("dash.messages.load_error")}</p>
            <Button variant="outline" size="sm" onClick={state.retry}>
              <RotateCw className="h-4 w-4" aria-hidden="true" />
              {t("dash.messages.retry")}
            </Button>
          </div>
        ) : state.items.length === 0 ? (
          <div className="flex flex-col items-center gap-2 px-6 py-12 text-center">
            {state.tab === "inbox" ? (
              <>
                <InboxIcon className="h-8 w-8 text-text-muted" aria-hidden="true" />
                <p className="text-sm font-semibold text-text-primary">{t("dash.messages.empty_title")}</p>
                <p className="max-w-xs text-sm text-text-muted">{t("dash.messages.empty_body")}</p>
              </>
            ) : (
              <>
                <Archive className="h-8 w-8 text-text-muted" aria-hidden="true" />
                <p className="max-w-xs text-sm text-text-muted">{t("dash.messages.empty_archived")}</p>
              </>
            )}
          </div>
        ) : (
          <>
            <ul className="divide-y divide-border">
              {state.items.map((c) => (
                <li key={c.conversation_id}>
                  <ConversationRow conversation={c} selected={c.conversation_id === selectedId} now={now} />
                </li>
              ))}
            </ul>
            {state.hasMore && (
              <div className="flex flex-col items-center gap-2 px-4 py-4">
                {state.moreFailed && <p className="text-xs text-accent-red">{t("dash.messages.load_error")}</p>}
                <Button variant="outline" size="sm" onClick={() => void state.loadMore()} disabled={state.loadingMore}>
                  {state.loadingMore && <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />}
                  {t("dash.messages.load_more")}
                </Button>
              </div>
            )}
          </>
        )}
      </div>
    </div>
  );
}

function ConversationRow({
  conversation: c,
  selected,
  now,
}: {
  conversation: ConversationSummary;
  selected: boolean;
  now: number;
}) {
  const { t } = useLocale();
  const unread = c.unread_count > 0;
  const last = c.last_message;
  const when = last ? agoText(t, last.created_at, now) : null;
  const preview = last ? (last.from_me ? t("dash.messages.you_prefix", { text: last.preview }) : last.preview) : "";
  return (
    <Link
      href={`/dashboard/messages/${c.conversation_id}`}
      aria-current={selected ? "page" : undefined}
      className={cn(
        "flex items-start gap-3 px-4 py-3 transition-colors hover:bg-navy-light",
        selected && "bg-navy-light",
      )}
    >
      <PeerAvatar peer={c.peer} size="sm" />
      <span className="min-w-0 flex-1">
        <span className="flex items-baseline justify-between gap-2">
          <span className={cn("truncate text-sm text-text-primary", unread ? "font-semibold" : "font-medium")}>
            {c.peer.display_name}
          </span>
          {when && last && (
            <time dateTime={last.created_at} className="shrink-0 text-xs text-text-muted">
              {when}
            </time>
          )}
        </span>
        <span className="mt-0.5 flex items-center gap-2">
          <span className={cn("min-w-0 flex-1 truncate text-sm", unread ? "text-text-primary" : "text-text-muted")}>
            {preview}
          </span>
          {c.blocked_by_me && (
            <span className="shrink-0 rounded-full border border-border px-1.5 text-[10px] font-medium uppercase tracking-wide text-text-muted">
              {t("dash.messages.blocked_badge")}
            </span>
          )}
          {unread && (
            <span className="flex h-5 min-w-5 shrink-0 items-center justify-center rounded-full bg-accent-red px-1.5 text-[11px] font-bold text-white">
              <span aria-hidden="true">{c.unread_count > 99 ? "99+" : c.unread_count}</span>
              <span className="sr-only">{t("dash.messages.unread_count", { count: c.unread_count })}</span>
            </span>
          )}
        </span>
      </span>
    </Link>
  );
}

function InboxSkeleton({ label }: { label: string }) {
  return (
    <div role="status" className="divide-y divide-border">
      <span className="sr-only">{label}</span>
      {[0, 1, 2, 3].map((i) => (
        <div key={i} aria-hidden="true" className="flex items-start gap-3 px-4 py-3">
          <span className="h-9 w-9 shrink-0 animate-pulse rounded-full bg-navy-lighter" />
          <span className="flex-1 space-y-2 pt-1">
            <span className="block h-3 w-1/3 animate-pulse rounded bg-navy-lighter" />
            <span className="block h-3 w-2/3 animate-pulse rounded bg-navy-lighter" />
          </span>
        </div>
      ))}
    </div>
  );
}
