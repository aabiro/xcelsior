"use client";

import { useMemo, type ReactNode } from "react";
import { MessageSquare } from "lucide-react";
import { usePathname } from "next/navigation";
import { useLocale } from "@/lib/locale";
import { cn } from "@/lib/utils";
import { Inbox } from "@/features/messages/Inbox";
import { InboxSyncContext } from "@/features/messages/inbox-sync";
import { useInbox } from "@/features/messages/use-inbox";

const BASE = "/dashboard/messages";

/** The open conversation's id, from `/dashboard/messages/{id}`. */
export function selectedConversation(pathname: string | null): string | null {
  if (!pathname?.startsWith(`${BASE}/`)) return null;
  const id = pathname.slice(BASE.length + 1).split("/")[0];
  return id ? decodeURIComponent(id) : null;
}

/**
 * `/dashboard/messages`: the list beside the open conversation. On a phone the
 * two are separate views, the list at `/dashboard/messages` and the thread at
 * its own address with a way back. The list lives in the layout, so opening
 * another conversation keeps it where it was.
 */
export function MessagesShell({ children }: { children: ReactNode }) {
  const { t } = useLocale();
  const selectedId = selectedConversation(usePathname());
  const inbox = useInbox();
  const { upsert, refresh } = inbox;
  const sync = useMemo(() => ({ upsert, refresh }), [upsert, refresh]);

  return (
    <InboxSyncContext.Provider value={sync}>
      <div className="flex h-[calc(100dvh-8rem)] min-h-[26rem] overflow-hidden rounded-xl border border-border bg-surface">
        <aside
          aria-label={t("dash.messages.tabs_label")}
          className={cn(
            "min-h-0 w-full flex-col md:flex md:w-80 md:shrink-0 md:border-r md:border-border lg:w-96",
            selectedId ? "hidden" : "flex",
          )}
        >
          <Inbox state={inbox} selectedId={selectedId} />
        </aside>
        <section className={cn("min-h-0 min-w-0 flex-1 flex-col", selectedId ? "flex" : "hidden md:flex")}>
          {children}
        </section>
      </div>
    </InboxSyncContext.Provider>
  );
}

/** The right-hand pane before a conversation is chosen (wide screens only). */
export function ChooseConversation() {
  const { t } = useLocale();
  return (
    <div className="flex h-full flex-col items-center justify-center gap-3 px-6 text-center">
      <span className="flex h-12 w-12 items-center justify-center rounded-full bg-accent-cyan/10">
        <MessageSquare className="h-6 w-6 text-accent-cyan" aria-hidden="true" />
      </span>
      <p className="text-base font-semibold text-text-primary">{t("dash.messages.select_title")}</p>
      <p className="max-w-xs text-sm text-text-muted">{t("dash.messages.select_body")}</p>
    </div>
  );
}
