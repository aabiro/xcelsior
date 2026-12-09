"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { messagesApi, type ConversationPage, type ConversationSummary } from "@/lib/messages-api";
import { useMessageEvents } from "@/features/messages/live";

export type InboxTab = "inbox" | "archived";
export type InboxStatus = "loading" | "ready" | "error";

interface List {
  items: ConversationSummary[];
  cursor: string | null;
}

const EMPTY: List = { items: [], cursor: null };
const LIVE_DEBOUNCE_MS = 300;

const lastId = (c: ConversationSummary) => c.last_message?.message_id ?? 0;
const newestFirst = (a: ConversationSummary, b: ConversationSummary) => lastId(b) - lastId(a);

/**
 * A fresh first page laid over what is already shown. Pages loaded past the
 * first stay, minus anything the fresh page now holds, so a live update does
 * not throw away what the person scrolled to.
 */
export function mergeFirstPage(old: List, page: ConversationPage): List {
  if (!page.next_cursor || old.items.length <= page.items.length) {
    return { items: page.items, cursor: page.next_cursor };
  }
  const fresh = new Set(page.items.map((c) => c.conversation_id));
  const floor = page.items.length ? lastId(page.items[page.items.length - 1]) : Infinity;
  const rest = old.items.filter((c) => !fresh.has(c.conversation_id) && lastId(c) < floor);
  return { items: [...page.items, ...rest], cursor: rest.length ? old.cursor : page.next_cursor };
}

/**
 * One conversation as an open thread now sees it. It joins the tab it belongs
 * to (archived or not) and leaves the other; a conversation with no message
 * yet is not listed, as the server does not list one. The list's own last
 * message wins when it is newer than the thread's copy.
 */
export function upsertSummary(old: List, summary: ConversationSummary, tab: InboxTab): List {
  const existing = old.items.find((c) => c.conversation_id === summary.conversation_id);
  const others = old.items.filter((c) => c.conversation_id !== summary.conversation_id);
  const belongs = summary.archived === (tab === "archived") && summary.last_message !== null;
  if (!belongs) return existing ? { ...old, items: others } : old;
  const merged =
    existing && lastId(existing) > lastId(summary) ? { ...summary, last_message: existing.last_message } : summary;
  return { ...old, items: [...others, merged].sort(newestFirst) };
}

/** The conversation list: one tab at a time, more on request, kept live. */
export function useInbox() {
  const [tab, setTabState] = useState<InboxTab>("inbox");
  const [list, setList] = useState<List>(EMPTY);
  const [status, setStatus] = useState<InboxStatus>("loading");
  const [loadingMore, setLoadingMore] = useState(false);
  const [moreFailed, setMoreFailed] = useState(false);
  const tabRef = useRef<InboxTab>(tab);
  const generation = useRef(0);
  // Each load is numbered as it starts. An answer is applied only when its
  // load started after the last one applied, so a slow first load that lands
  // after a live refresh cannot put back the list as it was before.
  const started = useRef(0);
  const applied = useRef(0);
  const liveTimer = useRef<ReturnType<typeof setTimeout> | undefined>(undefined);

  const load = useCallback(async (which: InboxTab, quiet: boolean) => {
    const gen = generation.current;
    const seq = ++started.current;
    const current = () => gen === generation.current && seq > applied.current;
    if (!quiet) setStatus("loading");
    try {
      const page = await messagesApi.conversations({ archived: which === "archived" });
      if (!current()) return;
      applied.current = seq;
      setList((old) => (quiet ? mergeFirstPage(old, page) : { items: page.items, cursor: page.next_cursor }));
      setStatus("ready");
    } catch {
      if (!current()) return;
      // a failed quiet refresh keeps the list it has; the next event tries again
      if (!quiet) setStatus("error");
    }
  }, []);

  useEffect(() => {
    void load("inbox", false);
    return () => clearTimeout(liveTimer.current);
  }, [load]);

  const setTab = useCallback(
    (next: InboxTab) => {
      if (next === tabRef.current) return;
      tabRef.current = next;
      generation.current += 1;
      setTabState(next);
      setList(EMPTY);
      setMoreFailed(false);
      void load(next, false);
    },
    [load],
  );

  const retry = useCallback(() => void load(tabRef.current, false), [load]);

  const refresh = useCallback(() => {
    clearTimeout(liveTimer.current);
    liveTimer.current = setTimeout(() => void load(tabRef.current, true), LIVE_DEBOUNCE_MS);
  }, [load]);

  const loadMore = useCallback(async () => {
    const cursor = list.cursor;
    if (!cursor || loadingMore) return;
    const gen = generation.current;
    setLoadingMore(true);
    setMoreFailed(false);
    try {
      const page = await messagesApi.conversations({ archived: tabRef.current === "archived", cursor });
      if (gen !== generation.current) return;
      setList((old) => {
        const seen = new Set(old.items.map((c) => c.conversation_id));
        return { items: [...old.items, ...page.items.filter((c) => !seen.has(c.conversation_id))], cursor: page.next_cursor };
      });
    } catch {
      if (gen === generation.current) setMoreFailed(true);
    } finally {
      setLoadingMore(false);
    }
  }, [list.cursor, loadingMore]);

  const upsert = useCallback((summary: ConversationSummary) => {
    setList((old) => upsertSummary(old, summary, tabRef.current));
  }, []);

  useMessageEvents(() => refresh());

  return {
    tab,
    setTab,
    items: list.items,
    hasMore: list.cursor !== null,
    status,
    retry,
    loadMore,
    loadingMore,
    moreFailed,
    refresh,
    upsert,
  };
}

export type InboxState = ReturnType<typeof useInbox>;
