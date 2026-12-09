"use client";

import Link from "next/link";
import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState, type FormEvent, type KeyboardEvent } from "react";
import {
  AlertCircle,
  Archive,
  ArchiveRestore,
  ArrowLeft,
  Ban,
  Loader2,
  MoreVertical,
  RotateCw,
  Send,
  UserRound,
} from "lucide-react";
import { toast } from "sonner";
import { Button } from "@/components/ui/button";
import { ConfirmDialog } from "@/components/ui/confirm-dialog";
import { TextArea } from "@/components/ui/input";
import { ApiError } from "@/lib/api";
import { useBreadcrumbLabel } from "@/lib/breadcrumb-labels";
import { useLocale } from "@/lib/locale";
import {
  messagesApi,
  messagingErrorCode,
  messagingErrorMax,
  type ConversationSummary,
  type DirectMessage,
} from "@/lib/messages-api";
import { cn } from "@/lib/utils";
import { useInboxSync } from "@/features/messages/inbox-sync";
import { useMessageEvents } from "@/features/messages/live";
import { PeerAvatar } from "@/features/messages/PeerAvatar";
import { presenceText, stampText, useNow } from "@/features/messages/time";
import { refreshUnread } from "@/features/messages/unread";
import { numberLocale } from "@/features/profile/format";

type T = (key: string, vars?: Record<string, string | number>) => string;
type Status = "loading" | "ready" | "not_found" | "error";

/** A message on its way: shown at once, replaced by the server's copy when it lands. */
interface Pending {
  key: string;
  body: string;
  state: "sending" | "failed";
  error: string | null;
  /** Sending it again cannot help (blocked, too long). */
  final: boolean;
}

/** Messages from both lists, once each, oldest first. */
export function mergeMessages(a: DirectMessage[], b: DirectMessage[]): DirectMessage[] {
  const byId = new Map<number, DirectMessage>();
  for (const m of a) byId.set(m.message_id, m);
  for (const m of b) byId.set(m.message_id, m);
  return Array.from(byId.values()).sort((x, y) => x.message_id - y.message_id);
}

/** What to tell the sender when a message did not go. */
export function sendErrorText(t: T, err: unknown, locale: string): string {
  switch (messagingErrorCode(err)) {
    case "cannot_message":
      return t("dash.messages.cannot_message");
    case "body_length": {
      const max = messagingErrorMax(err);
      return max
        ? t("dash.messages.too_long", { max: max.toLocaleString(numberLocale(locale)) })
        : t("dash.messages.too_long_plain");
    }
    case "rate_limited":
      return t("dash.messages.rate_limited");
    case "username_required":
      return t("dash.messages.username_required");
    default:
      return t("dash.messages.send_failed");
  }
}

const GROUP_GAP_MS = 5 * 60_000;
const NEAR_BOTTOM_PX = 80;

/** One conversation: its messages, older ones on scroll up, and the reply box. */
export function Thread({ conversationId }: { conversationId: string }) {
  const { t, locale } = useLocale();
  const inbox = useInboxSync();
  const now = useNow();

  const [conversation, setConversation] = useState<ConversationSummary | null>(null);
  const [items, setItems] = useState<DirectMessage[]>([]);
  const [nextBefore, setNextBefore] = useState<string | null>(null);
  const [status, setStatus] = useState<Status>("loading");
  const [older, setOlder] = useState<"idle" | "loading" | "error">("idle");
  const [pending, setPending] = useState<Pending[]>([]);
  const [draft, setDraft] = useState("");
  const [cannotMessage, setCannotMessage] = useState(false);
  const [needsHandle, setNeedsHandle] = useState(false);
  const [menuOpen, setMenuOpen] = useState(false);
  const [confirm, setConfirm] = useState<"block" | "unblock" | null>(null);
  const [bottomVisible, setBottomVisible] = useState(true);
  const [pageVisible, setPageVisible] = useState(true);

  const scrollRef = useRef<HTMLDivElement>(null);
  const topRef = useRef<HTMLDivElement>(null);
  const bottomRef = useRef<HTMLDivElement>(null);
  const menuRef = useRef<HTMLDivElement>(null);
  const restoreRef = useRef<{ height: number; top: number } | null>(null);
  const stickRef = useRef(true);
  const readRef = useRef(0);
  const seqRef = useRef(0);
  const inboxRef = useRef(inbox);
  useEffect(() => {
    inboxRef.current = inbox;
  });

  useBreadcrumbLabel(`/dashboard/messages/${conversationId}`, conversation?.peer.display_name);

  // ── loading ─────────────────────────────────────────────────────────────
  const load = useCallback(async () => {
    setStatus("loading");
    try {
      const page = await messagesApi.messages(conversationId);
      setConversation(page.conversation);
      setItems(page.items);
      setNextBefore(page.next_before);
      stickRef.current = true;
      setStatus("ready");
    } catch (err) {
      setStatus(err instanceof ApiError && err.status === 404 ? "not_found" : "error");
    }
  }, [conversationId]);

  useEffect(() => {
    void load();
  }, [load]);

  // Whatever this thread learns about its conversation, the list beside it shows too.
  useEffect(() => {
    if (conversation) inboxRef.current.upsert(conversation);
  }, [conversation]);

  const refreshLatest = useCallback(async () => {
    try {
      const page = await messagesApi.messages(conversationId);
      setConversation(page.conversation);
      setItems((old) => mergeMessages(old, page.items));
    } catch {
      // the next event, or opening the conversation again, catches up
    }
  }, [conversationId]);

  useMessageEvents((_type, data) => {
    if (data.conversation_id === conversationId && status === "ready") void refreshLatest();
  });

  const loadOlder = useCallback(async () => {
    if (!nextBefore || older === "loading") return;
    setOlder("loading");
    try {
      const page = await messagesApi.messages(conversationId, nextBefore);
      const el = scrollRef.current;
      if (el) restoreRef.current = { height: el.scrollHeight, top: el.scrollTop };
      setItems((old) => mergeMessages(page.items, old));
      setNextBefore(page.next_before);
      setOlder("idle");
    } catch {
      setOlder("error");
    }
  }, [conversationId, nextBefore, older]);

  const loadOlderRef = useRef(loadOlder);
  useEffect(() => {
    loadOlderRef.current = loadOlder;
  });

  // Scrolling up to the top sentinel loads the page before it.
  useEffect(() => {
    const root = scrollRef.current;
    const target = topRef.current;
    if (status !== "ready" || !nextBefore || !root || !target || typeof IntersectionObserver === "undefined") return;
    const io = new IntersectionObserver(
      (entries) => {
        if (entries.some((e) => e.isIntersecting)) void loadOlderRef.current();
      },
      { root, rootMargin: "160px 0px 0px 0px" },
    );
    io.observe(target);
    return () => io.disconnect();
  }, [status, nextBefore]);

  // Keep the reader's place when older messages arrive above it, and follow
  // the newest message while they are at the bottom.
  useLayoutEffect(() => {
    const el = scrollRef.current;
    if (!el) return;
    const restore = restoreRef.current;
    if (restore) {
      restoreRef.current = null;
      el.scrollTop = el.scrollHeight - restore.height + restore.top;
      return;
    }
    if (stickRef.current) el.scrollTop = el.scrollHeight;
  }, [items, pending, status]);

  const onScroll = () => {
    const el = scrollRef.current;
    if (el) stickRef.current = el.scrollHeight - el.scrollTop - el.clientHeight < NEAR_BOTTOM_PX;
  };

  // ── read marker ─────────────────────────────────────────────────────────
  useEffect(() => {
    const root = scrollRef.current;
    const target = bottomRef.current;
    if (status !== "ready" || !root || !target || typeof IntersectionObserver === "undefined") return;
    const io = new IntersectionObserver((entries) => setBottomVisible(entries.some((e) => e.isIntersecting)), {
      root,
    });
    io.observe(target);
    return () => io.disconnect();
  }, [status]);

  useEffect(() => {
    const update = () => setPageVisible(document.visibilityState !== "hidden");
    update();
    document.addEventListener("visibilitychange", update);
    return () => document.removeEventListener("visibilitychange", update);
  }, []);

  const newestFromPeer = useMemo(() => {
    for (let i = items.length - 1; i >= 0; i--) if (!items[i].from_me) return items[i].message_id;
    return 0;
  }, [items]);

  useEffect(() => {
    if (status !== "ready" || !conversation || !bottomVisible || !pageVisible) return;
    if (newestFromPeer <= conversation.last_read_message_id || newestFromPeer <= readRef.current) return;
    readRef.current = newestFromPeer;
    messagesApi
      .markRead(conversationId, newestFromPeer)
      .then((marker) => {
        setConversation((c) =>
          c
            ? {
                ...c,
                last_read_message_id: Math.max(c.last_read_message_id, marker.last_read_message_id),
                unread_count: marker.unread_count,
              }
            : c,
        );
        void refreshUnread();
      })
      .catch(() => {
        readRef.current = 0;
      });
  }, [status, conversation, bottomVisible, pageVisible, newestFromPeer, conversationId]);

  // ── sending ─────────────────────────────────────────────────────────────
  const deliver = useCallback(
    async (key: string, body: string) => {
      setPending((list) => list.map((p) => (p.key === key ? { ...p, state: "sending", error: null } : p)));
      try {
        const sent = await messagesApi.send(conversationId, body);
        setPending((list) => list.filter((p) => p.key !== key));
        setItems((old) => mergeMessages(old, [sent.message]));
        setConversation((c) =>
          c
            ? {
                ...c,
                archived: false,
                unread_count: 0,
                last_read_message_id: Math.max(c.last_read_message_id, sent.message.message_id),
              }
            : c,
        );
        inboxRef.current.refresh();
        void refreshUnread();
      } catch (err) {
        const code = messagingErrorCode(err);
        if (code === "cannot_message") setCannotMessage(true);
        if (code === "username_required") setNeedsHandle(true);
        const final = code === "cannot_message" || code === "body_length" || code === "username_required";
        setPending((list) =>
          list.map((p) =>
            p.key === key ? { ...p, state: "failed", error: sendErrorText(t, err, locale), final } : p,
          ),
        );
      }
    },
    [conversationId, t, locale],
  );

  const submit = (e?: FormEvent) => {
    e?.preventDefault();
    const body = draft.trim();
    if (!body) return;
    seqRef.current += 1;
    const key = `pending-${seqRef.current}`;
    setPending((list) => [...list, { key, body, state: "sending", error: null, final: false }]);
    setDraft("");
    stickRef.current = true;
    void deliver(key, body);
  };

  const onKeyDown = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
      e.preventDefault();
      submit();
    }
  };

  const editPending = (p: Pending) => {
    setPending((list) => list.filter((x) => x.key !== p.key));
    setDraft((d) => (d.trim() ? `${p.body}\n${d}` : p.body));
    document.getElementById(`reply-${conversationId}`)?.focus();
  };

  // ── menu actions ────────────────────────────────────────────────────────
  useEffect(() => {
    if (!menuOpen) return;
    const onDown = (e: MouseEvent) => {
      if (menuRef.current && !menuRef.current.contains(e.target as Node)) setMenuOpen(false);
    };
    const onKey = (e: globalThis.KeyboardEvent) => {
      if (e.key === "Escape") setMenuOpen(false);
    };
    document.addEventListener("mousedown", onDown);
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("mousedown", onDown);
      document.removeEventListener("keydown", onKey);
    };
  }, [menuOpen]);

  const toggleArchive = async () => {
    setMenuOpen(false);
    if (!conversation) return;
    const archive = !conversation.archived;
    try {
      const r = archive ? await messagesApi.archive(conversationId) : await messagesApi.unarchive(conversationId);
      setConversation((c) => (c ? { ...c, archived: r.archived } : c));
      toast.success(t(archive ? "dash.messages.archived_toast" : "dash.messages.unarchived_toast"));
      void refreshUnread();
    } catch {
      toast.error(t("dash.messages.action_failed"));
    }
  };

  const applyBlock = async () => {
    const which = confirm;
    setConfirm(null);
    if (!conversation || !which) return;
    const handle = conversation.peer.handle;
    try {
      if (which === "block") await messagesApi.block(handle);
      else await messagesApi.unblock(handle);
      setConversation((c) => (c ? { ...c, blocked_by_me: which === "block" } : c));
      if (which === "unblock") setCannotMessage(false);
      toast.success(t(which === "block" ? "dash.messages.blocked_toast" : "dash.messages.unblocked_toast", { handle }));
    } catch {
      toast.error(t("dash.messages.action_failed"));
    }
  };

  // ── render ──────────────────────────────────────────────────────────────
  if (status === "loading") {
    return (
      <div role="status" className="flex h-full items-center justify-center">
        <Loader2 className="h-6 w-6 animate-spin text-text-muted" aria-hidden="true" />
        <span className="sr-only">{t("dash.messages.loading")}</span>
      </div>
    );
  }

  if (status !== "ready" || !conversation) {
    const missing = status === "not_found";
    return (
      <div className="flex h-full flex-col items-center justify-center gap-3 px-6 text-center">
        <AlertCircle className={cn("h-6 w-6", missing ? "text-text-muted" : "text-accent-red")} aria-hidden="true" />
        <p className="text-base font-semibold text-text-primary">
          {t(missing ? "dash.messages.not_found_title" : "dash.messages.thread_error")}
        </p>
        {missing && <p className="max-w-xs text-sm text-text-muted">{t("dash.messages.not_found_body")}</p>}
        <div className="flex gap-2">
          {!missing && (
            <Button variant="outline" size="sm" onClick={() => void load()}>
              <RotateCw className="h-4 w-4" aria-hidden="true" />
              {t("dash.messages.retry")}
            </Button>
          )}
          <Link
            href="/dashboard/messages"
            className="inline-flex h-8 items-center gap-2 rounded-lg px-3 text-sm text-text-secondary hover:bg-navy-light hover:text-text-primary"
          >
            <ArrowLeft className="h-4 w-4" aria-hidden="true" />
            {t("dash.messages.back")}
          </Link>
        </div>
      </div>
    );
  }

  const peer = conversation.peer;
  const presence = presenceText(t, peer.presence, now);
  const blocked = conversation.blocked_by_me;
  const profileHref = `/@${peer.handle}`;

  return (
    <div className="flex h-full min-h-0 flex-col">
      <header className="flex items-center gap-3 border-b border-border px-3 py-3 sm:px-4">
        <Link
          href="/dashboard/messages"
          aria-label={t("dash.messages.back")}
          className="inline-flex h-9 w-9 shrink-0 items-center justify-center rounded-lg text-text-secondary hover:bg-navy-light hover:text-text-primary md:hidden"
        >
          <ArrowLeft className="h-5 w-5" aria-hidden="true" />
        </Link>
        <PeerAvatar peer={peer} size="sm" />
        <div className="min-w-0 flex-1">
          <div className="flex items-center gap-2">
            <h2 className="truncate text-base font-semibold text-text-primary">
              {peer.public_profile ? (
                <Link href={profileHref} className="hover:underline">
                  {peer.display_name}
                </Link>
              ) : (
                peer.display_name
              )}
            </h2>
            {conversation.archived && (
              <span className="shrink-0 rounded-full border border-border px-1.5 text-[10px] font-medium uppercase tracking-wide text-text-muted">
                {t("dash.messages.archived_label")}
              </span>
            )}
          </div>
          <p className="truncate text-xs text-text-muted">
            @{peer.handle}
            {presence && (
              <>
                {" · "}
                <span className={cn(peer.presence.state === "online" && "text-emerald")}>{presence}</span>
              </>
            )}
          </p>
        </div>
        <div ref={menuRef} className="relative">
          <Button
            variant="ghost"
            size="icon"
            aria-label={t("dash.messages.menu")}
            aria-haspopup="menu"
            aria-expanded={menuOpen}
            onClick={() => setMenuOpen((o) => !o)}
          >
            <MoreVertical className="h-5 w-5" aria-hidden="true" />
          </Button>
          {menuOpen && (
            <div
              role="menu"
              className="absolute right-0 top-full z-20 mt-1 w-60 overflow-hidden rounded-lg border border-border bg-surface py-1 shadow-xl"
            >
              {peer.public_profile && (
                <Link
                  role="menuitem"
                  href={profileHref}
                  className="flex w-full items-center gap-2 px-3 py-2 text-sm text-text-primary hover:bg-navy-light"
                  onClick={() => setMenuOpen(false)}
                >
                  <UserRound className="h-4 w-4" aria-hidden="true" />
                  {t("dash.messages.view_profile")}
                </Link>
              )}
              <button
                type="button"
                role="menuitem"
                onClick={() => void toggleArchive()}
                className="flex w-full items-center gap-2 px-3 py-2 text-left text-sm text-text-primary hover:bg-navy-light"
              >
                {conversation.archived ? (
                  <ArchiveRestore className="h-4 w-4" aria-hidden="true" />
                ) : (
                  <Archive className="h-4 w-4" aria-hidden="true" />
                )}
                {t(conversation.archived ? "dash.messages.unarchive" : "dash.messages.archive")}
              </button>
              <button
                type="button"
                role="menuitem"
                onClick={() => {
                  setMenuOpen(false);
                  setConfirm(blocked ? "unblock" : "block");
                }}
                className={cn(
                  "flex w-full items-center gap-2 px-3 py-2 text-left text-sm hover:bg-navy-light",
                  blocked ? "text-text-primary" : "text-accent-red",
                )}
              >
                <Ban className="h-4 w-4" aria-hidden="true" />
                {t(blocked ? "dash.messages.unblock" : "dash.messages.block", { handle: peer.handle })}
              </button>
            </div>
          )}
        </div>
      </header>

      <div
        ref={scrollRef}
        onScroll={onScroll}
        role="log"
        aria-label={peer.display_name}
        className="min-h-0 flex-1 overflow-y-auto px-3 py-4 sm:px-5"
      >
        {nextBefore ? (
          <div ref={topRef} className="flex justify-center pb-3">
            <Button
              variant="ghost"
              size="sm"
              onClick={() => void loadOlder()}
              disabled={older === "loading"}
              aria-busy={older === "loading"}
            >
              {older === "loading" && <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />}
              {t(
                older === "loading"
                  ? "dash.messages.older_loading"
                  : older === "error"
                    ? "dash.messages.older_error"
                    : "dash.messages.older",
              )}
            </Button>
          </div>
        ) : (
          <p className="pb-4 text-center text-xs text-text-muted">
            {t("dash.messages.start", { name: peer.display_name })}
          </p>
        )}

        <ol className="flex flex-col gap-1">
          {items.map((m, i) => {
            const next = items[i + 1];
            const endOfRun =
              !next ||
              next.from_me !== m.from_me ||
              Date.parse(next.created_at) - Date.parse(m.created_at) > GROUP_GAP_MS;
            return (
              <li key={m.message_id} className={cn("flex flex-col", m.from_me ? "items-end" : "items-start", endOfRun && "mb-2")}>
                <Bubble mine={m.from_me}>{m.body}</Bubble>
                {endOfRun && (
                  <time dateTime={m.created_at} className="mt-1 px-1 text-[11px] text-text-muted">
                    {stampText(m.created_at, locale, now)}
                  </time>
                )}
              </li>
            );
          })}
          {pending.map((p) => (
            <li key={p.key} className="mb-2 flex flex-col items-end" data-pending={p.state}>
              <Bubble mine faded={p.state === "sending"} failed={p.state === "failed"}>
                {p.body}
              </Bubble>
              {p.state === "sending" ? (
                <span className="mt-1 px-1 text-[11px] text-text-muted">{t("dash.messages.sending")}</span>
              ) : (
                <span className="mt-1 flex flex-wrap items-center justify-end gap-x-2 px-1 text-[11px]">
                  <span className="inline-flex items-center gap-1 text-accent-red">
                    <AlertCircle className="h-3 w-3" aria-hidden="true" />
                    {t("dash.messages.failed")} {p.error}
                  </span>
                  {!p.final && (
                    <button
                      type="button"
                      onClick={() => void deliver(p.key, p.body)}
                      className="font-medium text-accent-cyan hover:underline"
                    >
                      {t("dash.messages.retry_send")}
                    </button>
                  )}
                  <button
                    type="button"
                    onClick={() => editPending(p)}
                    className="font-medium text-text-secondary hover:underline"
                  >
                    {t("dash.messages.edit")}
                  </button>
                </span>
              )}
            </li>
          ))}
        </ol>
        <div ref={bottomRef} aria-hidden="true" className="h-px" />
      </div>

      <div className="border-t border-border p-3 sm:px-4">
        {blocked ? (
          <div className="flex flex-wrap items-center justify-between gap-3 text-sm text-text-secondary">
            <span>{t("dash.messages.blocked_notice", { handle: peer.handle })}</span>
            <Button variant="outline" size="sm" onClick={() => setConfirm("unblock")}>
              {t("dash.messages.unblock_confirm")}
            </Button>
          </div>
        ) : cannotMessage ? (
          <p className="text-sm text-text-secondary">{t("dash.messages.cannot_message")}</p>
        ) : needsHandle ? (
          <div className="flex flex-wrap items-center justify-between gap-3 text-sm text-text-secondary">
            <span>{t("dash.messages.username_required")}</span>
            <Link href="/dashboard/settings#profile" className="font-medium text-accent-cyan hover:underline">
              {t("dash.messages.claim_link")}
            </Link>
          </div>
        ) : (
          <form onSubmit={submit} className="flex items-end gap-2">
            <label htmlFor={`reply-${conversationId}`} className="sr-only">
              {t("dash.messages.composer_label", { name: peer.display_name })}
            </label>
            <TextArea
              id={`reply-${conversationId}`}
              rows={1}
              value={draft}
              onChange={(e) => setDraft(e.target.value)}
              onKeyDown={onKeyDown}
              placeholder={t("dash.messages.composer_placeholder")}
              aria-describedby={`reply-hint-${conversationId}`}
              className="max-h-40 min-h-10 resize-none"
            />
            <Button type="submit" size="icon" disabled={!draft.trim()} aria-label={t("dash.messages.send")}>
              <Send className="h-4 w-4" aria-hidden="true" />
            </Button>
            <span id={`reply-hint-${conversationId}`} className="sr-only">
              {t("dash.messages.enter_hint")}
            </span>
          </form>
        )}
      </div>

      <ConfirmDialog
        open={confirm !== null}
        title={t(confirm === "unblock" ? "dash.messages.unblock_title" : "dash.messages.block_title", {
          handle: peer.handle,
        })}
        description={t(confirm === "unblock" ? "dash.messages.unblock_body" : "dash.messages.block_body")}
        confirmLabel={t(confirm === "unblock" ? "dash.messages.unblock_confirm" : "dash.messages.block_confirm")}
        cancelLabel={t("dash.messages.cancel")}
        variant={confirm === "unblock" ? "default" : "danger"}
        onConfirm={() => void applyBlock()}
        onCancel={() => setConfirm(null)}
      />
    </div>
  );
}

function Bubble({
  mine,
  faded = false,
  failed = false,
  children,
}: {
  mine: boolean;
  faded?: boolean;
  failed?: boolean;
  children: string;
}) {
  return (
    <div
      className={cn(
        "max-w-[85%] whitespace-pre-wrap break-words rounded-2xl px-3.5 py-2 text-sm leading-relaxed sm:max-w-[70%]",
        mine ? "rounded-br-md bg-accent-violet text-white" : "rounded-bl-md bg-navy-lighter text-text-primary",
        faded && "opacity-70",
        failed && "ring-2 ring-accent-red/60",
      )}
    >
      {children}
    </div>
  );
}
