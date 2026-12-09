/**
 * Shared pieces for the direct-message tests: an English `t` read from the
 * real dictionary (so a missing key shows up as the key), a plain `next/link`,
 * and conversation and message rows shaped like `/api/messages/*` answers.
 */
import type { ReactNode } from "react";
import { ApiError } from "@/lib/api";
import type { ConversationSummary, DirectMessage, MessagePeer } from "@/lib/messages-api";

export async function localeModule() {
  const en = (await import("@/lib/i18n/en")).default as Record<string, string>;
  const t = (key: string, vars: Record<string, string | number> = {}) =>
    (en[key] ?? key).replace(/\{(\w+)\}/g, (whole, name: string) => (name in vars ? String(vars[name]) : whole));
  return { useLocale: () => ({ t, locale: "en" }) };
}

export function linkModule() {
  return {
    default: ({ href, children, ...rest }: { href: string; children: ReactNode }) => (
      <a href={href} {...rest}>
        {children}
      </a>
    ),
  };
}

export function peer(over: Partial<MessagePeer> = {}): MessagePeer {
  return {
    handle: "kestrel",
    display_name: "Kestrel",
    avatar_url: null,
    public_profile: true,
    presence: { state: "online", last_seen_at: null },
    ...over,
  };
}

export function conversation(over: Partial<ConversationSummary> = {}): ConversationSummary {
  return {
    conversation_id: "c-1",
    peer: peer(),
    last_message: { message_id: 5, from_me: false, preview: "Any downtime this week?", created_at: new Date().toISOString() },
    unread_count: 0,
    last_read_message_id: 5,
    archived: false,
    blocked_by_me: false,
    ...over,
  };
}

export function message(id: number, body: string, fromMe = false): DirectMessage {
  return { message_id: id, from_me: fromMe, body, created_at: new Date(Date.now() - 60_000).toISOString() };
}

/** A refusal as `apiFetch` throws it for `{ok:false, error:{code, ...}}`. */
export function refusal(status: number, code: string, extra: Record<string, unknown> = {}): ApiError {
  return new ApiError(status, code, { ok: false, error: { code, message: code, ...extra } });
}

/** A promise the test settles by hand. */
export function deferred<T>() {
  let resolve!: (value: T) => void;
  let reject!: (reason: unknown) => void;
  const promise = new Promise<T>((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}
