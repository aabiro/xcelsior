/**
 * Direct messages: the shapes `/api/messages/*` returns and the browser calls
 * that read and change them (`api/routes/messages.py`, rules in
 * `core/messages.py`).
 *
 * A conversation is between two people and only they can read it. Message
 * bodies are plain text: render them as text, never as markup. Times are ISO
 * 8601 strings in UTC; message ids grow with time, so they order a thread.
 */
import { ApiError, apiFetch } from "@/lib/api";
import type { Presence } from "@/lib/profile-api";

export interface MessagePeer {
  handle: string;
  /** The profile name for someone with a public profile; their handle otherwise. */
  display_name: string;
  /** Only for someone with a public profile and a photo. */
  avatar_url: string | null;
  /** `/@handle` shows them (a private profile is not found to others). */
  public_profile: boolean;
  presence: Presence;
}

export interface LastMessage {
  message_id: number;
  from_me: boolean;
  /** The start of the message on one line. */
  preview: string;
  created_at: string;
}

export interface ConversationSummary {
  conversation_id: string;
  peer: MessagePeer;
  last_message: LastMessage | null;
  unread_count: number;
  last_read_message_id: number;
  archived: boolean;
  /** You blocked this person. Whether they blocked you is never said. */
  blocked_by_me: boolean;
}

export interface ConversationPage {
  items: ConversationSummary[];
  next_cursor: string | null;
}

export interface DirectMessage {
  message_id: number;
  from_me: boolean;
  body: string;
  created_at: string;
}

export interface MessagePage {
  conversation: ConversationSummary;
  /** Oldest first. */
  items: DirectMessage[];
  /** Pass as `before` for the next older page; null at the start of the conversation. */
  next_before: string | null;
}

export interface UnreadCount {
  messages: number;
  conversations: number;
}

export interface ReadMarker {
  conversation_id: string;
  last_read_message_id: number;
  unread_count: number;
}

export interface BlockedPerson {
  handle: string;
  display_name: string;
  avatar_url: string | null;
  blocked_at: string;
}

/** What `GET /api/stream` sends to the two people in a conversation. */
export const DM_EVENTS = { message: "dm.message", read: "dm.read" } as const;
export type DmEventType = (typeof DM_EVENTS)[keyof typeof DM_EVENTS];

export interface DmMessageEvent {
  conversation_id: string;
  message_id: number;
  sender_id: string;
  preview: string;
  created_at: string;
}

export interface DmReadEvent {
  conversation_id: string;
  last_read_message_id: number;
}

/**
 * Refusals the API names. `cannot_message` is the same whichever of the two
 * blocked the other.
 */
export type MessagingErrorCode =
  | "username_required"
  | "cannot_message"
  | "body_length"
  | "rate_limited"
  | "new_conversation_limit"
  | "not_found"
  | "self";

function errorObject(err: unknown): Record<string, unknown> | null {
  if (!(err instanceof ApiError)) return null;
  const body = err.body as { error?: unknown } | undefined;
  return body && typeof body.error === "object" && body.error ? (body.error as Record<string, unknown>) : null;
}

/** The refusal's code, or null for a network failure or an unnamed error. */
export function messagingErrorCode(err: unknown): string | null {
  const code = errorObject(err)?.code;
  return typeof code === "string" && code !== "http_error" ? code : null;
}

/** The longest message the server accepts, when it refused one as too long. */
export function messagingErrorMax(err: unknown): number | null {
  const max = errorObject(err)?.max;
  return typeof max === "number" ? max : null;
}

const M = "/api/messages";
const c = (id: string) => `${M}/conversations/${encodeURIComponent(id)}`;
const json = (method: string, body?: unknown): RequestInit => ({
  method,
  ...(body === undefined ? {} : { body: JSON.stringify(body) }),
});

export const messagesApi = {
  conversations: (opts: { archived?: boolean; cursor?: string | null } = {}) => {
    const q = new URLSearchParams();
    if (opts.archived) q.set("archived", "1");
    if (opts.cursor) q.set("cursor", opts.cursor);
    const s = q.toString();
    return apiFetch<ConversationPage>(`${M}/conversations${s ? `?${s}` : ""}`);
  },
  open: (handle: string) =>
    apiFetch<{ conversation: ConversationSummary; created: boolean }>(
      `${M}/conversations`,
      json("POST", { handle }),
    ),
  messages: (conversationId: string, before?: string | null) =>
    apiFetch<MessagePage>(
      `${c(conversationId)}/messages${before ? `?before=${encodeURIComponent(before)}` : ""}`,
    ),
  send: (conversationId: string, body: string) =>
    apiFetch<{ message: DirectMessage; conversation_id: string }>(
      `${c(conversationId)}/messages`,
      json("POST", { body }),
    ),
  markRead: (conversationId: string, messageId: number) =>
    apiFetch<ReadMarker>(`${c(conversationId)}/read`, json("POST", { message_id: messageId })),
  archive: (conversationId: string) =>
    apiFetch<{ conversation_id: string; archived: boolean }>(`${c(conversationId)}/archive`, json("PUT")),
  unarchive: (conversationId: string) =>
    apiFetch<{ conversation_id: string; archived: boolean }>(`${c(conversationId)}/archive`, json("DELETE")),
  unreadCount: () => apiFetch<UnreadCount>(`${M}/unread-count`),
  blocks: (cursor?: string | null) =>
    apiFetch<{ items: BlockedPerson[]; next_cursor: string | null }>(
      `${M}/blocks${cursor ? `?cursor=${encodeURIComponent(cursor)}` : ""}`,
    ),
  block: (handle: string) =>
    apiFetch<{ handle: string; blocked: boolean }>(`${M}/blocks/${encodeURIComponent(handle)}`, json("PUT")),
  unblock: (handle: string) =>
    apiFetch<{ handle: string; blocked: boolean }>(`${M}/blocks/${encodeURIComponent(handle)}`, json("DELETE")),
};
