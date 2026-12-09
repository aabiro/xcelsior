"use client";

import { createContext, useContext } from "react";
import type { ConversationSummary } from "@/lib/messages-api";

/**
 * How an open thread keeps the conversation list beside it current: what it
 * learned about its conversation (read, archived, blocked) goes in at once,
 * and after a send the list reads its first page again for the new preview.
 * Outside the messages layout both do nothing.
 */
export interface InboxSync {
  upsert: (summary: ConversationSummary) => void;
  refresh: () => void;
}

const NOTHING: InboxSync = { upsert: () => {}, refresh: () => {} };

export const InboxSyncContext = createContext<InboxSync>(NOTHING);

export function useInboxSync(): InboxSync {
  return useContext(InboxSyncContext);
}
