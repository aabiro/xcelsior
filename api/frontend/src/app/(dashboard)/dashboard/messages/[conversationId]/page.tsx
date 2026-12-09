"use client";

import { use } from "react";
import { Thread } from "@/features/messages/Thread";

export default function ConversationPage({ params }: { params: Promise<{ conversationId: string }> }) {
  const { conversationId } = use(params);
  return <Thread key={conversationId} conversationId={conversationId} />;
}
