import type { ReactNode } from "react";
import { MessagesShell } from "@/features/messages/MessagesShell";

export default function MessagesLayout({ children }: { children: ReactNode }) {
  return <MessagesShell>{children}</MessagesShell>;
}
