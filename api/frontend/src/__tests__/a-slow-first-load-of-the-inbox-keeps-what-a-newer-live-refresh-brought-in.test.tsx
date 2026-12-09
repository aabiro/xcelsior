// A slow first load of the inbox must not overwrite a newer live refresh that
// landed before it: the answer of the load that started last wins.
import { describe, it, expect, vi, beforeEach } from "vitest";
import { act, render, screen, waitFor } from "@testing-library/react";
import { MessagesShell } from "@/features/messages/MessagesShell";
import { conversation, peer } from "./_messages-fixtures";

vi.mock("@/lib/locale", async () => (await import("./_messages-fixtures")).localeModule());
vi.mock("next/link", async () => (await import("./_messages-fixtures")).linkModule());
vi.mock("next/navigation", () => ({ usePathname: () => "/dashboard/messages" }));

const api = vi.hoisted(() => ({ conversations: vi.fn() }));
vi.mock("@/lib/messages-api", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/lib/messages-api")>()),
  messagesApi: api,
}));

const live = vi.hoisted(() => ({ listener: null as null | ((type: string, data: Record<string, unknown>) => void) }));
vi.mock("@/features/messages/live", () => ({
  useMessageEvents: (fn: (type: string, data: Record<string, unknown>) => void) => {
    live.listener = fn;
  },
  subscribeMessageEvents: () => () => {},
}));

const shell = () =>
  render(
    <MessagesShell>
      <p>pane</p>
    </MessagesShell>,
  );

const old = () => conversation({ conversation_id: "c-1" });
const fresh = () =>
  conversation({
    conversation_id: "c-2",
    peer: peer({ handle: "mira-lab", display_name: "Mira" }),
    last_message: { message_id: 9, from_me: false, preview: "New one", created_at: new Date().toISOString() },
  });

describe("the inbox under a slow first load", () => {
  beforeEach(() => {
    api.conversations.mockReset();
    live.listener = null;
  });

  it("keeps the conversation a live refresh brought in when the first load lands last", async () => {
    let releaseFirst!: (v: unknown) => void;
    // 1st call: the mount's load, slow, answered with the list as it was.
    api.conversations.mockImplementationOnce(() => new Promise((r) => (releaseFirst = r)));
    // 2nd call: the live refresh after a dm.message, answered at once with the new message.
    api.conversations.mockResolvedValueOnce({ items: [fresh(), old()], next_cursor: null });

    shell();
    act(() => live.listener?.("dm.message", { conversation_id: "c-2" }));
    await waitFor(() => expect(api.conversations).toHaveBeenCalledTimes(2), { timeout: 2000 });
    await screen.findByText("Mira");

    // The first, older answer lands last.
    await act(async () => releaseFirst({ items: [old()], next_cursor: null }));

    expect(screen.queryByText("Mira")).not.toBeNull();
  });

  it("keeps the list when the slow first load fails after the live refresh answered", async () => {
    let failFirst!: (e: unknown) => void;
    api.conversations.mockImplementationOnce(() => new Promise((_r, reject) => (failFirst = reject)));
    api.conversations.mockResolvedValueOnce({ items: [fresh(), old()], next_cursor: null });

    shell();
    act(() => live.listener?.("dm.message", { conversation_id: "c-2" }));
    await screen.findByText("Mira", undefined, { timeout: 2000 });

    await act(async () => failFirst(new Error("slow and failed")));

    expect(screen.queryByText("Mira")).not.toBeNull();
  });
});
