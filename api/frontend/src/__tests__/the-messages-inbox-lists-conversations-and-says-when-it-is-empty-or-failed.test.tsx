import { describe, it, expect, vi, beforeEach } from "vitest";
import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { MessagesShell } from "@/features/messages/MessagesShell";
import { conversation, peer } from "./_messages-fixtures";

vi.mock("@/lib/locale", async () => (await import("./_messages-fixtures")).localeModule());
vi.mock("next/link", async () => (await import("./_messages-fixtures")).linkModule());

const navigation = vi.hoisted(() => ({ pathname: "/dashboard/messages" }));
vi.mock("next/navigation", () => ({ usePathname: () => navigation.pathname }));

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

describe("the messages inbox", () => {
  beforeEach(() => {
    api.conversations.mockReset();
    navigation.pathname = "/dashboard/messages";
    live.listener = null;
  });

  it("lists each conversation with its person, the last message and what is unread", async () => {
    api.conversations.mockResolvedValue({
      items: [
        conversation({ conversation_id: "c-2", unread_count: 3 }),
        conversation({
          conversation_id: "c-1",
          peer: peer({ handle: "mira-lab", display_name: "mira-lab", public_profile: false }),
          last_message: { message_id: 2, from_me: true, preview: "Thanks!", created_at: new Date().toISOString() },
        }),
      ],
      next_cursor: null,
    });
    shell();

    const links = await screen.findAllByRole("link");
    expect(links.map((a) => a.getAttribute("href"))).toEqual(["/dashboard/messages/c-2", "/dashboard/messages/c-1"]);
    expect(within(links[0]).getByText("Kestrel")).toBeInTheDocument();
    expect(within(links[0]).getByText("Any downtime this week?")).toBeInTheDocument();
    expect(within(links[0]).getByText("3 unread")).toBeInTheDocument();
    expect(within(links[1]).getByText("You: Thanks!")).toBeInTheDocument();
    expect(within(links[1]).queryByText(/unread/)).toBeNull();
    expect(api.conversations).toHaveBeenCalledWith({ archived: false });
  });

  it("marks the open conversation as the current one", async () => {
    navigation.pathname = "/dashboard/messages/c-2";
    api.conversations.mockResolvedValue({ items: [conversation({ conversation_id: "c-2" })], next_cursor: null });
    shell();
    expect(await screen.findByRole("link", { current: "page" })).toHaveAttribute("href", "/dashboard/messages/c-2");
  });

  it("says there are no messages yet, and how a conversation starts", async () => {
    api.conversations.mockResolvedValue({ items: [], next_cursor: null });
    shell();
    expect(await screen.findByText("No messages yet")).toBeInTheDocument();
    expect(screen.getByText(/Message a host from their public profile/)).toBeInTheDocument();
  });

  it("shows the archived tab's own list and its own empty state", async () => {
    api.conversations.mockResolvedValue({ items: [], next_cursor: null });
    shell();
    await screen.findByText("No messages yet");
    fireEvent.click(screen.getByRole("tab", { name: "Archived" }));
    expect(await screen.findByText(/No archived conversations/)).toBeInTheDocument();
    expect(api.conversations).toHaveBeenLastCalledWith({ archived: true });
    expect(screen.getByRole("tab", { name: "Archived" })).toHaveAttribute("aria-selected", "true");
  });

  it("says the list failed to load and loads it again on Retry", async () => {
    api.conversations.mockRejectedValueOnce(new Error("offline"));
    api.conversations.mockResolvedValueOnce({ items: [conversation()], next_cursor: null });
    shell();
    expect(await screen.findByText("Couldn't load your conversations.")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Retry" }));
    expect(await screen.findByText("Kestrel")).toBeInTheDocument();
  });

  it("loads the next page on request and does not repeat a conversation", async () => {
    api.conversations
      .mockResolvedValueOnce({ items: [conversation({ conversation_id: "c-3" })], next_cursor: "3" })
      .mockResolvedValueOnce({
        items: [conversation({ conversation_id: "c-3" }), conversation({ conversation_id: "c-1" })],
        next_cursor: null,
      });
    shell();
    fireEvent.click(await screen.findByRole("button", { name: "Load more" }));
    await waitFor(() => expect(screen.getAllByRole("link")).toHaveLength(2));
    expect(api.conversations).toHaveBeenLastCalledWith({ archived: false, cursor: "3" });
    expect(screen.queryByRole("button", { name: "Load more" })).toBeNull();
  });

  it("reads the list again when a message arrives", async () => {
    api.conversations
      .mockResolvedValueOnce({ items: [], next_cursor: null })
      .mockResolvedValueOnce({ items: [conversation({ unread_count: 1 })], next_cursor: null });
    shell();
    await screen.findByText("No messages yet");
    live.listener?.("dm.message", { conversation_id: "c-1" });
    expect(await screen.findByText("1 unread")).toBeInTheDocument();
  });
});
