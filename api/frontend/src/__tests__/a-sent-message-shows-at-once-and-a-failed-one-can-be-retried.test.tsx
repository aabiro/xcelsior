import { describe, it, expect, vi, beforeEach } from "vitest";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { Thread } from "@/features/messages/Thread";
import { conversation, deferred, message, peer, refusal } from "./_messages-fixtures";
import { ApiError } from "@/lib/api";
import type { DirectMessage } from "@/lib/messages-api";

vi.mock("@/lib/locale", async () => (await import("./_messages-fixtures")).localeModule());
vi.mock("next/link", async () => (await import("./_messages-fixtures")).linkModule());
vi.mock("sonner", () => ({ toast: { success: vi.fn(), error: vi.fn() } }));
vi.mock("@/features/messages/live", () => ({ useMessageEvents: () => {}, subscribeMessageEvents: () => () => {} }));
vi.mock("@/features/messages/unread", () => ({ refreshUnread: vi.fn(async () => {}) }));

const api = vi.hoisted(() => ({
  messages: vi.fn(),
  send: vi.fn(),
  markRead: vi.fn(),
  archive: vi.fn(),
  unarchive: vi.fn(),
  block: vi.fn(),
  unblock: vi.fn(),
}));
vi.mock("@/lib/messages-api", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/lib/messages-api")>()),
  messagesApi: api,
}));

function page(items: DirectMessage[] = [message(5, "Any downtime this week?")], over = {}) {
  return { conversation: conversation(over), items, next_before: null };
}

const box = () => screen.getByRole("textbox", { name: "Message Kestrel" });
const type = (text: string) => fireEvent.change(box(), { target: { value: text } });
const pressEnter = () => fireEvent.keyDown(box(), { key: "Enter" });

describe("a conversation thread", () => {
  beforeEach(() => {
    for (const fn of Object.values(api)) fn.mockReset();
    api.markRead.mockResolvedValue({ conversation_id: "c-1", last_read_message_id: 5, unread_count: 0 });
  });

  it("shows a sent message at once, then keeps the server's copy only once", async () => {
    api.messages.mockResolvedValue(page());
    const reply = deferred<{ message: DirectMessage; conversation_id: string }>();
    api.send.mockReturnValue(reply.promise);
    render(<Thread conversationId="c-1" />);
    await screen.findByText("Any downtime this week?");

    type("  Weekends are quiet.  ");
    pressEnter();

    expect(screen.getByText("Weekends are quiet.")).toBeInTheDocument();
    expect(screen.getByText("Sending…")).toBeInTheDocument();
    expect(box()).toHaveValue("");
    expect(api.send).toHaveBeenCalledWith("c-1", "Weekends are quiet.");

    reply.resolve({ message: message(6, "Weekends are quiet.", true), conversation_id: "c-1" });
    await waitFor(() => expect(screen.queryByText("Sending…")).toBeNull());
    expect(screen.getAllByText("Weekends are quiet.")).toHaveLength(1);
  });

  it("keeps a message that failed to send and sends it again on Retry", async () => {
    api.messages.mockResolvedValue(page());
    api.send
      .mockRejectedValueOnce(new ApiError(503, "Service Unavailable", {}))
      .mockResolvedValueOnce({ message: message(6, "Still on for Friday?", true), conversation_id: "c-1" });
    render(<Thread conversationId="c-1" />);
    await screen.findByText("Any downtime this week?");

    type("Still on for Friday?");
    fireEvent.click(screen.getByRole("button", { name: "Send" }));

    expect(await screen.findByText(/Not sent\. Couldn't send\./)).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Retry" }));
    await waitFor(() => expect(screen.queryByText(/Not sent/)).toBeNull());
    expect(api.send).toHaveBeenCalledTimes(2);
    expect(api.send).toHaveBeenLastCalledWith("c-1", "Still on for Friday?");
    expect(screen.getAllByText("Still on for Friday?")).toHaveLength(1);
  });

  it("says why the server refused a message, and offers no retry when retrying cannot help", async () => {
    api.messages.mockResolvedValue(page());
    api.send
      .mockRejectedValueOnce(refusal(429, "rate_limited"))
      .mockRejectedValueOnce(refusal(422, "body_length", { max: 4000 }));
    render(<Thread conversationId="c-1" />);
    await screen.findByText("Any downtime this week?");

    type("one");
    pressEnter();
    expect(await screen.findByText(/Wait a minute and try again/)).toBeInTheDocument();

    type("two");
    pressEnter();
    expect(await screen.findByText(/A message can be up to 4,000 characters\./)).toBeInTheDocument();
    expect(screen.getAllByRole("button", { name: "Retry" })).toHaveLength(1);

    fireEvent.click(screen.getAllByRole("button", { name: "Edit" })[1]);
    expect(box()).toHaveValue("two");
  });

  it("puts a notice in place of the reply box once the other person cannot be messaged", async () => {
    api.messages.mockResolvedValue(page());
    api.send.mockRejectedValue(refusal(403, "cannot_message"));
    render(<Thread conversationId="c-1" />);
    await screen.findByText("Any downtime this week?");
    type("hello");
    pressEnter();
    expect(await screen.findAllByText(/You can't message this person\./)).not.toHaveLength(0);
    expect(screen.queryByRole("textbox")).toBeNull();
  });

  it("marks the newest message from the other person read when the thread is on screen", async () => {
    api.messages.mockResolvedValue(
      page([message(4, "first"), message(7, "Are you there?")], { unread_count: 1, last_read_message_id: 4 }),
    );
    render(<Thread conversationId="c-1" />);
    await screen.findByText("Are you there?");
    await waitFor(() => expect(api.markRead).toHaveBeenCalledWith("c-1", 7));
    expect(api.markRead).toHaveBeenCalledTimes(1);
  });

  it("does not mark anything read when nothing new came from the other person", async () => {
    api.messages.mockResolvedValue(page([message(5, "seen already"), message(6, "mine", true)]));
    render(<Thread conversationId="c-1" />);
    await screen.findByText("mine");
    expect(api.markRead).not.toHaveBeenCalled();
  });

  it("shows the person's presence and links their name only to a public profile", async () => {
    api.messages.mockResolvedValue(page());
    const { unmount } = render(<Thread conversationId="c-1" />);
    expect(await screen.findByRole("link", { name: "Kestrel" })).toHaveAttribute("href", "/@kestrel");
    expect(screen.getByText("Online")).toBeInTheDocument();
    unmount();

    api.messages.mockResolvedValue({
      ...page(),
      conversation: conversation({
        peer: peer({ handle: "quiet", display_name: "quiet", public_profile: false, presence: { state: "hidden", last_seen_at: null } }),
      }),
    });
    render(<Thread conversationId="c-1" />);
    expect(await screen.findByRole("heading", { name: "quiet" })).toBeInTheDocument();
    expect(screen.queryByRole("link", { name: "quiet" })).toBeNull();
    expect(screen.queryByText("Online")).toBeNull();
  });

  it("says a conversation that is not yours was not found", async () => {
    api.messages.mockRejectedValue(new ApiError(404, "Conversation not found", {}));
    render(<Thread conversationId="c-9" />);
    expect(await screen.findByText("Conversation not found")).toBeInTheDocument();
  });

  it("blocks the person only after the confirmation, and then shows how to unblock", async () => {
    api.messages.mockResolvedValue(page());
    api.block.mockResolvedValue({ handle: "kestrel", blocked: true });
    render(<Thread conversationId="c-1" />);
    await screen.findByText("Any downtime this week?");

    fireEvent.click(screen.getByRole("button", { name: "Conversation options" }));
    fireEvent.click(screen.getByRole("menuitem", { name: "Block @kestrel" }));
    expect(api.block).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole("button", { name: "Block" }));

    await waitFor(() => expect(api.block).toHaveBeenCalledWith("kestrel"));
    expect(await screen.findByText(/You blocked @kestrel\./)).toBeInTheDocument();
    expect(screen.queryByRole("textbox")).toBeNull();
  });
});
