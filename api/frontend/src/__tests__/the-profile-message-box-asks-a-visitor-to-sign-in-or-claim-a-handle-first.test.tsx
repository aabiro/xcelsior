import { describe, it, expect, vi, beforeEach } from "vitest";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import MessageComposer from "@/features/messages/MessageComposer";
import { conversation, message, refusal } from "./_messages-fixtures";

vi.mock("@/lib/locale", async () => (await import("./_messages-fixtures")).localeModule());
vi.mock("next/link", async () => (await import("./_messages-fixtures")).linkModule());

const auth = vi.hoisted(() => ({
  state: { user: null as null | Record<string, unknown>, loading: false },
  refreshUser: vi.fn(async () => {}),
}));
vi.mock("@/lib/auth", () => ({
  useAuth: () => ({ ...auth.state, refreshUser: auth.refreshUser }),
}));

// The claim form has its own tests; here it only needs to report a claim.
vi.mock("@/components/profile/UsernameClaimForm", () => ({
  UsernameClaimForm: ({ onClaimed, submitLabel }: { onClaimed: (h: string) => void; submitLabel: string }) => (
    <button type="button" onClick={() => onClaimed("new-handle")}>
      {submitLabel}
    </button>
  ),
}));

const api = vi.hoisted(() => ({ open: vi.fn(), send: vi.fn() }));
vi.mock("@/lib/messages-api", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/lib/messages-api")>()),
  messagesApi: api,
}));

const composer = (onClose = () => {}) =>
  render(<MessageComposer handle="kestrel" displayName="Kestrel" onClose={onClose} />);

const signedIn = (username: string | null) => {
  auth.state = { user: { user_id: "u-1", email: "renter@example.com", role: "user", username }, loading: false };
};

describe("the message box on a public profile", () => {
  beforeEach(() => {
    api.open.mockReset();
    api.send.mockReset();
    auth.refreshUser.mockClear();
    auth.state = { user: null, loading: false };
  });

  it("sends a signed-out visitor to sign in and back to this profile", () => {
    composer();
    expect(screen.getByText("Sign in to message Kestrel")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Sign in" })).toHaveAttribute("href", "/login?redirect=/@kestrel");
    expect(screen.queryByRole("textbox")).toBeNull();
  });

  it("asks a signed-in visitor without a handle to claim one, then lets them write", async () => {
    signedIn(null);
    const { rerender } = composer();
    expect(screen.getByText("Claim a username to message Kestrel")).toBeInTheDocument();
    expect(screen.queryByRole("textbox")).toBeNull();

    fireEvent.click(screen.getByRole("button", { name: "Claim and continue" }));
    await waitFor(() => expect(auth.refreshUser).toHaveBeenCalled());
    signedIn("new-handle");
    rerender(<MessageComposer handle="kestrel" displayName="Kestrel" onClose={() => {}} />);
    expect(screen.getByRole("textbox", { name: "Ask Kestrel about a job" })).toBeInTheDocument();
  });

  it("asks for a handle when the server says the account has none", async () => {
    signedIn("stale-copy");
    api.open.mockRejectedValue(refusal(409, "username_required"));
    composer();
    fireEvent.change(screen.getByRole("textbox"), { target: { value: "Hello" } });
    fireEvent.click(screen.getByRole("button", { name: "Send" }));
    expect(await screen.findByText("Claim a username to message Kestrel")).toBeInTheDocument();
  });

  it("opens the conversation, sends, and links to it", async () => {
    signedIn("renter");
    api.open.mockResolvedValue({ conversation: conversation({ conversation_id: "c-7" }), created: true });
    api.send.mockResolvedValue({ message: message(1, "Any downtime Friday?", true), conversation_id: "c-7" });
    composer();

    expect(screen.getByText("Book on Xcelsior so SLA credits apply")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Send" })).toBeDisabled();
    fireEvent.change(screen.getByRole("textbox"), { target: { value: "  Any downtime Friday? " } });
    fireEvent.click(screen.getByRole("button", { name: "Send" }));

    expect(await screen.findByText("Sent to Kestrel")).toBeInTheDocument();
    expect(api.open).toHaveBeenCalledWith("kestrel");
    expect(api.send).toHaveBeenCalledWith("c-7", "Any downtime Friday?");
    expect(screen.getByRole("link", { name: "Open conversation" })).toHaveAttribute("href", "/dashboard/messages/c-7");
  });

  it("keeps the draft and says why when the message cannot be sent", async () => {
    signedIn("renter");
    api.open.mockRejectedValue(refusal(403, "cannot_message"));
    composer();
    fireEvent.change(screen.getByRole("textbox"), { target: { value: "Hello" } });
    fireEvent.click(screen.getByRole("button", { name: "Send" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("You can't message Kestrel.");
    expect(screen.getByRole("textbox")).toHaveValue("Hello");
  });

  it("tells the owner it is their own profile instead of offering to send", () => {
    signedIn("kestrel");
    composer();
    expect(screen.getByText("This is your own profile.")).toBeInTheDocument();
    expect(screen.queryByRole("textbox")).toBeNull();
  });

  it("closes from its close button", () => {
    const onClose = vi.fn();
    composer(onClose);
    fireEvent.click(screen.getByRole("button", { name: "Close" }));
    expect(onClose).toHaveBeenCalled();
  });
});
