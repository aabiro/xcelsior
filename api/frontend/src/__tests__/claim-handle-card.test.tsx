import React from "react";
import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";

const apiMocks = vi.hoisted(() => ({
  checkUsername: vi.fn(),
  setUsername: vi.fn(),
  usernameRefusalReason: vi.fn(() => null),
}));

const authState = vi.hoisted(() => ({
  user: null as null | { user_id: string; email: string; role: string; username?: string | null; username_suggestion?: string | null },
  refreshUser: vi.fn(() => Promise.resolve()),
}));

const toastMocks = vi.hoisted(() => ({ success: vi.fn(), error: vi.fn() }));

const translations: Record<string, string> = {
  "auth.username.claim_title": "Claim your username",
  "auth.username.claim_desc": "It's your public name on Xcelsior.",
  "auth.username.claim_button": "Claim",
  "auth.username.claiming": "Claiming…",
  "auth.username.dismiss": "Not now",
  "auth.username.label": "Username",
  "auth.username.help": "Lower-case letters and digits.",
  "auth.username.checking": "Checking…",
  "auth.username.available": "Available.",
  "auth.username.reason_taken": "That username is taken.",
  "auth.username.suggestions": "Free:",
};

vi.mock("@/lib/api", () => apiMocks);
vi.mock("@/lib/auth", () => ({ useAuth: () => authState }));
vi.mock("sonner", () => ({ toast: toastMocks }));
vi.mock("@/lib/locale", () => ({
  useLocale: () => ({ t: (key: string) => translations[key] ?? key, locale: "en" }),
}));

import ClaimHandleCard from "@/components/profile/ClaimHandleCard";

const DISMISS_KEY = "xcelsior.claim-handle.dismissed.user-1";
/** The availability check waits out a debounce, so give it longer than findBy's default second. */
const SETTLED = { timeout: 4000 };

describe("ClaimHandleCard", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    window.localStorage.clear();
    authState.user = { user_id: "user-1", email: "a@example.com", role: "submitter", username: null, username_suggestion: "octo-cat" };
    apiMocks.checkUsername.mockImplementation((u: string) =>
      Promise.resolve({ available: u !== "taken", canonical: u, reason: u === "taken" ? "taken" : null, suggestions: [] }),
    );
    apiMocks.setUsername.mockImplementation((u: string) =>
      Promise.resolve({ ok: true, username: u, previous: null, username_changed_at: null, can_rename_at: null }),
    );
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("renders nothing for an account that already has a handle", () => {
    authState.user = { ...authState.user!, username: "kestrel" };
    const { container } = render(<ClaimHandleCard />);
    expect(container).toBeEmptyDOMElement();
  });

  it("renders nothing when nobody is signed in", () => {
    authState.user = null;
    const { container } = render(<ClaimHandleCard />);
    expect(container).toBeEmptyDOMElement();
  });

  it("offers the suggested handle and claims it in place", async () => {
    const user = userEvent.setup({ delay: null });
    render(<ClaimHandleCard />);
    expect(screen.getByRole("heading", { name: "Claim your username" })).toBeInTheDocument();
    expect(screen.getByLabelText("Username")).toHaveValue("octo-cat");

    const claim = screen.getByRole("button", { name: "Claim" });
    expect(await screen.findByText("Available.", {}, SETTLED)).toBeInTheDocument();
    expect(claim).toBeEnabled();
    await user.click(claim);
    expect(apiMocks.setUsername).toHaveBeenCalledWith("octo-cat");
    expect(authState.refreshUser).toHaveBeenCalled();
    expect(toastMocks.success).toHaveBeenCalled();
  }, 15000);

  it("will not claim a taken handle", async () => {
    const user = userEvent.setup({ delay: null });
    render(<ClaimHandleCard />);
    const field = screen.getByLabelText("Username");
    await user.clear(field);
    await user.type(field, "taken");
    expect(await screen.findByText("That username is taken.", {}, SETTLED)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Claim" })).toBeDisabled();
  }, 15000);

  it("stays dismissed once dismissed, across renders", async () => {
    const user = userEvent.setup({ delay: null });
    const first = render(<ClaimHandleCard />);
    await user.click(screen.getByRole("button", { name: "Not now" }));
    expect(first.container).toBeEmptyDOMElement();
    expect(window.localStorage.getItem(DISMISS_KEY)).toBe("1");
    first.unmount();

    const second = render(<ClaimHandleCard />);
    expect(second.container).toBeEmptyDOMElement();
  });

  it("still hides for the visit when storage refuses the dismissal", async () => {
    vi.spyOn(Storage.prototype, "setItem").mockImplementation(() => {
      throw new Error("storage blocked");
    });
    vi.spyOn(Storage.prototype, "getItem").mockImplementation(() => {
      throw new Error("storage blocked");
    });
    const user = userEvent.setup({ delay: null });
    const { container } = render(<ClaimHandleCard />);
    expect(screen.getByRole("heading", { name: "Claim your username" })).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Not now" }));
    expect(container).toBeEmptyDOMElement();
  });
});
