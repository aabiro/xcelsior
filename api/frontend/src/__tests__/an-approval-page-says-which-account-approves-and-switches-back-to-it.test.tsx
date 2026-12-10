import { describe, it, expect, vi, beforeEach } from "vitest";
import { act, cleanup, fireEvent, render, screen } from "@testing-library/react";

const auth = vi.hoisted(() => ({
  user: null as null | { email?: string; name?: string },
  logout: vi.fn(),
}));

vi.mock("@/lib/auth", () => ({ useAuth: () => auth }));
vi.mock("@/lib/locale", async () => (await import("./_profile-sections")).localeModule());

import { ApprovingAs } from "@/components/launch-plans/approving-as";

beforeEach(() => {
  cleanup();
  vi.clearAllMocks();
  auth.user = { email: "second@example.com", name: "Second" };
  auth.logout.mockResolvedValue(undefined);
});

describe("an approval page says which account will approve", () => {
  it("names the signed-in account above Approve", () => {
    render(<ApprovingAs returnTo="/dashboard/launch-plans/plan-1" />);
    expect(screen.getByTestId("approving-as")).toHaveTextContent("Signed in as second@example.com");
  });

  it("switches account straight back to the same page", async () => {
    render(<ApprovingAs returnTo="/dashboard/mcp/approve?code=abc" />);
    await act(async () => {
      fireEvent.click(screen.getByTestId("approving-as-switch"));
    });
    expect(auth.logout).toHaveBeenCalledWith("/dashboard/mcp/approve?code=abc");
    expect(screen.getByTestId("approving-as-switch")).toBeDisabled();
  });

  it("falls back to the account's name, and says nothing with no account at all", () => {
    auth.user = { name: "Second" };
    render(<ApprovingAs returnTo="/dashboard/launch-plans/plan-1" />);
    expect(screen.getByTestId("approving-as")).toHaveTextContent("Signed in as Second");
    cleanup();
    auth.user = null;
    render(<ApprovingAs returnTo="/dashboard/launch-plans/plan-1" />);
    expect(screen.queryByTestId("approving-as")).toBeNull();
  });
});
