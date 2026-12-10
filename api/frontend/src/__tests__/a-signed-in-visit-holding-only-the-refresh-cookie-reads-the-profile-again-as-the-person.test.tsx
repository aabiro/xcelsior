import { describe, expect, it, vi, beforeEach } from "vitest";
import { render, screen, waitFor } from "@testing-library/react";
import type { PublicProfile } from "@/lib/profile-api";

/**
 * With only the 30-day refresh cookie, the page server read a profile as a
 * stranger: the owner saw their public page as a visitor, and their private
 * one as not found (open bug, 2026-12-10). The server must not renew the
 * session itself, so the browser reads the profile again once it has.
 */

const auth = { user: null as null | { user_id: string }, loading: true };
const api = vi.hoisted(() => ({ get: vi.fn() }));

vi.mock("@/lib/auth", () => ({ useAuth: () => auth }));
vi.mock("next/headers", () => ({ headers: async () => new Headers() }));
vi.mock("@/lib/profile-api", () => ({ profileApi: api }));
vi.mock("@/features/profile/ProfilePage", () => ({
  default: ({ initial }: { initial: PublicProfile }) => (
    <p data-testid="page">
      @{initial.handle} {initial.is_owner ? "as its owner" : "as a stranger"}
    </p>
  ),
}));

import { sessionNeedsRefresh } from "@/lib/profile-server";
import ProfileReread from "@/features/profile/ProfileReread";
import { makeProfile } from "./_profile-sections";

beforeEach(() => {
  Object.assign(auth, { user: null, loading: true });
  api.get.mockReset();
});

describe("a request's session cookies", () => {
  it("need a second read only when the refresh cookie came without the access cookie", () => {
    expect(sessionNeedsRefresh("theme=dark; xcelsior_refresh=r")).toBe(true);
    expect(sessionNeedsRefresh("xcelsior_refresh=r; xcelsior_session=s")).toBe(false);
    expect(sessionNeedsRefresh("xcelsior_session=s")).toBe(false);
    expect(sessionNeedsRefresh("theme=dark")).toBe(false);
    expect(sessionNeedsRefresh("xcelsior_refresh=")).toBe(false);
    expect(sessionNeedsRefresh(null)).toBe(false);
  });
});

describe("the second read", () => {
  it("shows the owner their own page once the browser has renewed the session", async () => {
    api.get.mockResolvedValue(makeProfile({ handle: "osprey", is_owner: true }));
    const view = render(<ProfileReread handle="osprey" initial={makeProfile({ handle: "osprey" })} fallback={null} />);
    expect(screen.getByTestId("page")).toHaveTextContent("@osprey as a stranger");
    expect(api.get).not.toHaveBeenCalled();

    Object.assign(auth, { user: { user_id: "u1" }, loading: false });
    view.rerender(<ProfileReread handle="osprey" initial={makeProfile({ handle: "osprey" })} fallback={null} />);
    await waitFor(() => expect(screen.getByTestId("page")).toHaveTextContent("@osprey as its owner"));
    expect(api.get).toHaveBeenCalledWith("osprey");
  });

  it("finds an owner's private profile the stranger's read could not, and shows nothing until it knows", async () => {
    api.get.mockResolvedValue(makeProfile({ handle: "osprey", is_owner: true, is_public: false }));
    const fallback = <p>No profile here</p>;
    const view = render(<ProfileReread handle="osprey" initial={null} fallback={fallback} />);
    expect(screen.getByTestId("profile-reread")).toHaveAttribute("aria-busy", "true");
    expect(screen.queryByText("No profile here")).toBeNull();

    Object.assign(auth, { user: { user_id: "u1" }, loading: false });
    view.rerender(<ProfileReread handle="osprey" initial={null} fallback={fallback} />);
    await waitFor(() => expect(screen.getByTestId("page")).toHaveTextContent("@osprey as its owner"));
  });

  it("says not found when the session was not renewed, or the second read finds nothing either", async () => {
    Object.assign(auth, { user: null, loading: false });
    const first = render(<ProfileReread handle="osprey" initial={null} fallback={<p>No profile here</p>} />);
    expect(await screen.findByText("No profile here")).toBeInTheDocument();
    expect(api.get).not.toHaveBeenCalled();
    first.unmount();

    Object.assign(auth, { user: { user_id: "u1" }, loading: false });
    api.get.mockRejectedValue(new Error("404"));
    render(<ProfileReread handle="ghost" initial={null} fallback={<p>No profile here</p>} />);
    expect(await screen.findByText("No profile here")).toBeInTheDocument();
  });
});
