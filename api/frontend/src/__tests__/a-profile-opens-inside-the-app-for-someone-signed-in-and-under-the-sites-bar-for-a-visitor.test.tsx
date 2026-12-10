import { describe, expect, it, vi, beforeEach } from "vitest";
import { render, screen } from "@testing-library/react";
import { needsSessionOnMount } from "@/lib/session-routes";
import { holdsSessionCookie } from "@/lib/profile-server";

/**
 * A profile (/@handle) is public, so a visitor sees it under the site's own
 * bar. Someone signed in, who reached it from the dashboard's Profile link,
 * stays inside the app: the dashboard's shell, with the sidebar as a rail
 * (owner, 2026-12-09). app/(profile)/layout.tsx decides from the session
 * cookie on the server; profile-shell.tsx falls back to the site's bar when
 * the cookie turns out to be stale.
 */

const auth = { user: null as null | { user_id: string }, loading: true };

vi.mock("@/lib/auth", () => ({ useAuth: () => auth }));
vi.mock("next/headers", () => ({ headers: async () => new Headers() }));
vi.mock("next/dynamic", () => ({
  default: () =>
    function AppChrome({ children }: { children: React.ReactNode }) {
      return <div data-testid="app">{children}</div>;
    },
}));
vi.mock("@/components/marketing/MarketingShell", () => ({
  MarketingShell: ({ children }: { children: React.ReactNode }) => <div data-testid="site">{children}</div>,
}));

import { ProfileShell } from "@/app/(profile)/profile-shell";

const shell = (signedIn: boolean) =>
  render(
    <ProfileShell signedIn={signedIn}>
      <p>the profile</p>
    </ProfileShell>,
  );

beforeEach(() => Object.assign(auth, { user: null, loading: true }));

describe("the chrome around a profile", () => {
  it("counts either session cookie as someone who may be signed in, as the proxy does", () => {
    expect(holdsSessionCookie("xcelsior_session=abc")).toBe(true);
    expect(holdsSessionCookie("theme=dark; xcelsior_refresh=abc")).toBe(true);
    expect(holdsSessionCookie("theme=dark")).toBe(false);
    expect(holdsSessionCookie("xcelsior_session=")).toBe(false);
    expect(holdsSessionCookie(null)).toBe(false);
  });

  it("reads the session on arrival at a profile, so the server and the first paint pick the same chrome", () => {
    for (const path of ["/@kestrel", "/%40kestrel", "/u/kestrel", "/sample-profile"]) {
      expect(needsSessionOnMount(path), path).toBe(true);
    }
    expect(needsSessionOnMount("/@kestrel/badge.svg")).toBe(false);
  });

  it("puts someone with a session cookie inside the app while the session is read, and once it answers", () => {
    shell(true);
    expect(screen.getByTestId("app")).toHaveTextContent("the profile");
    Object.assign(auth, { user: { user_id: "u1" }, loading: false });
    shell(true);
    expect(screen.getAllByTestId("app")).toHaveLength(2);
    expect(screen.queryByTestId("site")).toBeNull();
  });

  it("puts a visitor with no session cookie under the site's bar", () => {
    shell(false);
    expect(screen.getByTestId("site")).toHaveTextContent("the profile");
    expect(screen.queryByTestId("app")).toBeNull();
  });

  it("falls back to the site's bar when the cookie was stale and the session check finds no one", () => {
    Object.assign(auth, { user: null, loading: false });
    shell(true);
    expect(screen.getByTestId("site")).toHaveTextContent("the profile");
    expect(screen.queryByTestId("app")).toBeNull();
  });
});
