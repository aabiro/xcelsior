import { describe, expect, it, vi, beforeEach } from "vitest";
import { render, screen } from "@testing-library/react";
import { needsSessionOnMount } from "@/lib/session-routes";

const replace = vi.fn();
const auth = { user: null as null | { is_admin?: boolean; role: string }, loading: true };

vi.mock("next/navigation", () => ({ useRouter: () => ({ replace }) }));
vi.mock("@/lib/auth", () => ({ useAuth: () => auth }));
vi.mock("next/dynamic", () => ({ default: () => () => <div data-testid="samples" /> }));

import SampleProfileGate from "@/app/(profile)/sample-profile/sample-profile-gate";

beforeEach(() => {
  replace.mockReset();
});

describe("the admins' sample profile page", () => {
  it("reads the session on arrival, so a signed-in admin is not sent to sign in first", () => {
    expect(needsSessionOnMount("/sample-profile")).toBe(true);
  });

  it("shows nothing and sends no one away while the session is still being read", () => {
    Object.assign(auth, { user: null, loading: true });
    render(<SampleProfileGate />);
    expect(screen.queryByTestId("samples")).toBeNull();
    expect(replace).not.toHaveBeenCalled();
  });

  it("sends a signed-out visitor to sign in and back", () => {
    Object.assign(auth, { user: null, loading: false });
    render(<SampleProfileGate />);
    expect(replace).toHaveBeenCalledWith("/login?redirect=%2Fsample-profile");
    expect(screen.queryByTestId("samples")).toBeNull();
  });

  it("sends an account that is not an admin home", () => {
    Object.assign(auth, { user: { role: "user", is_admin: false }, loading: false });
    render(<SampleProfileGate />);
    expect(replace).toHaveBeenCalledWith("/");
    expect(screen.queryByTestId("samples")).toBeNull();
  });

  it("opens the samples for an admin", () => {
    Object.assign(auth, { user: { role: "user", is_admin: true }, loading: false });
    render(<SampleProfileGate />);
    expect(replace).not.toHaveBeenCalled();
    expect(screen.getByTestId("samples")).toBeInTheDocument();
  });
});
