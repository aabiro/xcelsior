import React from "react";
import { describe, it, expect, vi, beforeEach } from "vitest";
import { render, screen, waitFor } from "@testing-library/react";
import { setupRedirect } from "@/lib/setup-gate";

type TestUser = {
  email: string;
  username: string | null;
  username_suggestion?: string | null;
  profile_complete?: boolean;
  missing_profile_fields?: string[];
};

const mocks = vi.hoisted(() => ({
  replace: vi.fn(),
  push: vi.fn(),
  refreshUser: vi.fn(),
  user: null as TestUser | null,
  step: ["handle"] as string[],
  claimed: null as null | ((handle: string) => Promise<void> | void),
}));

vi.mock("@/lib/auth", () => ({
  useAuth: () => ({ user: mocks.user, loading: false, refreshUser: mocks.refreshUser }),
}));
vi.mock("@/lib/locale", () => ({ useLocale: () => ({ t: (key: string) => key, locale: "en" }) }));
vi.mock("@/lib/theme", () => ({ useTheme: () => ({ theme: "dark", toggleTheme: vi.fn() }) }));
vi.mock("next/navigation", () => ({
  useRouter: () => ({ replace: mocks.replace, push: mocks.push }),
  useParams: () => ({ step: mocks.step }),
  useSearchParams: () => new URLSearchParams("redirect=%2Fdashboard%2Fhosts"),
}));
vi.mock("next/link", () => ({
  default: ({ children, href, ...rest }: React.AnchorHTMLAttributes<HTMLAnchorElement> & { href: string }) => (
    <a href={href} {...rest}>{children}</a>
  ),
}));
vi.mock("@/components/profile/UsernameClaimForm", () => ({
  UsernameClaimForm: (props: { inputId: string; initial: string; onClaimed: (h: string) => void }) => {
    mocks.claimed = props.onClaimed;
    return <input id={props.inputId} aria-label="handle" defaultValue={props.initial} />;
  },
}));
vi.mock("@/components/ui/province-selector", () => ({
  AccountProfileForm: () => <form aria-label="account details" />,
}));
vi.mock("@/components/providers/seller-profile-card", () => ({ ProviderProfileForm: () => null }));

import OnboardingPage from "@/app/(onboarding)/onboarding/[[...step]]/page";

describe("where a signed-in account goes before the dashboard", () => {
  it("sends an incomplete profile to onboarding, and a complete one with no handle to pick one", () => {
    expect(setupRedirect({ profile_complete: false, username: null }, "/dashboard")).toBe(
      "/onboarding/account?redirect=%2Fdashboard",
    );
    expect(setupRedirect({ profile_complete: true, username: null }, "/dashboard/hosts?x=1")).toBe(
      "/onboarding/handle?redirect=%2Fdashboard%2Fhosts%3Fx%3D1",
    );
    expect(setupRedirect({ profile_complete: true, username: "" }, "/dashboard")).toBe(
      "/onboarding/handle?redirect=%2Fdashboard",
    );
  });

  it("never stops an approval page for a handle, and still finishes an incomplete profile first", () => {
    const noHandle = { profile_complete: true, username: null };
    expect(setupRedirect(noHandle, "/dashboard/launch-plans/plan-1")).toBeNull();
    expect(setupRedirect(noHandle, "/dashboard/launch-plans/plan-1?from=agent#top")).toBeNull();
    expect(setupRedirect(noHandle, "/dashboard/mcp/approve?code=abc")).toBeNull();
    // The list of plans and the MCP page itself are the dashboard, not an approval.
    expect(setupRedirect(noHandle, "/dashboard/launch-plans")).toBe("/onboarding/handle?redirect=%2Fdashboard%2Flaunch-plans");
    expect(setupRedirect(noHandle, "/dashboard/mcp")).toBe("/onboarding/handle?redirect=%2Fdashboard%2Fmcp");
    expect(setupRedirect({ profile_complete: false, username: null }, "/dashboard/launch-plans/plan-1")).toBe(
      "/onboarding/account?redirect=%2Fdashboard%2Flaunch-plans%2Fplan-1",
    );
  });

  it("lets an account with a handle stay, and never loops on a payload without the field", () => {
    expect(setupRedirect({ profile_complete: true, username: "ada-gpu" }, "/dashboard")).toBeNull();
    expect(setupRedirect({ profile_complete: true }, "/dashboard")).toBeNull();
    expect(setupRedirect(null, "/dashboard")).toBeNull();
  });
});

describe("the onboarding handle step", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    mocks.step = ["handle"];
    mocks.claimed = null;
    mocks.refreshUser.mockResolvedValue(undefined);
  });

  it("asks for a handle, offers the suggestion, and shows nothing else", () => {
    mocks.user = { email: "ada@example.com", username: null, username_suggestion: "ada", profile_complete: true };
    render(<OnboardingPage />);
    expect(screen.getByRole("heading", { level: 1 }).textContent).toBe("auth.username.onboarding_title");
    expect(screen.getByLabelText("handle")).toHaveValue("ada");
    expect(screen.queryByRole("form", { name: "account details" })).toBeNull();
    expect(screen.queryByRole("navigation", { name: "Setup progress" })).toBeNull();
    expect(mocks.replace).not.toHaveBeenCalled();
  });

  it("refreshes the account once the handle is claimed", async () => {
    mocks.user = { email: "ada@example.com", username: null, username_suggestion: "ada", profile_complete: true };
    render(<OnboardingPage />);
    await mocks.claimed?.("ada");
    expect(mocks.refreshUser).toHaveBeenCalledWith({ throwOnError: true });
  });

  it("goes straight back to where the account was headed once it has a handle", async () => {
    mocks.user = { email: "ada@example.com", username: "ada", profile_complete: true };
    render(<OnboardingPage />);
    await waitFor(() => expect(mocks.replace).toHaveBeenCalledWith("/dashboard/hosts"));
  });

  it("finishes the rest of onboarding first when the profile is not complete", async () => {
    mocks.user = { email: "ada@example.com", username: "ada", profile_complete: false, missing_profile_fields: ["name"] };
    render(<OnboardingPage />);
    await waitFor(() =>
      expect(mocks.replace).toHaveBeenCalledWith("/onboarding/account?redirect=%2Fdashboard%2Fhosts"),
    );
  });
});
