import React from "react";
import { describe, it, expect, vi, beforeEach } from "vitest";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";

const apiMocks = vi.hoisted(() => {
  class ApiError extends Error {
    constructor(
      public status: number,
      message: string,
      public body?: unknown,
    ) {
      super(message);
    }
  }
  return {
    ApiError,
    fetchOAuthProviders: vi.fn(() => Promise.resolve({ ok: true, providers: ["github"] })),
    getDemoCredentials: vi.fn(() => Promise.resolve(null)),
    fetchPendingMfa: vi.fn(),
    normalizeAuthRedirectPath: vi.fn(() => "/dashboard"),
    passkeyAuthenticateComplete: vi.fn(),
    passkeyAuthenticateOptions: vi.fn(),
    resendVerification: vi.fn(),
    sendMfaSms: vi.fn(),
    verifyMfaLogin: vi.fn(),
  };
});

const trustMocks = vi.hoisted(() => ({
  signIn: vi.fn(),
  startOAuthSignIn: vi.fn(),
}));

const authMocks = vi.hoisted(() => ({
  user: null,
  loading: false,
  login: vi.fn(() => Promise.resolve(true)),
}));

const translations: Record<string, string> = {
  "auth.username.identifier_label": "Email or username",
  "auth.password": "Password",
  "auth.login_button": "Sign In",
  "auth.github": "Continue with GitHub",
  "auth.trust_browser": "Trust this browser",
  "auth.trust_browser_hint": "Leave unchecked on a shared computer.",
};

vi.mock("@/lib/api", () => apiMocks);
vi.mock("@/lib/trusted-browsers", () => trustMocks);
vi.mock("@/lib/auth", () => ({ useAuth: () => authMocks }));
vi.mock("@/lib/locale", () => ({
  useLocale: () => ({ t: (key: string) => translations[key] ?? key, locale: "en" }),
}));
vi.mock("@/lib/sidebar-state", () => ({ resetSidebarState: vi.fn() }));
vi.mock("posthog-js", () => ({ default: { capture: vi.fn(), captureException: vi.fn() } }));
vi.mock("next/navigation", () => ({
  useRouter: () => ({ replace: vi.fn(), push: vi.fn() }),
  useSearchParams: () => new URLSearchParams(),
}));
vi.mock("next/link", () => ({
  default: ({ children, href, ...rest }: React.AnchorHTMLAttributes<HTMLAnchorElement> & { href: string }) => (
    <a href={href} {...rest}>
      {children}
    </a>
  ),
}));

import LoginPage from "@/app/(marketing)/login/page";

async function signInAs(user: ReturnType<typeof userEvent.setup>) {
  await user.type(screen.getByLabelText("Email or username"), "kestrel");
  await user.type(screen.getByLabelText(/^Password/), "StrongPass123!");
  await user.click(screen.getByRole("button", { name: "Sign In" }));
}

describe("Trust this browser on the sign-in page", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    apiMocks.getDemoCredentials.mockResolvedValue(null);
    trustMocks.signIn.mockResolvedValue({ ok: true });
  });

  it("is ticked by default, says to leave it unticked on a shared computer, and names no day count", () => {
    render(<LoginPage />);
    const box = screen.getByRole("checkbox", { name: /Trust this browser/ });
    expect(box).toBeChecked();
    expect(box).toHaveAccessibleDescription("Leave unchecked on a shared computer.");
    expect(document.body.textContent || "").not.toMatch(/\bdays?\b/i);
  });

  it("asks the API to trust this browser when the box stays ticked", async () => {
    const user = userEvent.setup({ delay: null });
    render(<LoginPage />);
    await signInAs(user);
    expect(trustMocks.signIn).toHaveBeenCalledWith("kestrel", "StrongPass123!", true);
  });

  it("asks for no trust once the box is unticked", async () => {
    const user = userEvent.setup({ delay: null });
    render(<LoginPage />);
    await user.click(screen.getByRole("checkbox", { name: /Trust this browser/ }));
    await signInAs(user);
    expect(trustMocks.signIn).toHaveBeenCalledWith("kestrel", "StrongPass123!", false);
  });

  it("carries the box into an OAuth sign-in", async () => {
    trustMocks.startOAuthSignIn.mockReturnValue(new Promise(() => {}));
    const user = userEvent.setup({ delay: null });
    render(<LoginPage />);
    await user.click(screen.getByRole("checkbox", { name: /Trust this browser/ }));
    await user.click(await screen.findByRole("button", { name: /Continue with GitHub/ }));
    await waitFor(() =>
      expect(trustMocks.startOAuthSignIn).toHaveBeenCalledWith("github", "/dashboard", false),
    );
  });
});
