import React from "react";
import { describe, it, expect, vi, beforeEach } from "vitest";
import { render, screen } from "@testing-library/react";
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
    fetchOAuthProviders: vi.fn(() =>
      Promise.resolve({ ok: true, providers: [] as string[], sso_domains: [] as string[] }),
    ),
    getDemoCredentials: vi.fn(() => Promise.resolve(null)),
    fetchPendingMfa: vi.fn(),
    login: vi.fn(),
    normalizeAuthRedirectPath: vi.fn(() => "/dashboard"),
    oauthInitiate: vi.fn(),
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
  "auth.username.identifier_placeholder": "you@example.com or your-handle",
  "auth.username.login_failed": "That email, username or password isn't right.",
  "auth.username.login_failed_sso":
    "That email, username or password isn't right. If this address uses company SSO, choose Sign in with SSO.",
  "auth.oauth_error.oauth_token_failed": "Sign-in did not finish. Try again.",
  "auth.oauth_error.oauth_missing_params": "That sign-in expired. Try again.",
  "auth.oauth_error.oauth_failed": "Sign-in did not finish. Try again.",
  "auth.password": "Password",
  "auth.login_button": "Sign In",
  "auth.login_title": "Welcome back",
};

vi.mock("@/lib/api", () => apiMocks);
vi.mock("@/lib/trusted-browsers", () => trustMocks);
vi.mock("@/lib/auth", () => ({ useAuth: () => authMocks }));
vi.mock("@/lib/locale", () => ({
  useLocale: () => ({ t: (key: string) => translations[key] ?? key, locale: "en" }),
}));
vi.mock("@/lib/sidebar-state", () => ({ resetSidebarState: vi.fn() }));
vi.mock("posthog-js", () => ({ default: { capture: vi.fn(), captureException: vi.fn() } }));
const navigationMocks = vi.hoisted(() => ({
  search: "",
}));

vi.mock("next/navigation", () => ({
  useRouter: () => ({ replace: vi.fn(), push: vi.fn() }),
  useSearchParams: () => new URLSearchParams(navigationMocks.search),
}));
vi.mock("next/link", () => ({
  default: ({ children, href, ...rest }: React.AnchorHTMLAttributes<HTMLAnchorElement> & { href: string }) => (
    <a href={href} {...rest}>
      {children}
    </a>
  ),
}));

import LoginPage from "@/app/(marketing)/login/page";

describe("LoginPage identifier", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    apiMocks.getDemoCredentials.mockResolvedValue(null);
    navigationMocks.search = "";
  });

  it("asks for an email or a username in one field the browser fills as the username", () => {
    render(<LoginPage />);
    const field = screen.getByLabelText("Email or username");
    expect(field).toHaveAttribute("autocomplete", "username");
    expect(field).toHaveAttribute("type", "text");
    // The synthetic monitor signs in through #email.
    expect(field).toHaveAttribute("id", "email");
  });

  it("sends a username as the identifier", async () => {
    trustMocks.signIn.mockResolvedValue({ ok: true });
    const user = userEvent.setup({ delay: null });
    render(<LoginPage />);
    await user.type(screen.getByLabelText("Email or username"), "kestrel");
    await user.type(screen.getByLabelText(/^Password/), "StrongPass123!");
    await user.click(screen.getByRole("button", { name: "Sign In" }));
    expect(trustMocks.signIn).toHaveBeenCalledWith("kestrel", "StrongPass123!", true);
    expect(authMocks.login).toHaveBeenCalled();
  });

  it("sends a matching email domain with no password to SSO", async () => {
    apiMocks.fetchOAuthProviders.mockResolvedValue({
      ok: true,
      providers: ["okta"] as string[],
      sso_domains: ["xcelsior.ca"] as string[],
    });
    trustMocks.startOAuthSignIn.mockResolvedValue({ ok: true, auth_url: "https://example.okta.com/login" });
    const user = userEvent.setup({ delay: null });
    render(<LoginPage />);
    await screen.findByRole("button", { name: "auth.okta" });
    await user.type(screen.getByLabelText("Email or username"), "ada@xcelsior.ca");
    await user.click(screen.getByRole("button", { name: "Sign In" }));
    expect(trustMocks.startOAuthSignIn).toHaveBeenCalledWith("okta", "/dashboard", true, "ada@xcelsior.ca");
    expect(trustMocks.signIn).not.toHaveBeenCalled();
  });

  it("still signs in a matching email domain when a password is entered", async () => {
    apiMocks.fetchOAuthProviders.mockResolvedValue({
      ok: true,
      providers: ["okta"] as string[],
      sso_domains: ["xcelsior.ca"] as string[],
    });
    trustMocks.signIn.mockResolvedValue({ ok: true });
    const user = userEvent.setup({ delay: null });
    render(<LoginPage />);
    await screen.findByRole("button", { name: "auth.okta" });
    await user.type(screen.getByLabelText("Email or username"), "ada@xcelsior.ca");
    await user.type(screen.getByLabelText(/^Password/), "StrongPass123!");
    await user.click(screen.getByRole("button", { name: "Sign In" }));
    expect(trustMocks.signIn).toHaveBeenCalledWith("ada@xcelsior.ca", "StrongPass123!", true);
    expect(trustMocks.startOAuthSignIn).not.toHaveBeenCalled();
  });

  it("answers a refused sign-in with one sentence that does not say which part was wrong", async () => {
    trustMocks.signIn.mockRejectedValue(
      new apiMocks.ApiError(401, "Invalid email, username or password", {
        ok: false,
        error: { code: "http_error", message: "Invalid email, username or password" },
      }),
    );
    const user = userEvent.setup({ delay: null });
    render(<LoginPage />);
    await user.type(screen.getByLabelText("Email or username"), "someone@example.com");
    await user.type(screen.getByLabelText(/^Password/), "WrongPass123!");
    await user.click(screen.getByRole("button", { name: "Sign In" }));
    expect(await screen.findByText("That email, username or password isn't right.")).toBeInTheDocument();
    expect(trustMocks.signIn).toHaveBeenCalledWith("someone@example.com", "WrongPass123!", true);
  });

  it("tells a company address to use SSO after a refused password", async () => {
    apiMocks.fetchOAuthProviders.mockResolvedValue({
      ok: true,
      providers: ["okta"] as string[],
      sso_domains: ["xcelsior.ca"] as string[],
    });
    trustMocks.signIn.mockRejectedValue(
      new apiMocks.ApiError(401, "Invalid email, username or password", {
        ok: false,
        error: { code: "http_error", message: "Invalid email, username or password" },
      }),
    );
    const user = userEvent.setup({ delay: null });
    render(<LoginPage />);
    await screen.findByRole("button", { name: "auth.okta" });
    await user.type(screen.getByLabelText("Email or username"), "ada@xcelsior.ca");
    await user.type(screen.getByLabelText(/^Password/), "OktaPass123!");
    await user.click(screen.getByRole("button", { name: "Sign In" }));
    expect(
      await screen.findByText(
        "That email, username or password isn't right. If this address uses company SSO, choose Sign in with SSO.",
      ),
    ).toBeInTheDocument();
  });

  it("shows why a provider sign-in returned to the login page", async () => {
    navigationMocks.search = "error=oauth_missing_params";
    render(<LoginPage />);
    expect(await screen.findByText("That sign-in expired. Try again.")).toBeInTheDocument();
    expect(screen.queryByText(/SSO sign-in/)).not.toBeInTheDocument();
  });
});
