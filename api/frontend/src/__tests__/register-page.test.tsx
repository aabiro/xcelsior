/* eslint-disable @next/next/no-img-element */

import React from "react";
import { describe, it, expect, vi, beforeEach } from "vitest";
import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";

const apiMocks = vi.hoisted(() => ({
  fetchOAuthProviders: vi.fn(() => Promise.resolve({ ok: true, providers: ["github", "google", "huggingface", "facebook"] })),
  register: vi.fn(),
  oauthInitiate: vi.fn(),
  resendVerification: vi.fn(),
  beginBrowserOAuthLogin: vi.fn(),
  normalizeAuthRedirectPath: vi.fn(() => "/dashboard"),
  checkUsername: vi.fn(),
  usernameRefusalReason: vi.fn(() => null),
}));

/** What the server says about a handle, keyed by what was typed. */
const verdicts: Record<string, { available: boolean; canonical: string; reason: string | null; suggestions: string[] }> = {
  kestrel: { available: true, canonical: "kestrel", reason: null, suggestions: [] },
  taken: { available: false, canonical: "taken", reason: "taken", suggestions: ["taken-gpu", "taken42"] },
  "bad.name": { available: false, canonical: "bad.name", reason: "characters", suggestions: ["bad-name"] },
  "taken-gpu": { available: true, canonical: "taken-gpu", reason: null, suggestions: [] },
  "bad-name": { available: true, canonical: "bad-name", reason: null, suggestions: [] },
};

const authMocks = vi.hoisted(() => ({
  login: vi.fn(),
}));

/** The availability check waits out a debounce, so give it longer than findBy's default second. */
const SETTLED = { timeout: 4000 };

const navigationMocks = vi.hoisted(() => ({
  push: vi.fn(),
}));

const translations: Record<string, string> = {
  "auth.verify_check_email": "Check your email",
  "auth.verify_sent_to": "We sent a verification link to",
  "auth.verify_instructions": "Click the link in your email to verify your address and activate your account.",
  "auth.verify_resending": "Sending...",
  "auth.verify_resend": "Resend verification email",
  "auth.verify_resent": "Verification email sent!",
  "auth.register_signin": "Already have an account?",
  "auth.register_signin_link": "Sign in",
  "auth.register_title": "Create your account",
  "auth.register_subtitle": "Spin up verified GPUs billed by the second, and drive them from any AI agent",
  "auth.github": "Continue with GitHub",
  "auth.google": "Continue with Google",
  "auth.huggingface": "Continue with Hugging Face",
  "auth.or": "or",
  "auth.name": "Name (optional)",
  "auth.name_placeholder": "Your name",
  "auth.email": "Email",
  "auth.email_placeholder": "you@example.com",
  "auth.password": "Password",
  "auth.confirm_password": "Confirm Password",
  "auth.pw_min": "Use 8 to 64 characters",
  "auth.pw_rule_letter": "Include at least one letter",
  "auth.pw_rule_number": "Include at least one number",
  "auth.pw_rule_symbol": "Include at least one symbol. Only these symbols are supported: !@#$%^*-_+=",
  "auth.pw_match": "Passwords match",
  "auth.register_loading": "Creating account...",
  "auth.register_button": "Create Account",
  "auth.reset_mismatch": "Passwords do not match",
  "auth.pw_policy_error": "Please satisfy all password requirements.",
  "auth.register_agree_prefix": "I agree to the",
  "auth.register_agree_and": "and",
  "auth.register_agree_error": "You must agree to the Terms and Privacy Policy.",
  "auth.username.label": "Username",
  "auth.username.placeholder": "your-handle",
  "auth.username.help": "Lower-case letters and digits, with a single - or _ between them.",
  "auth.username.checking": "Checking…",
  "auth.username.available": "Available.",
  "auth.username.preview": "Your profile",
  "auth.username.reason_taken": "That username is taken.",
  "auth.username.reason_characters": "Use lower-case letters and digits, with a single - or _ between them.",
  "auth.username.suggestions": "Free:",
  "footer.terms": "Terms of Service",
  "footer.privacy": "Privacy Policy",
};

vi.mock("@/lib/api", () => apiMocks);

vi.mock("@/lib/auth", () => ({
  useAuth: () => authMocks,
}));

vi.mock("@/lib/locale", () => ({
  useLocale: () => ({
    t: (key: string) => translations[key] ?? key,
    locale: "en",
  }),
}));

vi.mock("next/navigation", () => ({
  useRouter: () => navigationMocks,
  useSearchParams: () => new URLSearchParams(),
}));

vi.mock("next/link", () => ({
  default: ({
    children,
    href,
    ...rest
  }: React.AnchorHTMLAttributes<HTMLAnchorElement> & { href: string }) => (
    <a href={href} {...rest}>{children}</a>
  ),
}));

vi.mock("next/image", () => ({
  default: ({
    alt,
    ...rest
  }: React.ImgHTMLAttributes<HTMLImageElement>) => <img alt={alt} {...rest} />,
}));

import RegisterPage from "@/app/(marketing)/register/page";

describe("RegisterPage password requirements", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    apiMocks.register.mockResolvedValue({ email_verification_required: true });
    apiMocks.checkUsername.mockImplementation((u: string) => Promise.resolve(verdicts[u]));
  });

  it(
    "updates the live checklist and only enables submit when the password is valid and confirmed",
    async () => {
    const user = userEvent.setup({ delay: null });

    render(<RegisterPage />);

    const emailInput = screen.getByLabelText("Email");
    const passwordInput = screen.getByLabelText("Password");
    const confirmInput = screen.getByLabelText("Confirm Password");
    const submitButton = screen.getByRole("button", { name: "Create Account" });
    const symbolRequirement = screen.getByText("Include at least one symbol. Only these symbols are supported: !@#$%^*-_+=").closest("li");
    const matchRequirement = screen.getByText("Passwords match").closest("li");

    expect(submitButton).toBeDisabled();
    expect(symbolRequirement).toHaveAttribute("data-satisfied", "false");
    expect(matchRequirement).toHaveAttribute("data-satisfied", "false");

    await user.type(screen.getByLabelText("Username"), "kestrel");
    await screen.findByText("Available.", {}, SETTLED);
    await user.type(emailInput, "user@example.com");
    await user.type(passwordInput, "StrongPass123?");

    expect(symbolRequirement).toHaveAttribute("data-satisfied", "false");
    expect(submitButton).toBeDisabled();

    await user.clear(passwordInput);
    await user.type(passwordInput, "StrongPass123!");

    expect(screen.getByText("Use 8 to 64 characters").closest("li")).toHaveAttribute("data-satisfied", "true");
    expect(screen.getByText("Include at least one letter").closest("li")).toHaveAttribute("data-satisfied", "true");
    expect(screen.getByText("Include at least one number").closest("li")).toHaveAttribute("data-satisfied", "true");
    expect(symbolRequirement).toHaveAttribute("data-satisfied", "true");
    expect(matchRequirement).toHaveAttribute("data-satisfied", "false");

    await user.type(confirmInput, "StrongPass123!");

    expect(matchRequirement).toHaveAttribute("data-satisfied", "true");
    expect(submitButton).toBeDisabled();

    await user.click(screen.getByRole("checkbox", { name: /agree/i }));

    expect(submitButton).toBeEnabled();
  },
    15000,
  );
});

describe("RegisterPage legal documents", () => {
  it("opens the terms over the form, so closing them keeps what was typed", async () => {
    const user = userEvent.setup({ delay: null });
    render(<RegisterPage />);

    await user.type(screen.getByLabelText("Email"), "reviewer@example.com");
    const termsLink = screen.getByRole("link", { name: "Terms of Service" });
    expect(termsLink).toHaveAttribute("href", "/terms");

    await user.click(termsLink);
    const dialog = screen.getByRole("dialog", { name: "Terms of Service" });
    expect(dialog).toHaveTextContent("terms.s1_title");

    await user.keyboard("{Escape}");
    expect(screen.queryByRole("dialog")).toBeNull();
    expect(screen.getByLabelText("Email")).toHaveValue("reviewer@example.com");
    expect(screen.getByRole("checkbox")).not.toBeChecked();

    await user.click(screen.getByRole("link", { name: "Privacy Policy" }));
    expect(screen.getByRole("dialog", { name: "Privacy Policy" })).toHaveTextContent("privacy.s1_title");
  });
});

describe("RegisterPage username availability", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    apiMocks.register.mockResolvedValue({ email_verification_required: true });
    apiMocks.checkUsername.mockImplementation((u: string) => Promise.resolve(verdicts[u]));
  });

  async function fillEverythingButTheHandle(user: ReturnType<typeof userEvent.setup>) {
    await user.type(screen.getByLabelText("Email"), "user@example.com");
    await user.type(screen.getByLabelText("Password"), "StrongPass123!");
    await user.type(screen.getByLabelText("Confirm Password"), "StrongPass123!");
    await user.click(screen.getByRole("checkbox", { name: /agree/i }));
  }

  it("keeps submit disabled while the handle is taken, and a suggestion fixes it in one click", async () => {
    const user = userEvent.setup({ delay: null });
    render(<RegisterPage />);
    await fillEverythingButTheHandle(user);
    const submit = screen.getByRole("button", { name: "Create Account" });

    await user.type(screen.getByLabelText("Username"), "taken");
    expect(await screen.findByText("That username is taken.", {}, SETTLED)).toBeInTheDocument();
    expect(apiMocks.checkUsername).toHaveBeenLastCalledWith("taken", expect.anything());
    expect(submit).toBeDisabled();

    await user.click(screen.getByRole("button", { name: "@taken-gpu" }));
    expect(screen.getByLabelText("Username")).toHaveValue("taken-gpu");
    expect(await screen.findByText("Available.", {}, SETTLED)).toBeInTheDocument();
    expect(submit).toBeEnabled();

    await user.click(submit);
    expect(apiMocks.register).toHaveBeenCalledWith("user@example.com", "StrongPass123!", undefined, "taken-gpu");
  }, 15000);

  it("says why a malformed handle cannot be used and keeps submit disabled", async () => {
    const user = userEvent.setup({ delay: null });
    render(<RegisterPage />);
    await fillEverythingButTheHandle(user);
    await user.type(screen.getByLabelText("Username"), "bad.name");
    expect(
      await screen.findByText("Use lower-case letters and digits, with a single - or _ between them.", {}, SETTLED),
    ).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "@bad-name" })).toBeInTheDocument();
    expect(screen.getByLabelText("Username")).toHaveAttribute("aria-invalid", "true");
    expect(screen.getByRole("button", { name: "Create Account" })).toBeDisabled();
  }, 15000);

  it("shows the profile address once the handle is free", async () => {
    const user = userEvent.setup({ delay: null });
    render(<RegisterPage />);
    await user.type(screen.getByLabelText("Username"), "kestrel");
    await screen.findByText("Available.", {}, SETTLED);
    expect(screen.getByText("Your profile")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Create Account" })).toBeDisabled();
  }, 15000);
});
