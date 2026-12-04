import React from "react";
import { describe, it, expect, vi, beforeEach } from "vitest";
import { render, screen, waitFor } from "@testing-library/react";

const mocks = vi.hoisted(() => ({
  verifyEmail: vi.fn(),
  login: vi.fn(),
  replace: vi.fn(),
  push: vi.fn(),
}));

vi.mock("@/lib/api", () => ({ verifyEmail: mocks.verifyEmail }));
vi.mock("@/lib/auth", () => ({ useAuth: () => ({ login: mocks.login }) }));
vi.mock("@/lib/locale", () => ({ useLocale: () => ({ t: (key: string) => key, locale: "en" }) }));
vi.mock("next/navigation", () => ({
  useRouter: () => ({ replace: mocks.replace, push: mocks.push }),
  useSearchParams: () => new URLSearchParams("token=abc"),
}));
vi.mock("next/link", () => ({
  default: ({ children, href, ...rest }: React.AnchorHTMLAttributes<HTMLAnchorElement> & { href: string }) => (
    <a href={href} {...rest}>{children}</a>
  ),
}));

import VerifyEmailPage from "@/app/(marketing)/verify-email/page";

describe("VerifyEmailPage", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    mocks.verifyEmail.mockResolvedValue({ ok: true });
  });

  it("takes a verified, signed-in user straight to account setup without a success screen", async () => {
    mocks.login.mockResolvedValue(true);
    render(<VerifyEmailPage />);
    await waitFor(() =>
      expect(mocks.replace).toHaveBeenCalledWith("/onboarding/account?redirect=%2Fdashboard"),
    );
    expect(mocks.push).not.toHaveBeenCalled();
    expect(screen.queryByText("auth.verify_success")).toBeNull();
  });

  it("offers sign-in when verification worked but the session did not start", async () => {
    mocks.login.mockResolvedValue(false);
    render(<VerifyEmailPage />);
    expect(await screen.findByText("auth.verify_success")).toBeTruthy();
    expect(screen.getByRole("link", { name: "auth.login_button" })).toHaveAttribute("href", "/login");
    expect(mocks.replace).not.toHaveBeenCalled();
  });
});
