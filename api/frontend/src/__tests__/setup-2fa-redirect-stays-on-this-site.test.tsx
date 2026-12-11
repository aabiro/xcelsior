/* eslint-disable @next/next/no-img-element */
import React from "react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";

const navigation = vi.hoisted(() => ({
  replace: vi.fn(),
  query: "",
}));

vi.mock("next/navigation", () => ({
  useRouter: () => ({ replace: navigation.replace, push: vi.fn() }),
  useSearchParams: () => new URLSearchParams(navigation.query),
}));

vi.mock("next/image", () => ({
  default: ({ alt, ...rest }: React.ImgHTMLAttributes<HTMLImageElement>) => <img alt={alt} {...rest} />,
}));

vi.mock("@/lib/auth", () => ({
  useAuth: () => ({ user: { id: 1, email: "ada@example.com" }, loading: false }),
}));

vi.mock("@/lib/locale", () => ({
  useLocale: () => ({ t: (key: string) => key, locale: "en" }),
}));

vi.mock("@/lib/api", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@/lib/api")>();
  return {
    ...actual,
    fetchMfaMethods: vi.fn(async () => ({ methods: [], mfa_enabled: false })),
  };
});

import Setup2FAPage from "@/app/(marketing)/setup-2fa/page";

async function skipTo(query: string) {
  navigation.query = query;
  navigation.replace.mockClear();
  const user = userEvent.setup({ delay: null });
  render(<Setup2FAPage />);
  const skip = await screen.findByRole("button", { name: /skip for now/i });
  await user.click(skip);
}

describe("setup-2fa keeps the next page on this site", () => {
  beforeEach(() => {
    navigation.replace.mockReset();
    navigation.query = "";
  });

  it("sends an off-site redirect to the dashboard", async () => {
    await skipTo("redirect=https://evil.example");
    await waitFor(() => expect(navigation.replace).toHaveBeenCalledWith("/dashboard"));
  });

  it("sends a protocol-relative redirect to the dashboard", async () => {
    await skipTo("redirect=//evil.example");
    await waitFor(() => expect(navigation.replace).toHaveBeenCalledWith("/dashboard"));
  });

  it("sends a backslash redirect to the dashboard", async () => {
    await skipTo("redirect=/\\evil.example");
    await waitFor(() => expect(navigation.replace).toHaveBeenCalledWith("/dashboard"));
  });

  it("keeps a path on this site", async () => {
    await skipTo("redirect=/dashboard/billing");
    await waitFor(() => expect(navigation.replace).toHaveBeenCalledWith("/dashboard/billing"));
  });
});
