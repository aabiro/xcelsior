import React from "react";
import { describe, it, expect, vi, beforeEach } from "vitest";
import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";

const trustMocks = vi.hoisted(() => ({
  fetchTrustedBrowsers: vi.fn(),
  removeTrustedBrowser: vi.fn(),
  removeAllTrustedBrowsers: vi.fn(),
}));

const translations: Record<string, string> = {
  "dash.settings.trusted_title": "Trusted browsers",
  "dash.settings.trusted_none": "No browser is trusted yet.",
  "dash.settings.trusted_current": "This browser",
  "dash.settings.trusted_unknown": "Unknown browser",
  "dash.settings.trusted_last_used": "Last used:",
  "dash.settings.trusted_remove": "Remove",
  "dash.settings.trusted_remove_all": "Remove all",
  "dash.settings.trusted_remove_all_title": "Remove every trusted browser?",
  "common.cancel": "Cancel",
};

vi.mock("@/lib/trusted-browsers", () => trustMocks);
vi.mock("@/lib/locale", () => ({
  useLocale: () => ({ t: (key: string) => translations[key] ?? key, locale: "en" }),
}));
vi.mock("sonner", () => ({ toast: { success: vi.fn(), error: vi.fn() } }));

import { TrustedBrowsersCard } from "@/components/settings/TrustedBrowsersCard";

const BROWSERS = [
  { id: "b-1", label: "Firefox · Windows", created_at: "2026-11-01T10:00:00Z", last_used_at: "2026-12-08T10:00:00Z", current: true },
  { id: "b-2", label: "", created_at: "2026-10-01T10:00:00Z", last_used_at: "2026-11-20T10:00:00Z", current: false },
];

describe("Settings > Security lists the trusted browsers", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    trustMocks.fetchTrustedBrowsers.mockResolvedValue({ ok: true, browsers: BROWSERS });
    trustMocks.removeTrustedBrowser.mockResolvedValue({ ok: true });
    trustMocks.removeAllTrustedBrowsers.mockResolvedValue({ ok: true, removed: 2 });
  });

  it("names each browser, marks this one, and says when each was last used", async () => {
    render(<TrustedBrowsersCard />);
    expect(await screen.findByText("Firefox · Windows")).toBeInTheDocument();
    expect(screen.getByText("Unknown browser")).toBeInTheDocument();
    expect(screen.getByText("This browser")).toBeInTheDocument();
    expect(screen.getAllByText(/^Last used:/)).toHaveLength(2);
  });

  it("removes one browser with its own Remove", async () => {
    const user = userEvent.setup({ delay: null });
    render(<TrustedBrowsersCard />);
    const row = (await screen.findByText("Unknown browser")).closest("div.rounded-lg") as HTMLElement;
    await user.click(within(row).getByRole("button", { name: "Remove" }));
    expect(trustMocks.removeTrustedBrowser).toHaveBeenCalledWith("b-2");
    await waitFor(() => expect(screen.queryByText("Unknown browser")).not.toBeInTheDocument());
    expect(screen.getByText("Firefox · Windows")).toBeInTheDocument();
  });

  it("removes every browser with Remove all, after asking", async () => {
    const user = userEvent.setup({ delay: null });
    render(<TrustedBrowsersCard />);
    await screen.findByText("Firefox · Windows");
    await user.click(screen.getByRole("button", { name: "Remove all" }));
    expect(trustMocks.removeAllTrustedBrowsers).not.toHaveBeenCalled();
    await screen.findByText("Remove every trusted browser?");
    const [, confirm] = screen.getAllByRole("button", { name: "Remove all" });
    await user.click(confirm);
    expect(trustMocks.removeAllTrustedBrowsers).toHaveBeenCalledTimes(1);
    expect(await screen.findByText("No browser is trusted yet.")).toBeInTheDocument();
  });
});
