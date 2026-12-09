import { beforeEach, describe, expect, it, vi } from "vitest";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";

vi.mock("@/lib/locale", () => ({ useLocale: () => ({ t: (key: string) => key }) }));
vi.mock("sonner", () => ({ toast: { success: vi.fn(), error: vi.fn() } }));
const apiFetch = vi.fn();
vi.mock("@/lib/api", () => ({ apiFetch: (...a: unknown[]) => apiFetch(...a) }));

import { GpuFreeEmailsPreference } from "@/components/settings/GpuFreeEmailsPreference";

describe("the free GPU email preference", () => {
  beforeEach(() => {
    apiFetch.mockReset().mockImplementation((_url: string, init?: RequestInit) =>
      Promise.resolve(init?.method === "PUT" ? { ok: true } : { notifications: true }),
    );
  });

  it("is on when the account has never set it, and turning it off saves at once", async () => {
    render(<GpuFreeEmailsPreference />);
    const toggle = screen.getByRole("switch");
    await waitFor(() => expect(toggle).toHaveProperty("disabled", false));
    expect(toggle.getAttribute("aria-checked")).toBe("true");
    fireEvent.click(toggle);
    await waitFor(() =>
      expect(apiFetch).toHaveBeenCalledWith("/api/users/me/preferences", {
        method: "PUT",
        body: JSON.stringify({ gpu_free_emails: false }),
      }),
    );
    await waitFor(() => expect(toggle.getAttribute("aria-checked")).toBe("false"));
  });

  it("shows a saved opt-out", async () => {
    apiFetch.mockResolvedValue({ gpu_free_emails: false });
    render(<GpuFreeEmailsPreference />);
    const toggle = screen.getByRole("switch");
    await waitFor(() => expect(toggle).toHaveProperty("disabled", false));
    expect(toggle.getAttribute("aria-checked")).toBe("false");
  });

  it("reads as off, and cannot be changed, while email notifications are off", () => {
    render(<GpuFreeEmailsPreference emailOn={false} />);
    const toggle = screen.getByRole("switch");
    expect(toggle.getAttribute("aria-checked")).toBe("false");
    expect(toggle).toHaveProperty("disabled", true);
    expect(screen.getByText("dash.settings.gpu_free_emails_needs_email")).toBeTruthy();
  });
});
