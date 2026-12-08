import { describe, it, expect, vi, beforeEach } from "vitest";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import type { ProviderWiseStatus } from "@/lib/api";

const apiMocks = vi.hoisted(() => {
  class ApiError extends Error {
    constructor(public status: number, message: string, public body?: unknown) {
      super(message);
    }
  }
  return {
    ApiError,
    fetchWiseProvider: vi.fn(),
    setWiseEmailRecipient: vi.fn(),
    disconnectWiseProvider: vi.fn(),
  };
});

vi.mock("@/lib/api", () => apiMocks);
vi.mock("sonner", () => ({ toast: { success: vi.fn(), error: vi.fn(), info: vi.fn() } }));

import { WisePayoutCard } from "@/components/providers/wise-payout-card";

function status(overrides: Partial<ProviderWiseStatus> = {}): { ok: true; wise: ProviderWiseStatus } {
  return {
    ok: true,
    wise: {
      enabled: true,
      self_service: false,
      recipient: null,
      queued_micros: 20_480_000,
      queued_cad: 20.48,
      queued_jobs: 4,
      minimum_payout_cad: 20,
      currencies: ["CAD", "EUR", "GBP", "USD"],
      latest_payout: null,
      ...overrides,
    },
  };
}

describe("WisePayoutCard", () => {
  beforeEach(() => vi.clearAllMocks());

  it("shows the Wise mark, the queue and that support sets the destination", async () => {
    apiMocks.fetchWiseProvider.mockResolvedValue(status({ enabled: false }));
    render(<WisePayoutCard providerId="prov-1" />);

    expect(await screen.findByTestId("wise-support-setup")).toBeInTheDocument();
    expect(screen.getByLabelText("Wise")).toBeInTheDocument();
    expect(screen.getByTestId("wise-queued")).toHaveTextContent("$20.48 CAD from 4 jobs");
    expect(screen.getByText(/paused on the platform/)).toBeInTheDocument();
    expect(screen.queryByTestId("wise-email-form")).not.toBeInTheDocument();
    expect(apiMocks.fetchWiseProvider).toHaveBeenCalledWith("prov-1");
  });

  it("shows a linked destination that is still cooling off", async () => {
    apiMocks.fetchWiseProvider.mockResolvedValue(
      status({
        recipient: {
          target_currency: "CAD",
          recipient_type: "interac",
          display_hint: "CAD account ending in 4242",
          status: "active",
          payouts_enabled_after: "2026-12-11T09:00:00Z",
          updated_at: "2026-12-08T09:00:00Z",
          payable: false,
        },
      }),
    );
    render(<WisePayoutCard providerId="prov-1" />);

    expect(await screen.findByTestId("wise-destination")).toHaveTextContent("CAD account ending in 4242");
    expect(screen.getByText(/payouts to it start after/)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Stop Wise payouts/ })).toBeInTheDocument();
  });

  it("lets a provider set their own Wise email when self-service is on", async () => {
    apiMocks.fetchWiseProvider.mockResolvedValue(status({ self_service: true }));
    apiMocks.setWiseEmailRecipient.mockRejectedValue(
      new apiMocks.ApiError(400, "[object Object]", {
        detail: { code: "bad_name", message: "Enter the account holder's full name" },
      }),
    );
    render(<WisePayoutCard providerId="prov-1" />);

    await screen.findByTestId("wise-email-form");
    expect(screen.getAllByRole("option").map((o) => o.textContent)).toEqual(["CAD", "EUR", "GBP", "USD"]);
    fireEvent.change(screen.getByLabelText("Wise account email"), { target: { value: " p@example.test " } });
    fireEvent.change(screen.getByLabelText("Account holder's full name"), { target: { value: "Pat Provider" } });
    fireEvent.change(screen.getByLabelText("Payout currency"), { target: { value: "USD" } });
    fireEvent.click(screen.getByRole("button", { name: "Save Wise destination" }));

    await waitFor(() =>
      expect(apiMocks.setWiseEmailRecipient).toHaveBeenCalledWith("prov-1", {
        email: "p@example.test",
        currency: "USD",
        account_holder_name: "Pat Provider",
      }),
    );
    // The route's {code, message} detail is what the provider reads.
    expect(await screen.findByText("Enter the account holder's full name")).toBeInTheDocument();
  });

  it("says so when the status cannot be loaded", async () => {
    apiMocks.fetchWiseProvider.mockRejectedValue(new Error("Network down"));
    render(<WisePayoutCard providerId="prov-1" />);
    expect(await screen.findByText("Network down")).toBeInTheDocument();
  });
});
