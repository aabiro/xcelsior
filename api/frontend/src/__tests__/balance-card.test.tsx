import { describe, it, expect, vi, beforeEach } from "vitest";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import type { ProviderBalance, ProviderWithdrawal } from "@/lib/api";

const apiMocks = vi.hoisted(() => {
  class ApiError extends Error {
    constructor(public status: number, message: string, public body?: unknown) {
      super(message);
    }
  }
  return {
    ApiError,
    fetchProviderBalance: vi.fn(),
    requestWithdrawal: vi.fn(),
    cancelWithdrawal: vi.fn(),
    updatePayoutSettings: vi.fn(),
  };
});

vi.mock("@/lib/api", () => apiMocks);
vi.mock("sonner", () => ({ toast: { success: vi.fn(), error: vi.fn(), info: vi.fn() } }));

import { toast } from "sonner";
import { BalanceCard } from "@/components/providers/balance-card";

function withdrawal(overrides: Partial<ProviderWithdrawal> = {}): ProviderWithdrawal {
  return {
    id: 7,
    provider_id: "prov-1",
    rail: "stripe",
    currency: "CAD",
    amount_micros: 85_000_000,
    amount_cad: 85,
    earnings_micros: 85_000_000,
    adjustments_micros: 0,
    split_count: 3,
    status: "paid",
    hold_until: null,
    review_reason: "",
    requested_by: "user:u1",
    approved_by: "",
    approved_at: null,
    stripe_transfer_id: "tr_1",
    error: "",
    created_at: "2026-12-01T10:00:00Z",
    updated_at: "2026-12-01T10:00:00Z",
    paid_at: "2026-12-01T10:00:00Z",
    ...overrides,
  };
}

function balance(
  overrides: Partial<ProviderBalance> & { auto_withdraw_days?: number[] } = {},
): { ok: true; balance: ProviderBalance } {
  return {
    ok: true,
    balance: {
      currency: "CAD",
      available_micros: 62_500_000,
      available_cad: 62.5,
      earnings_micros: 62_500_000,
      deductions_micros: 0,
      jobs: 5,
      held_micros: 0,
      held_cad: 0,
      held_jobs: 0,
      lifetime_micros: 147_500_000,
      paid_micros: 85_000_000,
      minimum_micros: 50_000_000,
      minimum_cad: 50,
      can_withdraw: true,
      auto_withdraw: false,
      payout_method: "",
      methods: {
        stripe: { ready: true, note: "" },
        wise: { ready: false, note: "Set a Wise destination to be paid by Wise." },
      },
      open_withdrawal: null,
      withdrawals: [withdrawal()],
      ...overrides,
    },
  };
}

describe("BalanceCard", () => {
  beforeEach(() => vi.clearAllMocks());

  it("withdraws the whole balance to the ready method and links each statement", async () => {
    apiMocks.fetchProviderBalance.mockResolvedValue(balance());
    apiMocks.requestWithdrawal.mockResolvedValue({ ok: true, withdrawal: withdrawal({ id: 8, amount_micros: 62_500_000 }) });
    render(<BalanceCard providerId="prov-1" />);

    expect(await screen.findByTestId("balance-available")).toHaveTextContent("$62.50");
    expect(screen.getByRole("link", { name: /Statement/ })).toHaveAttribute(
      "href",
      "/dashboard/earnings/statements/7",
    );
    fireEvent.click(screen.getByRole("button", { name: "Withdraw $62.50 to Stripe" }));
    await waitFor(() => expect(apiMocks.requestWithdrawal).toHaveBeenCalledWith("prov-1", "stripe"));
    expect(toast.success).toHaveBeenCalledWith("$62.50 sent to Stripe.");
  });

  it("says how far the balance is from the minimum and does not let it withdraw", async () => {
    apiMocks.fetchProviderBalance.mockResolvedValue(
      balance({ available_micros: 12_000_000, earnings_micros: 12_000_000, can_withdraw: false }),
    );
    render(<BalanceCard providerId="prov-1" />);
    expect(await screen.findByTestId("balance-minimum")).toHaveTextContent(
      "$38.00 more to reach the $50.00 minimum.",
    );
    expect(screen.getByRole("button", { name: /Withdraw \$12.00 to Stripe/ })).toBeDisabled();
  });

  it("explains a held first withdrawal and lets the provider cancel it", async () => {
    const held = withdrawal({
      id: 9,
      status: "held",
      hold_until: "2026-12-15T10:00:00Z",
      paid_at: null,
      stripe_transfer_id: null,
    });
    apiMocks.fetchProviderBalance.mockResolvedValue(
      balance({ can_withdraw: false, available_micros: 0, open_withdrawal: held, withdrawals: [held] }),
    );
    apiMocks.cancelWithdrawal.mockResolvedValue({ ok: true, withdrawal: { ...held, status: "cancelled" } });
    render(<BalanceCard providerId="prov-1" />);

    expect(await screen.findByTestId("balance-open-withdrawal")).toHaveTextContent(
      /Your first withdrawal is held until/,
    );
    expect(screen.queryByRole("button", { name: /^Withdraw/ })).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: /Cancel withdrawal/ }));
    const confirm = await screen.findAllByRole("button", { name: /Cancel withdrawal/ });
    fireEvent.click(confirm[confirm.length - 1]);
    await waitFor(() => expect(apiMocks.cancelWithdrawal).toHaveBeenCalledWith("prov-1", 9));
  });

  it("shows held failed-job earnings and a method that is not set up", async () => {
    apiMocks.fetchProviderBalance.mockResolvedValue(
      balance({ held_micros: 17_000_000, held_jobs: 2, payout_method: "wise" }),
    );
    render(<BalanceCard providerId="prov-1" />);
    expect(await screen.findByTestId("balance-held")).toHaveTextContent("$17.00 from 2 jobs is held for review");
    expect(screen.getByText("Set a Wise destination to be paid by Wise.")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Withdraw $62.50 to Wise" })).toBeDisabled();
  });

  it("turns weekly withdrawals on with the chosen method", async () => {
    apiMocks.fetchProviderBalance.mockResolvedValue(balance());
    apiMocks.updatePayoutSettings.mockResolvedValue(
      balance({ auto_withdraw: true, payout_method: "stripe" }),
    );
    render(<BalanceCard providerId="prov-1" />);
    fireEvent.click(await screen.findByRole("switch", { name: /Withdraw automatically/ }));
    await waitFor(() =>
      expect(apiMocks.updatePayoutSettings).toHaveBeenCalledWith("prov-1", {
        auto_withdraw: true,
        payout_method: "stripe",
      }),
    );
    expect(await screen.findByText(/, to Stripe/)).toBeInTheDocument();
  });

  it("names the days automatic withdrawals run at the provider's tier", async () => {
    apiMocks.fetchProviderBalance.mockResolvedValue(balance({ auto_withdraw_days: [0, 3] }));
    render(<BalanceCard providerId="prov-1" />);
    expect(await screen.findByText(/Mondays and Thursdays, when your balance/)).toBeInTheDocument();
    expect(
      screen.getByRole("switch", { name: "Withdraw automatically Mondays and Thursdays" }),
    ).toBeInTheDocument();
  });

  it("says every day for a tier paid daily, and every Monday before the balance names days", async () => {
    apiMocks.fetchProviderBalance.mockResolvedValue(
      balance({ auto_withdraw_days: [0, 1, 2, 3, 4, 5, 6] }),
    );
    const { unmount } = render(<BalanceCard providerId="prov-1" />);
    expect(await screen.findByText(/Every day, when your balance/)).toBeInTheDocument();
    unmount();
    apiMocks.fetchProviderBalance.mockResolvedValue(balance());
    render(<BalanceCard providerId="prov-1" />);
    expect(await screen.findByText(/Every Monday, when your balance/)).toBeInTheDocument();
  });

  it("shows the route's message when a withdrawal is refused", async () => {
    apiMocks.fetchProviderBalance.mockResolvedValue(balance());
    apiMocks.requestWithdrawal.mockRejectedValue(
      new apiMocks.ApiError(409, "[object Object]", {
        detail: { code: "withdrawal_open", message: "A withdrawal is already on its way." },
      }),
    );
    render(<BalanceCard providerId="prov-1" />);
    fireEvent.click(await screen.findByRole("button", { name: /Withdraw \$62.50/ }));
    await waitFor(() => expect(toast.error).toHaveBeenCalledWith("A withdrawal is already on its way."));
  });
});
