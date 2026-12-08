import { describe, it, expect, vi, beforeEach } from "vitest";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";

const apiMocks = vi.hoisted(() => {
  class ApiError extends Error {
    constructor(public status: number, message: string, public body?: unknown) {
      super(message);
    }
  }
  return {
    ApiError,
    fetchAdminWithdrawals: vi.fn(),
    fetchAdminHeldEarnings: vi.fn(),
    approveWithdrawal: vi.fn(),
    rejectWithdrawal: vi.fn(),
    resolveHeldEarning: vi.fn(),
    setProviderPayoutMinimum: vi.fn(),
  };
});

vi.mock("@/lib/api", () => apiMocks);
vi.mock("sonner", () => ({ toast: { success: vi.fn(), error: vi.fn(), info: vi.fn() } }));

import { ProviderPayoutsAdminCard } from "@/components/admin/provider-payouts-admin-card";

describe("ProviderPayoutsAdminCard", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    apiMocks.fetchAdminWithdrawals.mockResolvedValue({
      ok: true,
      withdrawals: [
        {
          id: 4,
          provider_id: "cust-1",
          rail: "stripe",
          amount_micros: 340_000_000,
          status: "review",
          review_reason: "$340.00 is over $300.00, the most this account withdraws without a review",
          created_at: "2026-12-08T10:00:00Z",
        },
      ],
    });
    apiMocks.fetchAdminHeldEarnings.mockResolvedValue({
      ok: true,
      held: [
        {
          job_id: "12ff78de",
          provider_id: "cust-1",
          customer_id: "cust-2",
          earnings_micros: 7_010_000,
          charged_micros: 8_250_000,
          fault: "unknown",
          created_at: "2026-12-08T10:00:00Z",
        },
      ],
    });
  });

  it("approves a reviewed withdrawal and pays a held job", async () => {
    apiMocks.approveWithdrawal.mockResolvedValue({ ok: true });
    apiMocks.resolveHeldEarning.mockResolvedValue({ ok: true, rows: 1 });
    render(<ProviderPayoutsAdminCard />);

    expect(await screen.findByText(/is over \$300.00/)).toBeInTheDocument();
    expect(screen.getByText(/Unclear why it failed/)).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Approve" }));
    await waitFor(() => expect(apiMocks.approveWithdrawal).toHaveBeenCalledWith(4));
    fireEvent.click(await screen.findByRole("button", { name: "Pay provider" }));
    await waitFor(() => expect(apiMocks.resolveHeldEarning).toHaveBeenCalledWith("12ff78de", "pay"));
  });

  it("sets and clears one provider's minimum", async () => {
    apiMocks.setProviderPayoutMinimum.mockResolvedValue({ ok: true });
    render(<ProviderPayoutsAdminCard />);
    await screen.findByText(/is over \$300.00/);
    fireEvent.change(screen.getByLabelText("Provider id"), { target: { value: " cust-1 " } });
    fireEvent.change(screen.getByLabelText("Minimum in CAD"), { target: { value: "2" } });
    fireEvent.click(screen.getByRole("button", { name: "Save minimum" }));
    await waitFor(() => expect(apiMocks.setProviderPayoutMinimum).toHaveBeenCalledWith("cust-1", "2"));
    fireEvent.change(screen.getByLabelText("Minimum in CAD"), { target: { value: "" } });
    fireEvent.click(screen.getByRole("button", { name: "Save minimum" }));
    await waitFor(() => expect(apiMocks.setProviderPayoutMinimum).toHaveBeenLastCalledWith("cust-1", null));
  });
});
