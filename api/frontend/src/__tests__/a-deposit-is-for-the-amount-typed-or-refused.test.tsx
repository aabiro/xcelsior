import { beforeEach, describe, expect, it, vi } from "vitest";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";

const calls = vi.hoisted(() => ({ createCryptoDeposit: vi.fn(), createLightningDeposit: vi.fn() }));
vi.mock("@/lib/api", async (importOriginal) => ({ ...(await importOriginal<typeof import("@/lib/api")>()), ...calls }));

import { CryptoDepositModal } from "@/components/billing/crypto-deposit-modal";
import { LightningDepositModal } from "@/components/billing/lightning-deposit-modal";

beforeEach(() => {
  vi.clearAllMocks();
  calls.createCryptoDeposit.mockRejectedValue(new Error("not reached in this test"));
  calls.createLightningDeposit.mockRejectedValue(new Error("not reached in this test"));
});

describe.each([
  ["Bitcoin", CryptoDepositModal, calls.createCryptoDeposit],
  ["Lightning", LightningDepositModal, calls.createLightningDeposit],
])("a %s deposit", (_name, Modal, create) => {
  const type = (amount: string) => {
    render(<Modal customerId="cust" onClose={() => {}} onSuccess={() => {}} />);
    fireEvent.change(screen.getByLabelText("Custom Amount"), { target: { value: amount } });
    fireEvent.click(screen.getByRole("button", { name: /^Continue/ }));
  };

  // Read up to the comma, "10,000" is $10 and "12,50" is $12: neither is what was typed.
  it.each(["10,000", "12,50", "25 dollars", "", "  "])("is not started for %j", (typed) => {
    type(typed);
    expect(create).not.toHaveBeenCalled();
    expect(screen.getByText(/Enter between/)).toBeInTheDocument();
  });

  it("is started for exactly the amount typed", async () => {
    type(" 25.50 ");
    await waitFor(() => expect(create).toHaveBeenCalledWith("cust", 25.5));
  });
});
