import React from "react";
import { describe, it, expect, vi, beforeEach } from "vitest";
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";

/**
 * Add credits and Add card hold typed and payment details, so a click on the
 * dimmed page around them never closes them; the panel nudges instead, and
 * Close, Cancel and Escape still close. The amount says what is wrong as soon
 * as it is typed, and a saved card ends on a result, not a flash
 * (owner, 2026-12-09).
 */

const stripe = vi.hoisted(() => ({ confirmPayment: vi.fn(), confirmSetup: vi.fn() }));
const toast = vi.hoisted(() => ({ success: vi.fn(), error: vi.fn(), info: vi.fn() }));

vi.mock("@/lib/api", () => ({
  createPaymentIntent: vi.fn().mockResolvedValue({ ok: true, intent: { client_secret: "pi_secret" } }),
  fetchWallet: vi.fn().mockResolvedValue({ ok: true, wallet: { balance_cad: 0 } }),
  depositWallet: vi.fn(),
  checkPayPalEnabled: vi.fn().mockResolvedValue({ enabled: false }),
  createPayPalOrder: vi.fn(),
  capturePayPalOrder: vi.fn(),
  adminCreditWallet: vi.fn(),
  updateProfile: vi.fn(),
  createSetupIntent: vi.fn().mockResolvedValue({ client_secret: "seti_secret" }),
}));
vi.mock("@/lib/auth", () => ({ useAuth: () => ({ user: { is_admin: false } }) }));
vi.mock("sonner", () => ({ toast }));
vi.mock("posthog-js", () => ({ default: { capture: vi.fn(), captureException: vi.fn() } }));
vi.mock("@stripe/react-stripe-js", () => ({
  Elements: ({ children }: { children: React.ReactNode }) => <>{children}</>,
  PaymentElement: ({ onChange }: { onChange?: (event: { complete: boolean }) => void }) => (
    <button type="button" onClick={() => onChange?.({ complete: true })}>
      Card details
    </button>
  ),
  useStripe: () => stripe,
  useElements: () => ({}),
}));
vi.mock("@/lib/stripe-client", () => ({ getStripePromise: () => Promise.resolve({}) }));

import { DepositModal, topupAmountProblem, MIN_TOPUP_CAD } from "@/components/billing/deposit-modal";
import { PaymentMethodModal } from "@/components/billing/payment-method-modal";

const overlay = () => document.querySelector(".dashboard-site-modal-overlay") as HTMLElement;

beforeEach(() => {
  vi.clearAllMocks();
});

describe("the amount says what is wrong as soon as it is typed", () => {
  it("names the card processor's floor, the maximum and a non-number, and is quiet when fine or empty", () => {
    expect(topupAmountProblem("0.25")).toBe("The smallest payment we can take is $0.50.");
    expect(topupAmountProblem("3")).toBeNull();
    expect(topupAmountProblem("10001")).toBe("The most you can add at once is $10,000.00.");
    expect(topupAmountProblem("abc")).toBe("Enter an amount in dollars, like 25.");
    expect(topupAmountProblem("25")).toBeNull();
    expect(topupAmountProblem("  ")).toBeNull();
    // No minimum spend: the only floor is the least Stripe charges in CAD.
    expect(MIN_TOPUP_CAD).toBe(0.5);
  });

  it("shows the floor under the box at once and never offers to continue for $0.00", () => {
    render(<DepositModal customerId="cust-1" onClose={() => {}} onSuccess={() => {}} />);
    fireEvent.change(screen.getByLabelText("Custom amount (CAD)"), { target: { value: "0.25" } });
    expect(screen.getByTestId("amount-problem")).toHaveTextContent("The smallest payment we can take is $0.50.");
    expect(screen.getByLabelText("Custom amount (CAD)")).toHaveAttribute("aria-invalid", "true");
    expect(screen.getByRole("button", { name: "Continue" })).toBeInTheDocument();
    expect(screen.queryByText(/\$0\.00/)).toBeNull();
    fireEvent.change(screen.getByLabelText("Custom amount (CAD)"), { target: { value: "3" } });
    expect(screen.queryByTestId("amount-problem")).toBeNull();
    expect(screen.getByRole("button", { name: "Continue, $3.00" })).toBeInTheDocument();
  });
});

describe("a stray click outside never closes a billing form", () => {
  it("Add credits stays open and nudges; Close and Escape close it", () => {
    const onClose = vi.fn();
    render(<DepositModal customerId="cust-1" onClose={onClose} onSuccess={() => {}} />);
    fireEvent.change(screen.getByLabelText("Custom amount (CAD)"), { target: { value: "40" } });
    fireEvent.click(overlay());
    expect(onClose).not.toHaveBeenCalled();
    expect(screen.getByRole("dialog", { name: "Add Credits" })).toHaveClass("modal-nudge");
    expect(screen.getByLabelText("Custom amount (CAD)")).toHaveValue("40");
    fireEvent.keyDown(document, { key: "Escape" });
    fireEvent.click(screen.getByRole("button", { name: "Close" }));
    expect(onClose).toHaveBeenCalledTimes(2);
  });

  it("keeps the buttons in a footer that stays in view while the form scrolls", () => {
    render(<DepositModal customerId="cust-1" onClose={() => {}} onSuccess={() => {}} />);
    const footer = screen.getByTestId("modal-footer");
    expect(footer).toHaveClass("sticky");
    expect(footer).toContainElement(screen.getByRole("button", { name: "Cancel" }));
  });

  it("Add card stays open on a click outside", async () => {
    const onClose = vi.fn();
    render(<PaymentMethodModal onClose={onClose} onSuccess={() => {}} />);
    await screen.findByText("Card details");
    fireEvent.click(overlay());
    expect(onClose).not.toHaveBeenCalled();
  });
});

describe("a saved card ends on a result", () => {
  it("says Card saved and waits for Done, refreshing the list behind it", async () => {
    stripe.confirmSetup.mockResolvedValue({ error: null, setupIntent: { status: "succeeded" } });
    const onClose = vi.fn();
    const onSuccess = vi.fn().mockResolvedValue(undefined);
    render(<PaymentMethodModal onClose={onClose} onSuccess={onSuccess} />);
    fireEvent.click(await screen.findByText("Card details"));
    fireEvent.click(screen.getByRole("button", { name: "Save card" }));
    expect(await screen.findByText("Card saved")).toBeInTheDocument();
    expect(onSuccess).toHaveBeenCalled();
    expect(onClose).not.toHaveBeenCalled();
    expect(toast.error).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole("button", { name: "Done" }));
    expect(onClose).toHaveBeenCalledTimes(1);
  });

  it("says a decline once, inside the dialog, and keeps the form", async () => {
    stripe.confirmSetup.mockResolvedValue({ error: { type: "card_error", message: "Your card was declined." } });
    render(<PaymentMethodModal onClose={() => {}} onSuccess={() => {}} />);
    fireEvent.click(await screen.findByText("Card details"));
    await act(async () => {
      fireEvent.click(screen.getByRole("button", { name: "Save card" }));
    });
    await waitFor(() => expect(screen.getByTestId("card-problem")).toHaveTextContent("Your card was declined."));
    expect(toast.error).not.toHaveBeenCalled();
    expect(screen.getByRole("button", { name: "Save card" })).toBeInTheDocument();
  });

  it("leaves a field Stripe rejects to Stripe's own message in the form", async () => {
    stripe.confirmSetup.mockResolvedValue({ error: { type: "validation_error", message: "Your card number is incomplete." } });
    render(<PaymentMethodModal onClose={() => {}} onSuccess={() => {}} />);
    fireEvent.click(await screen.findByText("Card details"));
    await act(async () => {
      fireEvent.click(screen.getByRole("button", { name: "Save card" }));
    });
    expect(screen.queryByTestId("card-problem")).toBeNull();
  });
});
