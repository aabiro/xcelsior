import React from "react";
import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { render, screen, fireEvent, waitFor, act } from "@testing-library/react";

const apiMocks = vi.hoisted(() => ({
  fetchWallet: vi.fn(),
  fetchWalletHistory: vi.fn(),
  // The transaction list pages through history on its own.
  fetchWalletHistoryPage: vi.fn(),
  fetchInvoices: vi.fn(),
  fetchUsageStatement: vi.fn(),
  downloadInvoice: vi.fn(),
  fetchUsageSummary: vi.fn(),
  fetchReservedPlans: vi.fn(),
  fetchPaymentMethods: vi.fn(),
  fetchAutoTopup: vi.fn(),
  configureAutoTopup: vi.fn(),
  createSetupIntent: vi.fn(),
  deletePaymentMethod: vi.fn(),
  checkCryptoEnabled: vi.fn(),
  checkLightningEnabled: vi.fn(),
  resetWalletTestingState: vi.fn(),
  checkFreeCreditsStatus: vi.fn(),
  claimFreeCredits: vi.fn(),
  // Charges the bank stopped pending verification. The page loads these on
  // mount; unmocked it is `undefined` and the effect throws.
  fetchPendingVerification: vi.fn(),
}));

const authMocks = vi.hoisted(() => ({
  useAuth: vi.fn(),
}));

const toastMocks = vi.hoisted(() => ({
  success: vi.fn(),
  error: vi.fn(),
  info: vi.fn(),
}));

// The real `walletTxTime`, not a copy: the date formatting is part of what the
// transaction test below checks.
vi.mock("@/lib/api", async () => ({
  ...apiMocks,
  walletTxTime: (await vi.importActual<typeof import("@/lib/api")>("@/lib/api")).walletTxTime,
}));

vi.mock("@/lib/auth", () => ({
  useAuth: authMocks.useAuth,
}));

vi.mock("next/navigation", () => ({
  useSearchParams: () => new URLSearchParams(),
  // The page clears `?resume=` after an SCA challenge is finished, so it needs
  // a router. Without this export every test in the file fails at render with
  // "No useRouter export is defined on the next/navigation mock".
  useRouter: () => ({ replace: vi.fn(), push: vi.fn() }),
}));

vi.mock("@/lib/locale", () => ({
  useLocale: () => ({
    t: (key: string) => key,
    locale: "en",
  }),
}));

vi.mock("@/components/billing/deposit-modal", () => ({
  DepositModal: () => null,
}));

vi.mock("@/components/billing/crypto-deposit-modal", () => ({
  CryptoDepositModal: () => null,
}));

vi.mock("@/components/billing/lightning-deposit-modal", () => ({
  LightningDepositModal: () => null,
}));

vi.mock("@/components/billing/payment-method-modal", () => ({
  PaymentMethodModal: () => null,
}));

vi.mock("@/components/team/team-context-banner", () => ({
  TeamContextBanner: () => null,
}));

vi.mock("sonner", () => ({
  toast: toastMocks,
}));

vi.mock("framer-motion", async () => {
  const ReactModule = await import("react");

  function createMotionTag(tag: keyof React.JSX.IntrinsicElements) {
    return ReactModule.forwardRef<HTMLElement, React.HTMLAttributes<HTMLElement>>(
      ({ children, ...props }, ref) => ReactModule.createElement(tag, { ...props, ref }, children),
    );
  }

  return {
    AnimatePresence: ({ children }: { children: React.ReactNode }) => children,
    animate: (
      _from: number,
      to: number,
      options?: { onUpdate?: (value: number) => void; onComplete?: () => void },
    ) => {
      options?.onUpdate?.(to);
      options?.onComplete?.();
      return { stop: vi.fn() };
    },
    motion: {
      div: createMotionTag("div"),
      span: createMotionTag("span"),
    },
  };
});

import BillingPage from "@/app/(dashboard)/dashboard/billing/page";

vi.setConfig({ testTimeout: 15_000 });
  beforeEach(() => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    authMocks.useAuth.mockReturnValue({
      user: { user_id: "user-1", customer_id: "cust-1", is_admin: false },
    });

    // No challenge outstanding: the default for every test here, so the SCA
    // panel stays hidden and these assertions are about the wallet itself.
    apiMocks.fetchPendingVerification.mockResolvedValue({
      ok: true,
      customer_id: "cust-1",
      pending: [],
      count: 0,
      message: "No charges are waiting on cardholder verification.",
    });

    apiMocks.fetchWallet.mockResolvedValue({
      ok: true,
      wallet: { customer_id: "cust-1", balance_cad: 5, currency: "CAD" },
    });
    apiMocks.fetchWalletHistory.mockResolvedValue({ ok: true, transactions: [] });
    apiMocks.fetchWalletHistoryPage.mockResolvedValue({ ok: true, transactions: [], next_cursor: null, total: 0 });
    apiMocks.fetchInvoices.mockResolvedValue({ ok: true, invoices: [] });
    apiMocks.fetchUsageSummary.mockResolvedValue({
      ok: true,
      job_count: 0,
      total_gpu_hours: 0,
      total_cost_cad: 0,
      hosts_used: 0,
    });
    apiMocks.fetchReservedPlans.mockResolvedValue({});
    apiMocks.fetchPaymentMethods.mockResolvedValue({ ok: true, payment_methods: [] });
    apiMocks.fetchAutoTopup.mockResolvedValue({
      ok: true,
      auto_topup: {
        enabled: false,
        amount_cad: 25,
        threshold_cad: 5,
        payment_method_id: "",
        has_payment_method: false,
      },
    });
    apiMocks.checkCryptoEnabled.mockResolvedValue({ ok: true, enabled: false });
    apiMocks.checkLightningEnabled.mockResolvedValue({ ok: true, enabled: false });
    apiMocks.checkFreeCreditsStatus.mockResolvedValue({ ok: true, claimed: false });
    apiMocks.resetWalletTestingState.mockResolvedValue({
      ok: true,
      wallet: { customer_id: "cust-1", balance_cad: 0, currency: "CAD" },
      cleared_transactions: 2,
      promo_available: true,
    });
    apiMocks.claimFreeCredits.mockResolvedValue({
      ok: true,
      amount_cad: 5,
      balance_cad: 10,
      already_claimed: false,
    });
  });

  afterEach(() => {
    vi.useRealTimers();
    vi.clearAllMocks();
  });

describe("BillingPage free credits flow", () => {
  it("shows transfer state, then check state, then removes the promo banner", async () => {
    render(<BillingPage />);

    await screen.findByText("dash.billing.free_credits_title");
    await waitFor(() => {
      expect(screen.getAllByText("$5.00").length).toBeGreaterThan(0);
    });

    fireEvent.click(screen.getByRole("button", { name: /dash\.billing\.claim_credits/i }));

    await screen.findByText("dash.billing.credits_transferring_title");
    await waitFor(() => {
      expect(screen.getAllByText("$10.00").length).toBeGreaterThan(0);
    });

    await act(async () => {
      vi.advanceTimersByTime(2200);
    });

    await screen.findByText("dash.billing.credits_added_badge");

    await act(async () => {
      vi.advanceTimersByTime(1400);
    });

    await waitFor(() => {
      expect(screen.queryByText("dash.billing.free_credits_title")).not.toBeInTheDocument();
    });
  });

  it("explains the card payment requirement when a bonus claim is refused", async () => {
    const message = "Save a card and complete a card top-up of at least $5 CAD before claiming your $5 welcome bonus.";
    apiMocks.claimFreeCredits.mockRejectedValueOnce(new Error(message));
    render(<BillingPage />);
    await screen.findByText("dash.billing.free_credits_title");
    fireEvent.click(screen.getByRole("button", { name: /dash\.billing\.claim_credits/i }));
    await waitFor(() => expect(toastMocks.error).toHaveBeenCalledWith(message));
    expect(toastMocks.success).not.toHaveBeenCalled();
    expect(screen.getByText("dash.billing.free_credits_title")).toBeInTheDocument();
  });

  it("renders wallet transactions in the shape the API actually sends", async () => {
    // `/api/billing/wallet/{id}/history` on production, 2026-10-06: micros in
    // storage with CAD derived at the boundary, Unix seconds, `tx_type`. Every
    // other test here mocks history as an empty list, so none of them rendered
    // a transaction — which is how a page that crashed on `amount_cad.toFixed`,
    // dated rows 1970 and never showed refunds passed this suite.
    const createdAt = Date.UTC(2026, 9, 6, 12, 0, 0) / 1000;
    const transactions = [
      {
        tx_id: "tx-1",
        tx_type: "refund",
        amount_micros: 5_000_000,
        amount_cad: 5,
        balance_after_micros: 20_000_000,
        balance_after_cad: 20,
        description: "Refund: host failure",
        job_id: "job-12345678",
        created_at: createdAt,
      },
    ];
    apiMocks.fetchWalletHistory.mockResolvedValue({ ok: true, customer_id: "cust-1", transactions });
    apiMocks.fetchWalletHistoryPage.mockResolvedValue({
      ok: true, customer_id: "cust-1", transactions, next_cursor: null, total: 1,
    });

    render(<BillingPage />);

    expect((await screen.findAllByText("Refund: host failure")).length).toBeGreaterThan(0);
    expect(screen.getAllByText(/\+\$5\.00/).length).toBeGreaterThan(0);
    // Refunds are recognised by `tx_type`; under `tx.type` this card never showed.
    expect(screen.getByText(/refunded/)).toBeTruthy();
    // Seconds, not milliseconds: read as ms this is January 1970.
    expect(screen.queryByText(/1970/)).toBeNull();
  });

  it("hides the reset control for non-admin users", async () => {
    render(<BillingPage />);

    await screen.findByText("dash.billing.wallet_credits");
    expect(screen.queryByRole("button", { name: /dash\.billing\.admin_reset_action/i })).not.toBeInTheDocument();
  });

  it("renders low-balance banner when wallet.low_balance is set", async () => {
    apiMocks.fetchWallet.mockResolvedValue({
      ok: true,
      wallet: {
        customer_id: "cust-1",
        balance_cad: 3,
        currency: "CAD",
        low_balance: true,
        hard_stop: false,
        low_balance_threshold_cad: 5,
      },
    });
    apiMocks.checkFreeCreditsStatus.mockResolvedValue({ ok: true, claimed: true });
    render(<BillingPage />);
    expect(await screen.findByTestId("wallet-low-balance-banner")).toBeInTheDocument();
    expect(screen.getByText(/Low balance warning/i)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Add credits/i })).toBeInTheDocument();
  });

  it("renders hard-stop banner when wallet.hard_stop is set", async () => {
    apiMocks.fetchWallet.mockResolvedValue({
      ok: true,
      wallet: {
        customer_id: "cust-1",
        balance_cad: 0,
        currency: "CAD",
        low_balance: true,
        hard_stop: true,
        low_balance_threshold_cad: 5,
      },
    });
    apiMocks.checkFreeCreditsStatus.mockResolvedValue({ ok: true, claimed: true });
    render(<BillingPage />);
    expect(await screen.findByTestId("wallet-hard-stop-banner")).toBeInTheDocument();
    expect(screen.getByText(/Hard stop/i)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Top up now/i })).toBeInTheDocument();
    // Hard-stop supersedes low-balance banner
    expect(screen.queryByTestId("wallet-low-balance-banner")).not.toBeInTheDocument();
  });

  it("lets admins reset wallet testing state and restores the promo banner", async () => {
    authMocks.useAuth.mockReturnValue({
      user: { user_id: "user-1", customer_id: "cust-1", is_admin: true },
    });
    apiMocks.fetchWallet.mockResolvedValue({
      ok: true,
      wallet: { customer_id: "cust-1", balance_cad: 15, currency: "CAD" },
    });
    apiMocks.checkFreeCreditsStatus.mockResolvedValue({ ok: true, claimed: true });

    render(<BillingPage />);

    await screen.findByText("dash.billing.wallet_credits");
    expect(screen.queryByText("dash.billing.free_credits_title")).not.toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /dash\.billing\.admin_reset_action/i }));
    await screen.findByText("dash.billing.admin_reset_confirm_title");

    fireEvent.click(screen.getByRole("button", { name: /dash\.billing\.admin_reset_confirm_action/i }));

    await waitFor(() => {
      expect(apiMocks.resetWalletTestingState).toHaveBeenCalledWith("cust-1");
    });
    await screen.findByText("dash.billing.free_credits_title");
    await waitFor(() => {
      expect(screen.getAllByText("$0.00").length).toBeGreaterThan(0);
    });
  });

  it("disables bitcoin deposits when the backend reports the service unavailable", async () => {
    apiMocks.checkCryptoEnabled.mockResolvedValue({
      ok: true,
      enabled: true,
      available: false,
      reason: "Bitcoin RPC error: {'code': -4, 'message': 'Database already exists.'}",
    });

    render(<BillingPage />);

    await screen.findByText("Bitcoin Deposits");
    expect(screen.getByText("Bitcoin deposits are temporarily unavailable.")).toBeInTheDocument();
    expect(screen.queryByText(/database already exists/i)).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: /unavailable/i })).toBeDisabled();
  });

  it("shows lightning alongside bitcoin in the grouped crypto deposits section", async () => {
    apiMocks.checkCryptoEnabled.mockResolvedValue({
      ok: true,
      enabled: true,
      available: true,
    });
    apiMocks.checkLightningEnabled.mockResolvedValue({
      ok: true,
      enabled: true,
      available: true,
      node_alias: "xcelsior-lnd",
      num_active_channels: 4,
    });

    render(<BillingPage />);

    await screen.findByText("Crypto Deposits");
    expect(screen.getByText("Bitcoin Deposits")).toBeInTheDocument();
    expect(screen.getByText("Lightning Network")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /deposit btc/i })).toBeEnabled();
    expect(screen.getByRole("button", { name: /deposit via lightning/i })).toBeEnabled();
  });

  it("displays Unix-second invoice periods and downloads those exact periods", async () => {
    const periodStart = Date.UTC(2024, 1, 1) / 1000;
    const periodEnd = Date.UTC(2024, 2, 1) / 1000;
    apiMocks.fetchInvoices.mockResolvedValue({ ok: true, invoices: [{
      invoice_id: "DRAFT-february", period_start: periodStart, period_end: periodEnd,
      subtotal_cad: 12.5, tax_cad: 0, total_cad: 12.5, tax_rate: 0,
      line_items: 1, status: "draft",
    }] });
    apiMocks.downloadInvoice.mockResolvedValue(new Blob(["invoice"], { type: "text/csv" }));
    const createUrl = vi.spyOn(URL, "createObjectURL").mockReturnValue("blob:invoice");
    const revokeUrl = vi.spyOn(URL, "revokeObjectURL").mockImplementation(() => {});
    const click = vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(() => {});
    try {
      render(<BillingPage />);
      const month = new Date(periodStart * 1000).toLocaleDateString("en-CA", {
        year: "numeric", month: "short", timeZone: "UTC",
      });
      expect(await screen.findByText(month, { exact: true })).toBeInTheDocument();
      fireEvent.click(screen.getByRole("button", { name: "Download usage statement DRAFT-february" }));
      await waitFor(() => expect(apiMocks.downloadInvoice).toHaveBeenCalledWith(
        "cust-1", "csv", periodStart, periodEnd,
      ));
      await waitFor(() => expect(click).toHaveBeenCalledOnce());
      expect(revokeUrl).toHaveBeenCalledWith("blob:invoice");
    } finally {
      createUrl.mockRestore();
      revokeUrl.mockRestore();
      click.mockRestore();
    }
  });
});

describe("BillingPage usage statements", () => {
  it("shows three statements at a time without draft chips", async () => {
    const invoices = Array.from({ length: 5 }, (_, i) => ({
      invoice_id: `period-${i}`, period_start: Date.UTC(2026, 10 - i, 1) / 1000,
      period_end: Date.UTC(2026, 11 - i, 1) / 1000,
      subtotal_cad: 1, tax_cad: 0, total_cad: 1, tax_rate: 0, line_items: 1, status: "draft",
    }));
    apiMocks.fetchInvoices.mockResolvedValue({ ok: true, invoices });
    render(<BillingPage />);
    await screen.findByRole("navigation", { name: "Usage statement pagination" });
    expect(screen.getAllByRole("button", { name: /dash.billing.statement_view/ })).toHaveLength(3);
    expect(screen.queryByText("draft")).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Older usage statements" }));
    expect(screen.getAllByRole("button", { name: /dash.billing.statement_view/ })).toHaveLength(2);
    expect(screen.getByRole("button", { name: "Older usage statements" })).toBeDisabled();
  });

  it("shows both saved cards and saved Link wallets", async () => {
    apiMocks.fetchPaymentMethods.mockResolvedValue({ ok: true,
      payment_methods: [{ id: "pm-card", brand: "visa", last4: "4242", exp_month: 8, exp_year: 2028 }],
      wallet_payment_methods: [{ id: "pm-link", type: "link", email: "wallet@example.test" }],
    });
    render(<BillingPage />);
    await screen.findByText("visa •••• 4242");
    expect(screen.getByText("Stripe Link wallet")).toBeInTheDocument();
    expect(screen.getByText("wallet@example.test")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Remove Link wallet" })).toBeInTheDocument();
  });

  // The owner wanted the card and its Add card button high on the page (2026-12-09).
  it("puts Payment Methods above the spend breakdown and the rest of the page", async () => {
    render(<BillingPage />);
    const methods = await screen.findByText("Payment Methods");
    const spend = await screen.findByText(/^(Spend breakdown|dash\.billing\.spend_title)$/);
    expect(methods.compareDocumentPosition(spend) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    expect(screen.getByRole("button", { name: /Add card/ })).toBeInTheDocument();
  });

  it("reports a failed card read rather than claiming there are no saved cards", async () => {
    apiMocks.fetchPaymentMethods.mockRejectedValueOnce(new Error("503"));
    render(<BillingPage />);
    await screen.findByText("Saved cards could not be loaded.");
    expect(screen.queryByText("No saved cards yet.")).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: /^Retry$/ }));
    await screen.findByText("No saved cards yet.");
  });

  it("opens a statement from its month and hides it when the workspace changes", async () => {
    authMocks.useAuth.mockReturnValue({ user: { user_id: "user-1", customer_id: "cust-1", is_admin: false } });
    const invoice = {
      invoice_id: "usage-october", period_start: 1790812800, period_end: 1793491200,
      subtotal_cad: 12.5, tax_cad: 0, total_cad: 12.5, tax_rate: 0, line_items: 1, status: "draft",
    };
    apiMocks.fetchInvoices.mockResolvedValue({ ok: true, invoices: [invoice] });
    apiMocks.fetchUsageStatement.mockResolvedValue({ ok: true, invoice: {
      ...invoice, customer_id: "cust-1", currency: "CAD", tax_amount_cad: 0,
      line_items: [{ description: "Completed GPU compute", category: "compute", quantity: 2.5,
        unit: "GPU-hours", unit_price_cad: 5, subtotal_cad: 12.5, gpu_model: "RTX 4090", job_id: "job-1" }],
    } });
    const { rerender } = render(<BillingPage />);
    fireEvent.click(await screen.findByRole("button", { name: /dash.billing.statement_view October 2026/ }));
    await screen.findByText("Completed GPU compute");
    expect(apiMocks.fetchUsageStatement).toHaveBeenCalledWith("cust-1", invoice.period_start, invoice.period_end);
    authMocks.useAuth.mockReturnValue({ user: { user_id: "user-2", customer_id: "cust-2", is_admin: false } });
    rerender(<BillingPage />);
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
  });
});
