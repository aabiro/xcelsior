import { describe, it, expect, vi, beforeEach } from "vitest";
import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import type { WisePayout, WiseRailStatus } from "@/lib/api";

const apiMocks = vi.hoisted(() => {
  class ApiError extends Error {
    constructor(public status: number, message: string, public body?: unknown) {
      super(message);
    }
  }
  return {
    ApiError,
    fetchAdminWiseStatus: vi.fn(),
    fetchAdminWisePayouts: vi.fn(),
    batchAdminWisePayouts: vi.fn(),
    approveAdminWisePayout: vi.fn(),
    rejectAdminWisePayout: vi.fn(),
    releaseAdminWisePayout: vi.fn(),
    syncAdminWisePayout: vi.fn(),
    linkAdminWiseRecipient: vi.fn(),
  };
});

vi.mock("@/lib/api", () => apiMocks);
const toastMocks = vi.hoisted(() => ({ success: vi.fn(), error: vi.fn(), info: vi.fn() }));
vi.mock("sonner", () => ({ toast: toastMocks }));
vi.mock("next/navigation", () => ({
  useRouter: () => ({ push: vi.fn(), replace: vi.fn(), refresh: vi.fn() }),
  usePathname: () => "/dashboard/admin/revenue",
}));

import { WisePayoutsAdminCard } from "@/components/admin/wise-payouts-admin-card";
import { LocaleProvider } from "@/lib/locale";

function renderCard() {
  return render(
    <LocaleProvider>
      <WisePayoutsAdminCard />
    </LocaleProvider>,
  );
}

function rail(overrides: Partial<WiseRailStatus> = {}): WiseRailStatus {
  return {
    configured: true,
    enabled: true,
    environment: "sandbox",
    auto_fund: false,
    min_payout_cad: 20,
    max_payout_cad: 2000,
    daily_cap_cad: 5000,
    cooloff_hours: 72,
    email_recipients: false,
    bank_details: true,
    target_currencies: ["CAD", "EUR", "GBP", "USD"],
    payouts: {},
    balance_cad: 100,
    committed_cad: 150,
    top_up_needed_cad: 50,
    top_up_needed_if_all_approved_cad: 140,
    ...overrides,
  };
}

function payout(overrides: Partial<WisePayout> = {}): WisePayout {
  return {
    id: 7,
    provider_id: "prov-1",
    source_currency: "CAD",
    amount_micros: 90_000_000,
    amount_cad: 90,
    split_count: 3,
    target_currency: "EUR",
    wise_transfer_id: null,
    status: "pending_approval",
    wise_state: null,
    fee_micros: null,
    target_amount: null,
    approved_by: null,
    approved_at: null,
    attempt_count: 0,
    error: null,
    created_at: "2026-12-16T09:00:00Z",
    updated_at: "2026-12-16T09:00:00Z",
    sent_at: null,
    ...overrides,
  };
}

describe("WisePayoutsAdminCard", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    window.localStorage.clear();
    apiMocks.fetchAdminWiseStatus.mockResolvedValue({ ok: true, wise: rail() });
    apiMocks.fetchAdminWisePayouts.mockResolvedValue({ ok: true, payouts: [payout()] });
  });

  it("shows the switches and how much to add to the Wise balance", async () => {
    renderCard();

    expect(await screen.findByTestId("wise-top-up")).toHaveTextContent("$50.00");
    expect(screen.getByTestId("wise-top-up")).toHaveTextContent("$140.00 if everything waiting is approved");
    const settings = screen.getByRole("region", { name: "Wise settings" });
    expect(within(settings).getByText("Manual")).toBeInTheDocument();
    expect(screen.getByText(/new destinations wait 72 h/)).toBeInTheDocument();
  });

  it("says Wise is not configured instead of showing an empty rail", async () => {
    apiMocks.fetchAdminWiseStatus.mockResolvedValue({ ok: true, wise: rail({ configured: false }) });
    renderCard();
    expect(await screen.findByTestId("wise-not-configured")).toBeInTheDocument();
    expect(screen.queryByText("Approve")).not.toBeInTheDocument();
  });

  it("approves a payout only after the admin confirms the amount and destination", async () => {
    apiMocks.approveAdminWisePayout.mockResolvedValue({ ok: true, payout: payout({ status: "approved" }) });
    renderCard();

    const row = await screen.findByTestId("wise-payout-7");
    fireEvent.click(within(row).getByRole("button", { name: "Approve" }));
    expect(apiMocks.approveAdminWisePayout).not.toHaveBeenCalled();
    expect(screen.getByText(/\$90\.00 to prov-1 in EUR/)).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Approve payout" }));
    await waitFor(() => expect(apiMocks.approveAdminWisePayout).toHaveBeenCalledWith(7));
  });

  it("releases a payout with no transfer only with the admin's statement that Wise has none", async () => {
    apiMocks.fetchAdminWisePayouts.mockResolvedValue({
      ok: true,
      payouts: [payout({ status: "needs_review", error: "Wise did not answer" })],
    });
    apiMocks.releaseAdminWisePayout.mockResolvedValue({ ok: true, payout: payout({ status: "released" }) });
    renderCard();

    fireEvent.click(await screen.findByRole("button", { name: "Release" }));
    expect(screen.getByText(/found no transfer with the reference XCL-7/)).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Release payout" }));
    await waitFor(() => expect(apiMocks.releaseAdminWisePayout).toHaveBeenCalledWith(7, true));
  });

  it("checks a transfer with Wise and shows the route's refusal", async () => {
    apiMocks.fetchAdminWisePayouts.mockResolvedValue({
      ok: true,
      payouts: [payout({ status: "awaiting_funding", wise_transfer_id: 555, wise_state: "incoming_payment_waiting" })],
    });
    apiMocks.syncAdminWisePayout.mockRejectedValue(
      new apiMocks.ApiError(502, "[object Object]", { detail: { code: "wise_unknown_outcome", message: "Wise did not answer" } }),
    );
    renderCard();

    expect(await screen.findByText(/Wise: incoming payment waiting/)).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Approve" })).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: /Check Wise/ }));
    await waitFor(() => expect(toastMocks.error).toHaveBeenCalledWith("Wise did not answer"));
    expect(apiMocks.syncAdminWisePayout).toHaveBeenCalledWith(7);
  });

  it("links a recipient by provider and Wise recipient id", async () => {
    apiMocks.linkAdminWiseRecipient.mockResolvedValue({
      ok: true,
      changed: true,
      recipient: { display_hint: "EUR account ending in 3000" },
    });
    renderCard();

    const form = await screen.findByTestId("wise-link-recipient");
    fireEvent.change(within(form).getByLabelText("Provider id"), { target: { value: " prov-2 " } });
    fireEvent.change(within(form).getByLabelText("Wise recipient id"), { target: { value: "12.5" } });
    fireEvent.click(within(form).getByRole("button", { name: /Link/ }));
    expect(apiMocks.linkAdminWiseRecipient).not.toHaveBeenCalled();

    fireEvent.change(within(form).getByLabelText("Wise recipient id"), { target: { value: "4242" } });
    fireEvent.click(within(form).getByRole("button", { name: /Link/ }));
    await waitFor(() => expect(apiMocks.linkAdminWiseRecipient).toHaveBeenCalledWith("prov-2", 4242));
    await waitFor(() =>
      expect(toastMocks.success).toHaveBeenCalledWith(
        "Linked EUR account ending in 3000. The provider was emailed and the cool-off started.",
      ),
    );
  });

  it("reads in French, payout states and the approval question included", async () => {
    window.localStorage.setItem("xcelsior-locale", "fr");
    apiMocks.approveAdminWisePayout.mockResolvedValue({ ok: true, payout: payout({ status: "approved" }) });
    apiMocks.batchAdminWisePayouts.mockResolvedValue({ ok: true, created: [], skipped: { "prov-9": "below_minimum" } });
    renderCard();

    expect(await screen.findByText("À ajouter au solde")).toBeInTheDocument();
    expect(screen.getByTestId("wise-top-up")).toHaveTextContent("$140.00 si tout ce qui attend est approuvé");
    const settings = screen.getByRole("region", { name: "Réglages Wise" });
    expect(within(settings).getByText("Manuel")).toBeInTheDocument();
    expect(screen.getByText(/une nouvelle destination attend 72 h/)).toBeInTheDocument();
    const row = screen.getByTestId("wise-payout-7");
    expect(row).toHaveTextContent("En attente d'approbation");
    expect(row).toHaveTextContent("3 revenus");

    fireEvent.click(within(row).getByRole("button", { name: "Approuver" }));
    expect(screen.getByText(/\$90\.00 pour prov-1 en EUR\. Wise crée le virement au prochain passage ; vous le financez dans Wise\./)).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Approuver le versement" }));
    await waitFor(() => expect(toastMocks.success).toHaveBeenCalledWith("Versement n° 7 approuvé."));

    // French counts zero as singular.
    fireEvent.click(screen.getByRole("button", { name: /Regrouper maintenant/ }));
    await waitFor(() =>
      expect(toastMocks.success).toHaveBeenCalledWith("0 versement créé pour approbation, 1 fournisseur ignoré."),
    );
  });
});
