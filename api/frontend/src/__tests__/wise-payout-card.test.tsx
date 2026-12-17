import { describe, it, expect, vi, beforeEach } from "vitest";
import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import type { ProviderWiseStatus, WiseRequirementField, WiseRequirementType } from "@/lib/api";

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
    fetchWiseBankRequirements: vi.fn(),
    refreshWiseBankRequirements: vi.fn(),
    setWiseBankRecipient: vi.fn(),
  };
});

vi.mock("@/lib/api", () => apiMocks);
vi.mock("sonner", () => ({ toast: { success: vi.fn(), error: vi.fn(), info: vi.fn() } }));
vi.mock("next/navigation", () => ({
  useRouter: () => ({ push: vi.fn(), replace: vi.fn(), refresh: vi.fn() }),
  usePathname: () => "/dashboard/earnings",
}));

import { WisePayoutCard } from "@/components/providers/wise-payout-card";
import { LocaleProvider } from "@/lib/locale";

function renderCard() {
  return render(
    <LocaleProvider>
      <WisePayoutCard providerId="prov-1" />
    </LocaleProvider>,
  );
}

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

function field(overrides: Partial<WiseRequirementField> & { key: string; name: string }): WiseRequirementField {
  return {
    type: "text",
    required: true,
    refreshRequirementsOnChange: false,
    displayFormat: null,
    example: null,
    minLength: null,
    maxLength: null,
    validationRegexp: null,
    valuesAllowed: null,
    ...overrides,
  };
}

/** Wise's account requirements for EUR, cleaned as the server returns them. */
function eurTypes(withState = false): WiseRequirementType[] {
  const address = [
    field({
      key: "address.country",
      name: "Country",
      type: "select",
      refreshRequirementsOnChange: true,
      valuesAllowed: [
        { key: "DE", name: "Germany" },
        { key: "US", name: "United States" },
      ],
    }),
  ];
  if (withState) {
    address.push(field({ key: "address.state", name: "State", type: "select", valuesAllowed: [{ key: "NY", name: "New York" }] }));
  }
  return [
    {
      type: "iban",
      title: "IBAN",
      usageInfo: null,
      fields: [
        {
          name: "Recipient type",
          group: [
            field({
              key: "legalType",
              name: "Recipient type",
              type: "select",
              refreshRequirementsOnChange: true,
              valuesAllowed: [
                { key: "PRIVATE", name: "Person" },
                { key: "BUSINESS", name: "Business" },
              ],
            }),
          ],
        },
        {
          name: "IBAN",
          group: [
            field({
              key: "IBAN",
              name: "IBAN",
              example: "DE89370400440532013000",
              validationRegexp: "^[a-zA-Z]{2}[a-zA-Z0-9 ]{12,40}$",
            }),
          ],
        },
        { name: "Address", group: address },
      ],
    },
  ];
}

describe("WisePayoutCard", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    window.localStorage.clear();
  });

  it("shows the Wise mark, the queue and that support sets the destination", async () => {
    apiMocks.fetchWiseProvider.mockResolvedValue(status({ enabled: false }));
    renderCard();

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
    renderCard();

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
    renderCard();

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
    renderCard();
    expect(await screen.findByText("Network down")).toBeInTheDocument();
  });

  it("builds the bank form from Wise's fields and asks again when an answer changes it", async () => {
    apiMocks.fetchWiseProvider.mockResolvedValue(status({ bank_details: true, currencies: ["CAD", "EUR"] }));
    apiMocks.fetchWiseBankRequirements.mockResolvedValue({ ok: true, currency: "EUR", types: eurTypes() });
    apiMocks.refreshWiseBankRequirements.mockResolvedValue({ ok: true, currency: "EUR", types: eurTypes(true) });
    renderCard();

    await screen.findByTestId("wise-bank-form");
    fireEvent.change(screen.getByLabelText("Currency you receive"), { target: { value: "EUR" } });
    await screen.findByLabelText("IBAN");
    expect(apiMocks.fetchWiseBankRequirements).toHaveBeenLastCalledWith("prov-1", "EUR", "en");
    expect(screen.queryByLabelText("State")).not.toBeInTheDocument();

    fireEvent.change(screen.getByLabelText("Account holder's full name"), { target: { value: "Pat Provider" } });
    fireEvent.change(screen.getByLabelText("Recipient type"), { target: { value: "PRIVATE" } });
    fireEvent.change(screen.getByLabelText("Country"), { target: { value: "US" } });

    // Country is marked as changing the form: Wise is asked again with the answers so far.
    await waitFor(() =>
      expect(apiMocks.refreshWiseBankRequirements).toHaveBeenLastCalledWith("prov-1", {
        currency: "EUR",
        type: "iban",
        account_holder_name: "Pat Provider",
        details: { legalType: "PRIVATE", "address.country": "US" },
        lang: "en",
      }),
    );
    expect(await screen.findByLabelText("State")).toBeInTheDocument();
  });

  it("checks Wise's rules before sending and shows Wise's refusal on the field it names", async () => {
    apiMocks.fetchWiseProvider.mockResolvedValue(status({ bank_details: true, currencies: ["EUR"] }));
    apiMocks.fetchWiseBankRequirements.mockResolvedValue({ ok: true, currency: "EUR", types: eurTypes() });
    apiMocks.refreshWiseBankRequirements.mockResolvedValue({ ok: true, currency: "EUR", types: eurTypes() });
    apiMocks.setWiseBankRecipient.mockRejectedValue(
      new apiMocks.ApiError(422, "[object Object]", {
        detail: {
          code: "invalid_bank_details",
          message: "Wise could not accept these bank details. Check the highlighted fields.",
          field_errors: [{ path: "IBAN", code: "NOT_VALID", message: "Please specify a valid IBAN." }],
        },
      }),
    );
    renderCard();

    await screen.findByLabelText("IBAN");
    fireEvent.change(screen.getByLabelText("Account holder's full name"), { target: { value: "Pat Provider" } });
    fireEvent.change(screen.getByLabelText("IBAN"), { target: { value: "not an iban!" } });
    fireEvent.click(screen.getByRole("button", { name: "Save bank account" }));

    // The format and the unanswered required fields are caught here, before Wise is called.
    expect(await screen.findByText("IBAN is not in the expected format")).toBeInTheDocument();
    expect(screen.getByText("Recipient type is required")).toBeInTheDocument();
    expect(apiMocks.setWiseBankRecipient).not.toHaveBeenCalled();

    fireEvent.change(screen.getByLabelText("IBAN"), { target: { value: "DE89370400440532013000" } });
    fireEvent.change(screen.getByLabelText("Recipient type"), { target: { value: "PRIVATE" } });
    fireEvent.change(screen.getByLabelText("Country"), { target: { value: "DE" } });
    // Saving waits while Wise is asked for the fields these answers lead to.
    await waitFor(() => expect(screen.getByRole("button", { name: "Save bank account" })).toBeEnabled());
    fireEvent.click(screen.getByRole("button", { name: "Save bank account" }));

    await waitFor(() =>
      expect(apiMocks.setWiseBankRecipient).toHaveBeenCalledWith("prov-1", {
        currency: "EUR",
        type: "iban",
        account_holder_name: "Pat Provider",
        details: { legalType: "PRIVATE", IBAN: "DE89370400440532013000", "address.country": "DE" },
        lang: "en",
      }),
    );
    expect(await screen.findByText("Please specify a valid IBAN.")).toBeInTheDocument();
    expect(screen.getByTestId("wise-bank-error")).toHaveTextContent("Check the highlighted fields");
  });

  it("offers to change a bank account and can be cancelled", async () => {
    apiMocks.fetchWiseProvider.mockResolvedValue(
      status({
        bank_details: true,
        recipient: {
          target_currency: "EUR",
          recipient_type: "iban",
          display_hint: "EUR account ending in 3000",
          status: "active",
          payouts_enabled_after: "2026-12-11T09:00:00Z",
          updated_at: "2026-12-08T09:00:00Z",
          payable: true,
        },
      }),
    );
    apiMocks.fetchWiseBankRequirements.mockResolvedValue({ ok: true, currency: "CAD", types: eurTypes() });
    renderCard();

    fireEvent.click(await screen.findByRole("button", { name: /Change bank account/ }));
    expect(await screen.findByText(/A new bank account replaces EUR account ending in 3000/)).toBeInTheDocument();
    await screen.findByTestId("wise-bank-form");
    fireEvent.click(screen.getByRole("button", { name: "Cancel" }));
    expect(await screen.findByTestId("wise-destination")).toHaveTextContent("EUR account ending in 3000");
  });

  it("uses Wise's own name field when Wise lists one, and asks person or business when Wise does not", async () => {
    const gbp: WiseRequirementType[] = [
      {
        type: "sort_code",
        title: "Local bank account",
        usageInfo: null,
        fields: [
          {
            name: "Full Name",
            group: [field({ key: "accountHolderName", name: "Full Name", minLength: 2, maxLength: 140 })],
          },
          {
            name: "UK sort code",
            group: [
              field({
                key: "sortCode",
                name: "UK sort code",
                example: "40-30-20",
                minLength: 6,
                maxLength: 8,
                validationRegexp: "^\\d{2}-?\\d{2}-?\\d{2}$",
              }),
            ],
          },
          {
            name: "Bank",
            group: [
              field({
                key: "bankCode",
                name: "Bank",
                type: "select",
                required: false,
                valuesAllowed: [
                  { key: "", name: "Choose recipient bank" },
                  { key: "BARC", name: "Barclays" },
                ],
              }),
            ],
          },
        ],
      },
    ];
    apiMocks.fetchWiseProvider.mockResolvedValue(status({ bank_details: true, currencies: ["GBP"] }));
    apiMocks.fetchWiseBankRequirements.mockResolvedValue({ ok: true, currency: "GBP", types: gbp });
    apiMocks.setWiseBankRecipient.mockResolvedValue({ ok: true, changed: true, recipient: {} });
    renderCard();

    await screen.findByLabelText("Full Name");
    // One name box, Wise's, not a second one of our own.
    expect(screen.queryByLabelText("Account holder's full name")).not.toBeInTheDocument();
    // Wise's empty placeholder is not offered as a bank.
    expect(within(screen.getByLabelText("Bank")).getAllByRole("option").map((o) => o.textContent)).toEqual([
      "Choose…",
      "Barclays",
    ]);
    fireEvent.change(screen.getByLabelText("Full Name"), { target: { value: "Pat Provider" } });
    fireEvent.change(screen.getByLabelText("UK sort code"), { target: { value: "40-30-20" } });
    fireEvent.change(screen.getByLabelText("Recipient type"), { target: { value: "BUSINESS" } });
    fireEvent.click(screen.getByRole("button", { name: "Save bank account" }));

    await waitFor(() =>
      expect(apiMocks.setWiseBankRecipient).toHaveBeenCalledWith("prov-1", {
        currency: "GBP",
        type: "sort_code",
        account_holder_name: "Pat Provider",
        details: { legalType: "BUSINESS", sortCode: "40-30-20" },
        lang: "en",
      }),
    );
  });

  it("reads in French, and asks Wise for its field names in French", async () => {
    window.localStorage.setItem("xcelsior-locale", "fr");
    apiMocks.fetchWiseProvider.mockResolvedValue(status({ enabled: false }));
    const { unmount } = renderCard();

    expect(await screen.findByText(/destinations Wise sont configurées par le soutien Xcelsior/)).toBeInTheDocument();
    expect(screen.getByTestId("wise-support-setup")).toHaveTextContent("support@xcelsior.ca");
    expect(screen.getByTestId("wise-queued")).toHaveTextContent("En file d'attente pour Wise : $20.48 CAD pour 4 tâches");
    expect(screen.getByText(/virements Wise sont suspendus/)).toBeInTheDocument();
    unmount();

    apiMocks.fetchWiseProvider.mockResolvedValue(status({ bank_details: true, currencies: ["EUR"] }));
    apiMocks.fetchWiseBankRequirements.mockResolvedValue({
      ok: true,
      currency: "EUR",
      types: [{ ...eurTypes()[0], fields: eurTypes()[0].fields.slice(1) }],
    });
    renderCard();

    // Wise's form had no person-or-business question here, so ours is asked, in French.
    const legal = await screen.findByLabelText("Type de destinataire");
    expect(within(legal).getAllByRole("option").map((o) => o.textContent)).toEqual([
      "Choisir…",
      "Particulier",
      "Entreprise",
    ]);
    expect(apiMocks.fetchWiseBankRequirements).toHaveBeenLastCalledWith("prov-1", "EUR", "fr");
    fireEvent.change(screen.getByLabelText("Nom complet du titulaire du compte"), { target: { value: "Pat" } });
    fireEvent.change(screen.getByLabelText("IBAN"), { target: { value: "pas un iban" } });
    fireEvent.click(screen.getByRole("button", { name: "Enregistrer le compte bancaire" }));
    expect(await screen.findByText("IBAN : format inattendu")).toBeInTheDocument();
    expect(screen.getByText("Type de destinataire : champ obligatoire")).toBeInTheDocument();
    expect(screen.getByTestId("wise-bank-error")).toHaveTextContent("Vérifiez les champs en surbrillance.");
    expect(apiMocks.setWiseBankRecipient).not.toHaveBeenCalled();
  });
});
