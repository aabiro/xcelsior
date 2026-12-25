import { beforeEach, describe, expect, it, vi } from "vitest";
import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import fixture from "./fixtures/billing-settings.json";
import {
  type ConfigHistoryEntry,
  type ConfigPreview,
  type PricingConfigState,
  type SettingCatalogItem,
  entryText,
  formatSetting,
} from "@/lib/pricing-settings";

// What the server sends, written from the code and the test database
// (api/scripts/write_settings_page_fixture.py; a Python test fails when it is stale).
const catalog = fixture.catalog as SettingCatalogItem[];
const config = fixture.config as PricingConfigState["in_force"];
const preview = fixture.preview as unknown as ConfigPreview;
const history = fixture.history as unknown as ConfigHistoryEntry[];
const byName = Object.fromEntries(catalog.map((item) => [item.setting, item]));
// The one change the fixture's preview is of, chosen by the script from the rules.
const [PREVIEWED, VALUE] = Object.entries(fixture.previewed)[0] as [string, number];
const ITEM = byName[PREVIEWED];
const TYPED = entryText(ITEM.edited_as, VALUE);
const STATE: PricingConfigState = {
  ok: true,
  live_book: 1,
  in_force: config,
  waiting: null,
  next_publish_at: preview.takes_effect_at,
  next_publish_config_version: config.config_version,
  catalog,
};

const toast = vi.hoisted(() => ({ error: vi.fn(), success: vi.fn() }));
vi.mock("sonner", () => ({ toast }));

const calls = vi.hoisted(() => ({
  fetchPricingConfig: vi.fn(),
  fetchPricingConfigHistory: vi.fn(),
  fetchPriceBookGpuTypes: vi.fn(),
  previewPricingConfig: vi.fn(),
  savePricingConfig: vi.fn(),
}));
vi.mock("@/lib/api", async (importOriginal) => ({ ...(await importOriginal<typeof import("@/lib/api")>()), ...calls }));

import { ApiError } from "@/lib/api";
import AdminBillingSettingsPage from "@/app/(dashboard)/dashboard/admin/billing-settings/page";

const row = (setting: string) => {
  const found = document.querySelector(`[data-setting="${setting}"]`);
  if (!found) throw new Error(`${setting} is not on the page`);
  return within(found as HTMLElement);
};

beforeEach(() => {
  vi.clearAllMocks();
  calls.fetchPricingConfig.mockResolvedValue(STATE);
  calls.fetchPricingConfigHistory.mockResolvedValue({ ok: true, configs: history });
  calls.fetchPriceBookGpuTypes.mockResolvedValue({ ok: true, gpu_types: [] });
  calls.previewPricingConfig.mockResolvedValue({ ok: true, saved: false, preview });
  calls.savePricingConfig.mockResolvedValue({ ok: true, saved: true, config_version: config.config_version + 1, preview });
});

async function open() {
  render(<AdminBillingSettingsPage />);
  await screen.findByTestId("config-status");
}

describe("the billing settings page", () => {
  it("shows every setting with its value and the limits the server enforces", async () => {
    await open();
    for (const item of catalog) row(item.setting).getByText(item.label);
    expect(row("payout_minimum_micros").getByText(/allowed: \$12\.00 to \$20\.00, in steps of \$0\.01/)).toBeInTheDocument();
    expect(row("min_credit_purchase_micros").getByText(/allowed: \$0\.01 to \$10,000\.00/)).toBeInTheDocument();
    expect(row("take_rate_bp").getByText(/In force: 20%/)).toBeInTheDocument();
    expect(row("ceiling_ratio_bp").getByText(/In force: 1\.2×/)).toBeInTheDocument();
    expect(within(screen.getByTestId("config-status")).getByText(`Config ${config.config_version}`)).toBeInTheDocument();
  });

  it("refuses a value outside its range in the rule's own words, before asking the server", async () => {
    await open();
    fireEvent.change(row("payout_minimum_micros").getByLabelText("Smallest withdrawal"), { target: { value: "25" } });
    expect(row("payout_minimum_micros").getByRole("alert")).toHaveTextContent(
      /"Smallest withdrawal" is from \$12 to \$20 \(owner decision 6\)/,
    );
    expect(screen.getByRole("button", { name: "Preview" })).toBeDisabled();
    fireEvent.change(row("payout_minimum_micros").getByLabelText("Smallest withdrawal"), { target: { value: "15.005" } });
    expect(row("payout_minimum_micros").getByRole("alert")).toHaveTextContent(/is whole cents/);
    expect(calls.previewPricingConfig).not.toHaveBeenCalled();
  });

  it("previews the change, then saves exactly what was previewed with a reason", async () => {
    await open();
    fireEvent.change(row(PREVIEWED).getByLabelText(ITEM.label), { target: { value: TYPED } });
    fireEvent.click(screen.getByRole("button", { name: "Preview" }));
    const shown = within(await screen.findByTestId("config-preview"));
    expect(calls.previewPricingConfig).toHaveBeenCalledWith(fixture.previewed);
    const line = shown.getByText(ITEM.label).closest("tr")!;
    expect(line).toHaveTextContent(formatSetting(ITEM.edited_as, config[PREVIEWED]));
    expect(line).toHaveTextContent(formatSetting(ITEM.edited_as, VALUE));

    const save = shown.getByRole("button", { name: "Save as a new config" });
    expect(save).toBeDisabled();
    fireEvent.change(shown.getByLabelText("Why this change"), { target: { value: "  owner decision: a new minimum  " } });
    fireEvent.click(save);
    await waitFor(() =>
      expect(calls.savePricingConfig).toHaveBeenCalledWith(fixture.previewed, preview.based_on, "owner decision: a new minimum"),
    );
    await waitFor(() => expect(toast.success).toHaveBeenCalled());
    expect(calls.fetchPricingConfig).toHaveBeenCalledTimes(2);
  });

  it("lists as moving only the prices a customer sees change, and counts the rest", async () => {
    const at = (list_rate_micros: number, payout_topup_micros = 0) => ({
      list_rate_micros,
      base_rate_micros: list_rate_micros,
      payout_topup_micros,
      set_by_hand: false,
      carried_over: false,
      floor_micros: 1,
      ceiling_micros: 9_000_000,
    });
    calls.previewPricingConfig.mockResolvedValue({
      ok: true,
      saved: false,
      preview: {
        ...preview,
        price_rows: [
          { gpu_type_id: 1, tier: "standard", in_force: at(500_000), new: at(550_000) },
          { gpu_type_id: 2, tier: "standard", in_force: at(700_000), new: at(700_000, 20_000) },
          { gpu_type_id: 3, tier: "standard", in_force: null, new: at(900_000) },
        ],
      },
    });
    await open();
    fireEvent.change(row(PREVIEWED).getByLabelText(ITEM.label), { target: { value: TYPED } });
    fireEvent.click(screen.getByRole("button", { name: "Preview" }));
    const shown = within(await screen.findByTestId("config-preview"));
    expect(shown.getByText("GPU type 1").closest("tr")).toHaveTextContent("$0.55/hr");
    expect(shown.getByText("GPU type 3").closest("tr")).toHaveTextContent("Not priced");
    expect(shown.queryByText("GPU type 2")).toBeNull();
    expect(shown.getByText("1 other price stays the same, with new limits or a new host payout.")).toBeInTheDocument();
  });

  it("drops a preview the moment the change differs from it", async () => {
    await open();
    const field = row("payout_minimum_micros").getByLabelText("Smallest withdrawal");
    fireEvent.change(field, { target: { value: "15" } });
    fireEvent.click(screen.getByRole("button", { name: "Preview" }));
    await screen.findByTestId("config-preview");
    fireEvent.change(field, { target: { value: "16" } });
    expect(screen.queryByTestId("config-preview")).toBeNull();
    expect(calls.savePricingConfig).not.toHaveBeenCalled();
  });

  it("reads the settings again and asks for a new preview when a config was saved since", async () => {
    calls.savePricingConfig.mockRejectedValueOnce(
      new ApiError(409, `pricing config ${config.config_version + 1} was added after config ${config.config_version}; preview the change again`),
    );
    await open();
    fireEvent.change(row("payout_minimum_micros").getByLabelText("Smallest withdrawal"), { target: { value: "15" } });
    fireEvent.click(screen.getByRole("button", { name: "Preview" }));
    const shown = within(await screen.findByTestId("config-preview"));
    fireEvent.change(shown.getByLabelText("Why this change"), { target: { value: "a $15 minimum" } });
    fireEvent.click(shown.getByRole("button", { name: "Save as a new config" }));
    await waitFor(() => expect(toast.error).toHaveBeenCalledWith(expect.stringMatching(/preview the change again/)));
    expect(screen.queryByTestId("config-preview")).toBeNull();
    expect(calls.fetchPricingConfig).toHaveBeenCalledTimes(2);
    // The edit is kept, to preview over the newer config.
    expect(row("payout_minimum_micros").getByLabelText("Smallest withdrawal")).toHaveValue("15");
  });

  it("shows the server's refusal, with labels for config names", async () => {
    calls.previewPricingConfig.mockRejectedValueOnce(
      new ApiError(422, "quiet_below_bp is below busy_above_bp, which is at most 10000"),
    );
    await open();
    fireEvent.change(row("quiet_below_bp").getByLabelText("Quiet below"), { target: { value: "90" } });
    fireEvent.click(screen.getByRole("button", { name: "Preview" }));
    expect(await screen.findByRole("alert")).toHaveTextContent(/"Quiet below" is below "Busy above", which is at most 10000/);
    expect(screen.queryByTestId("config-preview")).toBeNull();
  });

  it("lists who saved each recent config, why, and what it changed", async () => {
    await open();
    const past = within(screen.getByTestId("config-history"));
    for (const entry of history) {
      past.getByText(`Config ${entry.config_version}`);
      past.getByText(entry.reason);
    }
    const changes = history.flatMap((entry) => Object.entries(entry.changed ?? {}));
    expect(changes.length).toBeGreaterThan(0);
    for (const [setting, { before, after }] of changes) {
      const item = byName[setting];
      const line = `${item.label}: ${formatSetting(item.edited_as, before)} → ${formatSetting(item.edited_as, after)}`;
      expect(past.getAllByText(line).length).toBeGreaterThan(0);
    }
  });

  it("sends a table setting whole, with the one entry changed", async () => {
    await open();
    fireEvent.change(row("multipliers_bp").getByLabelText("Tier multipliers: pro"), { target: { value: "1.3" } });
    fireEvent.click(screen.getByRole("button", { name: "Preview" }));
    await waitFor(() => expect(calls.previewPricingConfig).toHaveBeenCalled());
    const multipliers = config.multipliers_bp as Record<string, number>;
    expect(calls.previewPricingConfig).toHaveBeenCalledWith({ multipliers_bp: { ...multipliers, pro: 13_000 } });
  });
});
