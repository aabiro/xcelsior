import React from "react";
import { describe, it, expect, vi, beforeEach } from "vitest";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";

const apiMocks = vi.hoisted(() => ({
  launchInstance: vi.fn(),
  fetchAvailableGPUs: vi.fn(),
  fetchPricingReference: vi.fn(),
  fetchImageTemplates: vi.fn(),
  fetchSpotPrices: vi.fn(),
  listAvailableVolumes: vi.fn(),
  fetchServiceTierCatalog: vi.fn(),
  fetchSpotFeatureStatus: vi.fn(),
  classifyLaunchError: vi.fn(),
  apiFetch: vi.fn(async () => ({ subdivisions: [{ code: "ON", name: "Ontario", region: "ca-on" }] })),
}));

vi.mock("@/lib/api", () => apiMocks);

vi.mock("sonner", () => ({
  toast: { success: vi.fn(), error: vi.fn(), warning: vi.fn() },
}));

vi.mock("next/navigation", () => ({
  useRouter: () => ({ push: vi.fn(), replace: vi.fn() }),
}));

vi.mock("@/lib/auth", () => ({
  useAuth: () => ({
    user: {
      user_id: "u1",
      customer_id: "c1",
      billing_customer_id: "c1",
      team_id: "team1",
      team_name: "Test team",
      team_can_write_instances: true,
    },
  }),
}));

vi.mock("@/lib/locale", () => ({
  useLocale: () => ({ t: (key: string) => key, locale: "en" }),
}));

vi.mock("@/components/InstallBanner", () => ({
  markInstanceLaunched: vi.fn(),
}));

import { LaunchInstanceModal } from "@/components/instances/launch-instance-modal";

describe("LaunchInstanceModal", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    apiMocks.fetchAvailableGPUs.mockResolvedValue({
      gpus: [{ gpu_model: "RTX 4090", vram_gb: 24, count_available: 2, price_per_hour_cad: 0.55, region: "ca-on", province: "ON" }],
    });
    apiMocks.fetchPricingReference.mockResolvedValue({
      reference: [{ gpu_model: "RTX 4090", on_demand_cad: 0.55, spot_cad: 0.22 }],
    });
    apiMocks.fetchImageTemplates.mockResolvedValue({ templates: [] });
    apiMocks.fetchServiceTierCatalog.mockImplementation(async (gpu_model: string, mode: string) => {
      const base = mode === "spot" ? 0.22 : 0.55;
      return {
        gpu_model, mode, vram_gb: 24, base_rate_micros: Math.round(base * 1_000_000), base_rate_per_gpu_cad: base,
        tiers: (["standard", "premium", "dedicated"] as const).map((tier, index) => ({
          tier, label: tier[0].toUpperCase() + tier.slice(1), priority: index + 1,
          stripe_price_id: `price_${tier}_${mode}`, stripe_product_id: "prod_gpu",
          unit_amount_micros: Math.round(base * [1, 1.6, 2.8][index] * 1_000_000),
          base_rate_micros: Math.round(base * 1_000_000),
          tier_addition_micros: Math.round(base * [0, 0.6, 1.8][index] * 1_000_000),
          rate_per_gpu_cad: base * [1, 1.6, 2.8][index], tier_addition_per_gpu_cad: base * [0, 0.6, 1.8][index],
        })),
        gpu_exclusive_addon: { stripe_price_id: "price_gpu_exclusive", unit_amount_micros: Math.round(base * 0.4 * 1_000_000), rate_per_gpu_cad: base * 0.4 },
        queue_bid_unit: {stripe_price_id: "price_queue_bid", unit_amount_micros: 10000},
        queue_bid_policy: {version:"tier-bid-aging-v1",aging_interval_seconds:900,aging_fraction_bps:1000,max_tier_promotion:1},
        physical_hosts: [{ host_id: "host-two-gpus", num_gpus: 2, region: "ca-on", available: true }],
      };
    });
    // The real shape of `/spot-prices`: `prices` is the lookup, `spot_prices`
    // is a **list**. This mock previously sent `spot_prices` as a Record — a
    // shape the route has never returned — so the suite validated the inverted
    // type instead of catching it, and the modal's `spot_prices || prices`
    // chain looked correct here while returning `undefined` in the browser.
    apiMocks.fetchSpotPrices.mockResolvedValue({
      ok: true,
      prices: { "RTX 4090": 0.22 },
      spot_prices: [
        {
          gpu_model: "RTX 4090",
          rate_cad: 0.22,
          spot_cents: 22,
          on_demand_cad: 0.55,
          savings_pct: 60,
          supply: 0,
          demand: 0,
          provider_floor_cents: 0,
          recorded_at: 0,
        },
      ],
    });
    apiMocks.fetchSpotFeatureStatus.mockResolvedValue({ enabled: true, message: null });
    apiMocks.listAvailableVolumes.mockResolvedValue({ volumes: [] });
    apiMocks.launchInstance.mockResolvedValue({
      instance: { job_id: "job-spot-1", status: "queued", docker_image: "nvcr.io/nvidia/pytorch:24.12-py3" },
    });
    apiMocks.classifyLaunchError.mockImplementation((err: Error) => ({ message: err.message }));
  });

  it(
    "shows spot rate with an optional bid and submits pricing_mode=spot",
    async () => {
      render(
        <LaunchInstanceModal
          open
          onClose={() => {}}
          initialGpuModel="RTX 4090"
          initialPricingMode="spot"
        />,
      );

      await waitFor(() => {
        expect(screen.getByText(/Interruptible spot instance/i)).toBeInTheDocument();
      });

      expect(await screen.findByLabelText(/additional queue bid/i)).toHaveValue(0);
      expect(screen.queryByPlaceholderText(/bid/i)).not.toBeInTheDocument();

      expect(screen.getByPlaceholderText("docker.io/my-org/my-image:latest")).toHaveValue("nvcr.io/nvidia/pytorch:24.12-py3");

      await waitFor(() => {
        expect(screen.getByRole("button", { name: /^continue$/i })).not.toBeDisabled();
      }, { timeout: 5000 });

      for (const summary of screen.getAllByTestId("launch-total")) {
        expect(summary).toHaveTextContent("$0.22/hr");
      }
      expect(screen.queryByText(/estimated tax/i)).not.toBeInTheDocument();
      expect(screen.getByRole("button", { name: "Close" })).toBeInTheDocument();
      expect(screen.getByText(/Applicable tax is calculated when you add credit/)).toBeInTheDocument();

      fireEvent.click(screen.getByRole("button", { name: /^continue$/i }));

      await waitFor(() => {
        expect(screen.getByText(/Spot rate of/i)).toBeInTheDocument();
      });


      fireEvent.click(screen.getByRole("button", { name: /launch instance/i }));

      await waitFor(() => {
        expect(apiMocks.launchInstance).toHaveBeenCalledWith(
          expect.objectContaining({
            pricing_mode: "spot",
            tier: "standard",
            service_tier_price_id: "price_standard_spot",
          }),
        );
      });

      const payload = apiMocks.launchInstance.mock.calls[0][0];
      expect(payload).not.toHaveProperty("max_bid");
      expect(payload).not.toHaveProperty("maxBid");
      expect(payload).not.toHaveProperty("priority");
    },
    15000,
  );

  it("updates the total immediately with GPU count and existing volume storage", async () => {
    apiMocks.listAvailableVolumes.mockResolvedValue({ volumes: [{
      volume_id: "vol-models", name: "Models", size_gb: 730,
      monthly_cost_cad: 21.9, price_per_gb_month_cad: 0.03,
    }] });
    render(<LaunchInstanceModal open onClose={() => {}} />);

    await waitFor(() => expect(screen.getByTestId("launch-total")).toHaveTextContent("$0.55/hr"));
    const quoteCount = apiMocks.fetchServiceTierCatalog.mock.calls.length;
    fireEvent.change(screen.getByLabelText("GPUs"), { target: { value: "2" } });
    expect(screen.getByTestId("launch-total")).toHaveTextContent("$1.10/hr");
    expect(apiMocks.fetchServiceTierCatalog).toHaveBeenCalledTimes(quoteCount);

    fireEvent.click(screen.getByRole("button", { name: /Models/ }));
    expect(screen.getByTestId("launch-total")).toHaveTextContent("$1.13/hr");
    expect(screen.getByText(/attaching adds no new fee/)).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /^continue$/i }));
    expect(screen.getByTestId("launch-total")).toHaveTextContent("$1.13/hr");
    fireEvent.click(screen.getByRole("button", { name: /launch instance/i }));
    await waitFor(() => expect(apiMocks.launchInstance).toHaveBeenCalledWith(expect.objectContaining({
      num_gpus: 2, volume_ids: ["vol-models"], tier: "standard", service_tier_price_id: "price_standard_on_demand",
    })));
  });

  it("offers an interruption tradeoff and recomputes the total when pricing mode changes", async () => {
    render(<LaunchInstanceModal open onClose={() => {}} />);
    await waitFor(() => expect(screen.getByTestId("launch-total")).toHaveTextContent("$0.55/hr"));
    expect(screen.getByText("Can your workload handle interruptions?")).toBeInTheDocument();
    expect(screen.getByText("Service Tier")).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /critical/i })).not.toBeInTheDocument();
    expect(screen.queryByText("dash.team.banner_title")).not.toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /^spot/i }));
    await waitFor(() => expect(screen.getByTestId("launch-total")).toHaveTextContent("$0.22/hr"));
    fireEvent.change(screen.getByLabelText("GPUs"), { target: { value: "3" } });
    expect(screen.getByTestId("launch-total")).toHaveTextContent("$0.66/hr");
  });

  it("shows unavailable storage prices rather than counting them as free", async () => {
    apiMocks.listAvailableVolumes.mockResolvedValue({ volumes: [{
      volume_id: "vol-legacy", name: "Legacy data", size_gb: 50,
    }] });
    render(<LaunchInstanceModal open onClose={() => {}} />);
    fireEvent.click(await screen.findByRole("button", { name: /Legacy data/ }));
    expect(screen.getByText("Price unavailable")).toBeInTheDocument();
    expect(screen.getByTestId("launch-total")).toHaveTextContent("Unavailable");
  });

  it("adds a Stripe queue bid immediately for every GPU and pins its Price", async () => {
    render(<LaunchInstanceModal open onClose={() => {}} />);
    await waitFor(() => expect(screen.getByTestId("launch-total")).toHaveTextContent("$0.55/hr"));
    const calls = apiMocks.fetchServiceTierCatalog.mock.calls.length;
    fireEvent.change(screen.getByLabelText(/additional queue bid/i), {target:{value:"0.20"}});
    expect(screen.getByTestId("launch-total")).toHaveTextContent("$0.75/hr");
    fireEvent.change(screen.getByLabelText("GPUs"), {target:{value:"2"}});
    expect(screen.getByTestId("launch-total")).toHaveTextContent("$1.50/hr");
    fireEvent.click(screen.getByRole("button", {name:/^premium/i}));
    expect(screen.getByTestId("launch-total")).toHaveTextContent("$2.16/hr");
    expect(apiMocks.fetchServiceTierCatalog.mock.calls).toHaveLength(calls);
    fireEvent.click(screen.getByRole("button", {name:"Continue"}));
    expect(screen.getByTestId("launch-total")).toHaveTextContent("$2.16/hr");
    fireEvent.click(screen.getByRole("button",{name:/launch instance/i}));
    await waitFor(()=>expect(apiMocks.launchInstance).toHaveBeenCalledWith(expect.objectContaining({queue_bid_units:20,queue_bid_price_id:"price_queue_bid",tier:"premium",num_gpus:2})));
  });

  it("shows no queue bid field and sends no bid when the catalog offers no bid unit", async () => {
    const base = apiMocks.fetchServiceTierCatalog.getMockImplementation()!;
    apiMocks.fetchServiceTierCatalog.mockImplementation(async (...args: unknown[]) => ({...(await base(...args)), queue_bid_unit: null, queue_bid_policy: null}));
    render(<LaunchInstanceModal open onClose={() => {}} />);
    await waitFor(() => expect(screen.getByTestId("launch-total")).toHaveTextContent("$0.55/hr"));
    expect(screen.queryByLabelText(/additional queue bid/i)).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", {name:"Continue"}));
    fireEvent.click(screen.getByRole("button",{name:/launch instance/i}));
    await waitFor(()=>expect(apiMocks.launchInstance).toHaveBeenCalled());
    const body = apiMocks.launchInstance.mock.calls[0][0];
    expect(body.queue_bid_units).toBe(0);
    expect(body.queue_bid_price_id).toBeUndefined();
  });

  it("refuses fractional Stripe bid units and negative bids", async () => {
    render(<LaunchInstanceModal open onClose={() => {}} />);
    await waitFor(() => expect(screen.getByTestId("launch-total")).toHaveTextContent("$0.55/hr"));
    for(const value of ["0.201", "-0.10"]){
      fireEvent.change(screen.getByLabelText(/additional queue bid/i), {target:{value}});
      expect(screen.getByTestId("launch-total")).toHaveTextContent("Unavailable");
      expect(screen.getByRole("button",{name:"Continue"})).toBeDisabled();
    }
  });

  it("adds the Stripe Premium price immediately and offers cheaper GPU-only exclusivity", async () => {
    render(<LaunchInstanceModal open onClose={() => {}} />);
    await waitFor(() => expect(screen.getByTestId("launch-total")).toHaveTextContent("$0.55/hr"));
    const calls = apiMocks.fetchServiceTierCatalog.mock.calls.length;
    fireEvent.click(screen.getByRole("button", { name: /^premium/i }));
    expect(screen.getByTestId("launch-total")).toHaveTextContent("$0.88/hr");
    expect(apiMocks.fetchServiceTierCatalog).toHaveBeenCalledTimes(calls);
    fireEvent.click(screen.getByRole("button", { name: /^standard/i }));
    fireEvent.click(screen.getByRole("checkbox", { name: /Exclusive allocated GPUs/i }));
    expect(screen.getByTestId("launch-total")).toHaveTextContent("$0.77/hr");
  });

  it("Dedicated reserves and prices every GPU on a physical host without an extra GPU-only fee", async () => {
    render(<LaunchInstanceModal open onClose={() => {}} />);
    await waitFor(() => expect(screen.getByTestId("launch-total")).toHaveTextContent("$0.55/hr"));
    fireEvent.click(screen.getByRole("checkbox", { name: /Exclusive allocated GPUs/i }));
    fireEvent.click(screen.getByRole("button", { name: /^dedicated/i }));
    expect(screen.getByTestId("launch-total")).toHaveTextContent("$3.08/hr");
    expect(screen.getByLabelText("GPUs")).toHaveValue(2);
    expect(screen.getByLabelText("GPUs")).toBeDisabled();
    expect(screen.queryByRole("checkbox", { name: /Exclusive allocated GPUs/i })).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: /^continue$/i }));
    fireEvent.click(screen.getByRole("button", { name: /launch instance/i }));
    await waitFor(() => expect(apiMocks.launchInstance).toHaveBeenCalledWith(expect.objectContaining({
      tier: "dedicated", num_gpus: 2, service_tier_price_id: "price_dedicated_on_demand", exclusive_gpu: false,
    })));
  });

  it("refuses to launch when Stripe-backed tier prices could not be loaded", async () => {
    apiMocks.fetchServiceTierCatalog.mockRejectedValue(new Error("unavailable"));
    render(<LaunchInstanceModal open onClose={() => {}} />);
    expect(await screen.findByText(/Unable to load service-tier prices/)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /^continue$/i })).toBeDisabled();
  });

  it("disables Dedicated and falls back to Standard when no qualified physical hosts are available", async () => {
    // Each step waits on a pricing-catalog fetch for the newly chosen model: the
    // default 1 s was enough alone but not in a full run beside ~90 other files.
    const slow = { timeout: 5000 };
    apiMocks.fetchAvailableGPUs.mockResolvedValue({
      gpus: [
        { gpu_model: "RTX 3090", vram_gb: 24, count_available: 1, price_per_hour_cad: 0.55, region: "ca-on", province: "ON" },
        { gpu_model: "RTX 3060", vram_gb: 12, count_available: 1, price_per_hour_cad: 0.14, region: "ca-on", province: "ON" },
      ],
    });
    apiMocks.fetchServiceTierCatalog.mockImplementation(async (gpuModel: string, mode = "on_demand") => ({
      gpu_model: gpuModel,
      vram_gb: gpuModel === "RTX 3060" ? 12 : 24,
      mode,
      currency: "cad",
      base_rate_micros: gpuModel === "RTX 3060" ? 140_000 : 550_000,
      tiers: [
        { tier: "standard", label: "Standard", priority: 1, stripe_price_id: `price_std_${gpuModel}`, unit_amount_micros: gpuModel === "RTX 3060" ? 140_000 : 550_000, tier_addition_micros: 0 },
        { tier: "premium", label: "Premium", priority: 2, stripe_price_id: `price_prem_${gpuModel}`, unit_amount_micros: gpuModel === "RTX 3060" ? 224_000 : 880_000, tier_addition_micros: gpuModel === "RTX 3060" ? 84_000 : 330_000 },
        { tier: "dedicated", label: "Dedicated", priority: 3, stripe_price_id: `price_ded_${gpuModel}`, unit_amount_micros: gpuModel === "RTX 3060" ? 392_000 : 1_540_000, tier_addition_micros: gpuModel === "RTX 3060" ? 252_000 : 990_000 },
      ],
      gpu_exclusive_addon: { stripe_price_id: `price_excl_${gpuModel}`, unit_amount_micros: 56_000 },
      queue_bid_unit: { stripe_price_id: "price_queue_bid", unit_amount_micros: 10_000 },
      physical_hosts: gpuModel === "RTX 3060" ? [] : [{ host_id: "host-3090", num_gpus: 2, region: "ca-on", available: true }],
    }));

    render(<LaunchInstanceModal open onClose={() => {}} />);
    await waitFor(() => expect(screen.getByTestId("launch-total")).toHaveTextContent("$0.14/hr"), slow);
    const dedicatedBtn = screen.getByRole("button", { name: /^dedicated/i });
    expect(dedicatedBtn).toBeDisabled();
    expect(dedicatedBtn).toHaveTextContent("No qualified physical hosts available");
    expect(screen.getByRole("button", { name: /^continue$/i })).toBeEnabled();

    fireEvent.change(screen.getByLabelText("GPU Model"), { target: { value: "RTX 3090" } });
    await waitFor(() => expect(screen.getByRole("button", { name: /^dedicated/i })).toBeEnabled(), slow);
    fireEvent.click(screen.getByRole("button", { name: /^dedicated/i }));
    expect(screen.getByLabelText("GPUs")).toHaveValue(2);

    fireEvent.change(screen.getByLabelText("GPU Model"), { target: { value: "RTX 3060" } });
    await waitFor(() => expect(screen.getByRole("button", { name: /^standard/i })).toHaveAttribute("aria-pressed", "true"), slow);
    expect(screen.getByRole("button", { name: /^dedicated/i })).toBeDisabled();
    expect(screen.getByRole("button", { name: /^continue$/i })).toBeEnabled();
  });

  it("shows a listing's region by name, country first", async () => {
    render(
      <LaunchInstanceModal
        open
        onClose={() => {}}
        listing={{
          host_id: "h",
          gpu_model: "RTX 3060",
          vram_gb: 12,
          price_per_hour_cad: 0.12,
          status: "active",
          region: "ca-on",
        }}
      />,
    );
    expect(await screen.findByText("Canada, Ontario")).toBeInTheDocument();
    expect(screen.queryByText("ca-on")).toBeNull();
  });
});
