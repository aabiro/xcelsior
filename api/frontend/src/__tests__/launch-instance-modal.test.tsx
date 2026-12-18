import React from "react";
import { describe, it, expect, vi, beforeEach } from "vitest";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";

const apiMocks = vi.hoisted(() => ({
  launchInstance: vi.fn(),
  fetchAvailableGPUs: vi.fn(),
  fetchImageTemplates: vi.fn(),
  listAvailableVolumes: vi.fn(),
  fetchLaunchRate: vi.fn(),
  classifyLaunchError: vi.fn(),
  fetchTrustTiers: vi.fn(async () => ({ ok: true, tiers: [] })),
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
  function rate(gpu_model: string, mode: string, unit_amount_micros: number, whole_machines: { host_id: string; num_gpus: number; region: string; available: boolean }[] = []) {
    return {
      ok: true, currency: "CAD", gpu_model, mode, vram_gb: gpu_model === "RTX 3060" ? 12 : 24,
      form_factor: "PCIe", high_frequency: false, gpu_type_id: 7, tier: "standard", price_book_version: 3,
      unit_amount_micros, rate_per_gpu_cad: unit_amount_micros / 1_000_000,
      whole_machines,
    };
  }

  beforeEach(() => {
    vi.clearAllMocks();
    apiMocks.fetchAvailableGPUs.mockResolvedValue({
      gpus: [{ gpu_model: "RTX 4090", vram_gb: 24, count_available: 2, price_per_hour_cad: 0.55, region: "ca-on", province: "ON" }],
    });
    apiMocks.fetchImageTemplates.mockResolvedValue({ templates: [] });
    apiMocks.fetchLaunchRate.mockImplementation(async (gpu_model: string, mode: string) =>
      rate(gpu_model, mode, 550_000, [{ host_id: "host-two-gpus", num_gpus: 2, region: "ca-on", available: true }]),
    );
    apiMocks.listAvailableVolumes.mockResolvedValue({ volumes: [] });
    apiMocks.launchInstance.mockResolvedValue({
      instance: { job_id: "job-1", status: "queued", docker_image: "nvcr.io/nvidia/pytorch:24.12-py3" },
    });
    apiMocks.classifyLaunchError.mockImplementation((err: Error) => ({ message: err.message }));
  });

  it(
    "launches on demand at the GPU's rate today and sends the rate it showed as the most it pays",
    async () => {
      render(<LaunchInstanceModal open onClose={() => {}} initialGpuModel="RTX 4090" />);

      expect(screen.queryByText(/spot/i)).not.toBeInTheDocument();
      expect(screen.queryByText(/interrupt/i)).not.toBeInTheDocument();
      expect(screen.queryByText(/service tier/i)).not.toBeInTheDocument();
      expect(screen.queryByText(/queue bid/i)).not.toBeInTheDocument();
      expect(screen.queryByText(/premium/i)).not.toBeInTheDocument();

      expect(screen.getByPlaceholderText("docker.io/my-org/my-image:latest")).toHaveValue("nvcr.io/nvidia/pytorch:24.12-py3");

      await waitFor(() => {
        expect(screen.getByRole("button", { name: /^continue$/i })).not.toBeDisabled();
      }, { timeout: 5000 });

      for (const summary of screen.getAllByTestId("launch-total")) {
        expect(summary).toHaveTextContent("$0.55/hr");
      }
      expect(screen.queryByText(/estimated tax/i)).not.toBeInTheDocument();
      expect(screen.getByRole("button", { name: "Close" })).toBeInTheDocument();
      expect(screen.getByText(/Applicable tax is calculated when you add credit/)).toBeInTheDocument();
      expect(screen.getByText(/no host and no other customer can take its GPU away/)).toBeInTheDocument();

      fireEvent.click(screen.getByRole("button", { name: /^continue$/i }));
      expect(screen.queryByText(/spot/i)).not.toBeInTheDocument();

      fireEvent.click(screen.getByRole("button", { name: /launch instance/i }));

      await waitFor(() => {
        expect(apiMocks.launchInstance).toHaveBeenCalledWith(
          expect.objectContaining({ max_rate_micros: 550_000 }),
        );
      });

      const payload = apiMocks.launchInstance.mock.calls[0][0];
      expect(payload.pricing_mode).toBeUndefined();
      expect(payload.whole_machine).toBeUndefined();
      for (const gone of ["tier", "price_id", "service_tier_price_id", "gpu_exclusive_price_id", "queue_bid_units", "queue_bid_price_id", "exclusive_gpu", "max_bid", "priority"]) {
        expect(payload).not.toHaveProperty(gone);
      }
      expect(apiMocks.fetchLaunchRate.mock.calls.every((call) => call[1] === "on_demand")).toBe(true);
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
    const quoteCount = apiMocks.fetchLaunchRate.mock.calls.length;
    fireEvent.change(screen.getByLabelText("GPUs"), { target: { value: "2" } });
    expect(screen.getByTestId("launch-total")).toHaveTextContent("$1.10/hr");
    expect(apiMocks.fetchLaunchRate).toHaveBeenCalledTimes(quoteCount);

    fireEvent.click(screen.getByRole("button", { name: /Models/ }));
    expect(screen.getByTestId("launch-total")).toHaveTextContent("$1.13/hr");
    expect(screen.getByText(/attaching adds no new fee/)).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /^continue$/i }));
    expect(screen.getByTestId("launch-total")).toHaveTextContent("$1.13/hr");
    fireEvent.click(screen.getByRole("button", { name: /launch instance/i }));
    await waitFor(() => expect(apiMocks.launchInstance).toHaveBeenCalledWith(expect.objectContaining({
      num_gpus: 2, volume_ids: ["vol-models"], max_rate_micros: 550_000,
    })));
  });

  it("offers no pricing-mode or tier choice: every GPU is billed at its one published rate", async () => {
    render(<LaunchInstanceModal open onClose={() => {}} />);
    await waitFor(() => expect(screen.getByTestId("launch-total")).toHaveTextContent("$0.55/hr"));
    expect(screen.queryByText("Can your workload handle interruptions?")).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /^spot/i })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /^(standard|premium|dedicated)/i })).not.toBeInTheDocument();
    expect(screen.queryByRole("checkbox", { name: /exclusive/i })).not.toBeInTheDocument();
    expect(screen.queryByText("dash.team.banner_title")).not.toBeInTheDocument();
    fireEvent.change(screen.getByLabelText("GPUs"), { target: { value: "3" } });
    expect(screen.getByTestId("launch-total")).toHaveTextContent("$1.65/hr");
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

  it("rents a whole machine at the per-GPU rate times its GPU count, with no extra charge", async () => {
    render(<LaunchInstanceModal open onClose={() => {}} />);
    await waitFor(() => expect(screen.getByTestId("launch-total")).toHaveTextContent("$0.55/hr"));
    fireEvent.click(screen.getByRole("checkbox", { name: /Rent the whole machine/i }));
    expect(screen.getByTestId("launch-total")).toHaveTextContent("$1.10/hr");
    expect(screen.getByLabelText("GPUs")).toHaveValue(2);
    expect(screen.getByLabelText("GPUs")).toBeDisabled();
    expect(screen.getByLabelText("Machine size")).toHaveValue("2");
    fireEvent.click(screen.getByRole("button", { name: /^continue$/i }));
    expect(screen.getByText("Whole machine")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: /launch instance/i }));
    await waitFor(() => expect(apiMocks.launchInstance).toHaveBeenCalledWith(expect.objectContaining({
      whole_machine: true, num_gpus: 2, max_rate_micros: 550_000,
    })));
  });

  it("reloads the rate when it rose after it was shown, so launching again confirms the new one", async () => {
    apiMocks.launchInstance.mockRejectedValueOnce(new Error("Today's rate is $0.60/hr per GPU"));
    apiMocks.classifyLaunchError.mockImplementation((err: Error) => ({
      message: err.message, status: 409, handled: true, rateChanged: true,
    }));
    render(<LaunchInstanceModal open onClose={() => {}} />);
    await waitFor(() => expect(screen.getByTestId("launch-total")).toHaveTextContent("$0.55/hr"));
    apiMocks.fetchLaunchRate.mockImplementation(async (gpu_model: string, mode: string) => rate(gpu_model, mode, 600_000));
    const quoteCount = apiMocks.fetchLaunchRate.mock.calls.length;
    fireEvent.click(screen.getByRole("button", { name: /^continue$/i }));
    fireEvent.click(screen.getByRole("button", { name: /launch instance/i }));
    await waitFor(() => expect(apiMocks.fetchLaunchRate.mock.calls.length).toBeGreaterThan(quoteCount));
    await waitFor(() => expect(screen.getByTestId("launch-total")).toHaveTextContent("$0.60/hr"));
  });

  it("refuses to launch when the GPU's rate could not be loaded", async () => {
    apiMocks.fetchLaunchRate.mockRejectedValue(new Error("unavailable"));
    render(<LaunchInstanceModal open onClose={() => {}} />);
    expect(await screen.findByText(/could not load this GPU's rate/)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /^continue$/i })).toBeDisabled();
  });

  it("offers the whole machine only for a GPU some machine can be rented whole for, and drops it when the GPU changes", async () => {
    // Each step waits on a rate fetch for the newly chosen model: the default
    // 1 s was enough alone but not in a full run beside ~90 other files.
    const slow = { timeout: 5000 };
    apiMocks.fetchAvailableGPUs.mockResolvedValue({
      gpus: [
        { gpu_model: "RTX 3090", vram_gb: 24, count_available: 1, price_per_hour_cad: 0.55, region: "ca-on", province: "ON" },
        { gpu_model: "RTX 3060", vram_gb: 12, count_available: 1, price_per_hour_cad: 0.14, region: "ca-on", province: "ON" },
      ],
    });
    apiMocks.fetchLaunchRate.mockImplementation(async (gpuModel: string, mode = "on_demand") =>
      gpuModel === "RTX 3060"
        ? rate(gpuModel, mode, 140_000)
        : rate(gpuModel, mode, 550_000, [{ host_id: "host-3090", num_gpus: 2, region: "ca-on", available: true }]),
    );

    render(<LaunchInstanceModal open onClose={() => {}} />);
    await waitFor(() => expect(screen.getByTestId("launch-total")).toHaveTextContent("$0.14/hr"), slow);
    expect(screen.queryByRole("checkbox", { name: /Rent the whole machine/i })).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: /^continue$/i })).toBeEnabled();

    fireEvent.change(screen.getByLabelText("GPU Model"), { target: { value: "RTX 3090" } });
    const wholeMachine = await screen.findByRole("checkbox", { name: /Rent the whole machine/i }, slow);
    fireEvent.click(wholeMachine);
    expect(screen.getByLabelText("GPUs")).toHaveValue(2);

    fireEvent.change(screen.getByLabelText("GPU Model"), { target: { value: "RTX 3060" } });
    // Dropping the whole-machine choice settles after the new rate arrives, so
    // wait for the settled form rather than the first render showing the total.
    await waitFor(() => {
      expect(screen.getByTestId("launch-total")).toHaveTextContent("$0.28/hr");
      expect(screen.queryByRole("checkbox", { name: /Rent the whole machine/i })).not.toBeInTheDocument();
      expect(screen.getByLabelText("GPUs")).toBeEnabled();
      expect(screen.getByRole("button", { name: /^continue$/i })).toBeEnabled();
    }, slow);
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
  it("sends the restart-elsewhere choice only when the renter ticks it", async () => {
    for (const tick of [false, true]) {
      apiMocks.launchInstance.mockClear();
      const { unmount } = render(<LaunchInstanceModal open onClose={() => {}} initialGpuModel="RTX 4090" />);
      const choice = await screen.findByRole("checkbox", { name: /dash\.launch\.restart_elsewhere_label/ });
      expect(choice).not.toBeChecked();
      if (tick) fireEvent.click(choice);
      await waitFor(() => {
        expect(screen.getByRole("button", { name: /^continue$/i })).not.toBeDisabled();
      }, { timeout: 5000 });
      fireEvent.click(screen.getByRole("button", { name: /^continue$/i }));
      fireEvent.click(screen.getByRole("button", { name: /launch instance/i }));
      await waitFor(() => expect(apiMocks.launchInstance).toHaveBeenCalledTimes(1));
      const payload = apiMocks.launchInstance.mock.calls[0][0];
      if (tick) expect(payload.restart_elsewhere_on_host_failure).toBe(true);
      else expect(payload).not.toHaveProperty("restart_elsewhere_on_host_failure", true);
      unmount();
    }
  }, 20000);
});
