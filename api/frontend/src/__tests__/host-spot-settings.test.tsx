import { describe, it, expect, vi, beforeEach } from "vitest";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import type { Host } from "@/lib/api";

const apiMocks = vi.hoisted(() => ({
  fetchHostSpotPreview: vi.fn(),
  updateHostSpotSettings: vi.fn(),
}));

vi.mock("@/lib/api", () => apiMocks);
vi.mock("@/lib/locale", () => ({ useLocale: () => ({ t: (key: string) => key }) }));
vi.mock("sonner", () => ({ toast: { success: vi.fn(), error: vi.fn() } }));

import { HostSpotSettings } from "@/components/hosts/host-spot-settings";
import { hostingProgress } from "@/lib/hosting";

const preview = {
  gpu_model: "RTX 2060",
  suggested_min_cents: 3,
  spot_min_cents: 0,
  live_spot_cad: 0.03,
  on_demand_cad: 0.08,
  effective_spot_cad: 0.03,
  savings_pct: 62.5,
};

function host(overrides: Partial<Host> = {}): Host {
  return {
    host_id: "aaryn-tuf-rtx2060",
    gpu_model: "RTX 2060",
    gpu_count: 1,
    spot_enabled: true,
    spot_gpu_slots: 1,
    spot_min_cents: 0,
    status: "active",
    ...overrides,
  } as Host;
}

describe("HostSpotSettings", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    apiMocks.fetchHostSpotPreview.mockResolvedValue({ ok: true, host_id: "h", spot_preview: preview });
  });

  it("shows the platform's rates and asks the host for no price", async () => {
    render(<HostSpotSettings host={host()} />);
    expect(await screen.findByText("$0.03")).toBeInTheDocument();
    expect(screen.getByText("$0.08/hr on-demand")).toBeInTheDocument();
    expect(screen.queryByText(/floor/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/Interruptible workloads/)).not.toBeInTheDocument();
    expect(screen.getByTestId("spot-rates-note")).toHaveTextContent("Xcelsior sets both rates");
  });

  it("reads Saved until something changes, then saves only the choice", async () => {
    const updated = host({ spot_enabled: false });
    apiMocks.updateHostSpotSettings.mockResolvedValue({ ok: true, host: updated, spot_preview: preview });
    const onUpdated = vi.fn();
    render(<HostSpotSettings host={host()} onUpdated={onUpdated} />);

    const saved = screen.getByRole("button", { name: /Saved/ });
    expect(saved).toBeDisabled();
    fireEvent.click(screen.getByRole("button", { name: /Take spot jobs/ }));
    const save = screen.getByRole("button", { name: /Save spot settings/ });
    expect(save).toBeEnabled();
    fireEvent.click(save);

    await waitFor(() =>
      expect(apiMocks.updateHostSpotSettings).toHaveBeenCalledWith("aaryn-tuf-rtx2060", {
        spot_enabled: false,
        spot_gpu_slots: 1,
      }),
    );
    await waitFor(() => expect(onUpdated).toHaveBeenCalledWith(updated));
    expect(screen.getByRole("button", { name: /Saved/ })).toBeDisabled();
  });

  it("asks how many GPUs only on a machine with more than one", () => {
    const { rerender } = render(<HostSpotSettings host={host()} />);
    expect(screen.queryByText("GPUs open to spot jobs")).not.toBeInTheDocument();
    rerender(<HostSpotSettings host={host({ host_id: "big", gpu_count: 4, spot_gpu_slots: 4 })} />);
    expect(screen.getByText("GPUs open to spot jobs")).toBeInTheDocument();
  });
});

describe("hostingProgress", () => {
  it("lists machines in the same order whatever order the API sent", () => {
    const a = host({ host_id: "tower-rtx3060", hostname: "tower rtx3060", admitted: true } as Partial<Host>);
    const b = host({ host_id: "aaryn-tuf-rtx2060", hostname: "aaryn tuf rtx2060", admitted: true } as Partial<Host>);
    const first = hostingProgress([a, b]).verified.map((h) => h.host_id);
    const second = hostingProgress([b, a]).verified.map((h) => h.host_id);
    expect(first).toEqual(["aaryn-tuf-rtx2060", "tower-rtx3060"]);
    expect(second).toEqual(first);
  });
});
