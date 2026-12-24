import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { loadPricing } from "@/app/(marketing)/pricing/rates";

// The pricing page reads the published rate card (owner, 2026-11-23): one
// on-demand rate per GPU model, the same on every host, and only the GPUs the
// live fleet lists. It never falls back to a typed-in list or derives a rate.
// The card carries no reserved rate: reserved rentals are not on sale.

vi.mock("@/lib/locale", () => ({ useLocale: () => ({ t: (key: string) => key }) }));
const mocks = vi.hoisted(() => ({ apiFetch: vi.fn() }));
vi.mock("@/lib/api", () => mocks);

const card = {
  pricing: {
    "RTX 2060": { vram_gb: 6, base_rate_cad: 0.08 },
    "RTX 3060": { vram_gb: 12, base_rate_cad: 0.12 },
    B200: { vram_gb: 192, base_rate_cad: 9.5 },
    H100: { vram_gb: 80, base_rate_cad: 2.6 },
    Mystery: { base_rate_cad: 1 },
  },
};

const inventory = [
  { gpu_model: "RTX 2060", vram_gb: 6, count_total: 1, count_available: 0 },
  { gpu_model: "RTX 3060", vram_gb: 12, count_total: 1, count_available: 1 },
  { gpu_model: "B200", vram_gb: 192, count_total: 1, count_available: 0 },
  { gpu_model: "H100", vram_gb: 80, count_total: 1, count_available: 0 },
];

function backend({ cardOk = true, fleet = inventory as unknown[] } = {}) {
  const fetchMock = vi.fn(async (url: string) => {
    if (url.includes("/api/pricing/reference")) {
      if (!cardOk) throw new Error("offline");
      return { ok: true, json: async () => card };
    }
    return { ok: true, json: async () => ({ inventory: fleet, gpus: [] }) };
  });
  vi.stubGlobal("fetch", fetchMock);
  return fetchMock;
}

afterEach(() => vi.unstubAllGlobals());

describe("pricing rates", () => {
  it("uses the rate card's on-demand rate as published, with no reserved rate", async () => {
    backend();
    const { rows } = await loadPricing();
    const r3060 = rows.find((row) => row.model === "RTX 3060");
    expect(r3060).toEqual({ model: "RTX 3060", vram: 12, onDemand: 0.12 });
    expect(rows.find((row) => row.model === "H100")).toEqual({ model: "H100", vram: 80, onDemand: 2.6 });
    expect(rows.find((row) => row.model === "H100")).not.toHaveProperty("reserved1y");
    // A row without its memory on the card is left out, not guessed at 24 GB.
    expect(rows.some((row) => row.model === "Mystery")).toBe(false);
  });

  it("always lists the GPUs in the live fleet", async () => {
    backend({ fleet: [{ gpu_model: "RTX 3060", vram_gb: 12, count_total: 1, count_available: 1 }] });
    const { rows, fleet } = await loadPricing(2);
    expect(rows.map((row) => row.model)).toEqual(["RTX 3060"]);
    expect(fleet).toEqual({ "RTX 3060": 1 });
  });

  it("keeps busy inventory and never turns the rate card into an empty fleet's inventory", async () => {
    backend({ fleet: [inventory[0]] });
    const busy = await loadPricing();
    expect(busy.rows.map((row) => row.model)).toEqual(["RTX 2060"]);
    expect(busy.fleet).toEqual({ "RTX 2060": 0 });
    backend({ fleet: [] });
    expect((await loadPricing()).rows).toEqual([]);
  });

  it("shows nothing rather than a stand-in list when the card cannot be read", async () => {
    backend({ cardOk: false });
    const result = await loadPricing();
    expect(result.rows).toEqual([]);
    // No rates were read, so the page claims no date for them.
    expect(result.readAt).toBeNull();
  });

  it("says when the rates were read, so answer engines can tell a current price from a stale one", async () => {
    vi.useFakeTimers({ now: new Date("2026-12-24T17:00:00Z"), toFake: ["Date"] });
    try {
      backend();
      expect((await loadPricing()).readAt).toBe("2026-12-24T17:00:00.000Z");
    } finally {
      vi.useRealTimers();
    }
  });
});

describe("host GPU picker", () => {
  beforeEach(() => {
    mocks.apiFetch.mockReset();
    Element.prototype.scrollIntoView = vi.fn();
  });

  function hostBackend(fleet = [{ gpu_model: "RTX 3060", vram_gb: 8, count_total: 1, count_available: 0 }]) {
    mocks.apiFetch.mockImplementation(async (path: string) => path === "/api/pricing/reference"
      ? card : { gpus: [], inventory: fleet });
  }

  it("lists a supported model that nobody hosts yet, and uses measured memory when a machine has it", async () => {
    const { GpuModelSelector } = await import("@/components/ui/gpu-model-selector");
    hostBackend();
    const selected = vi.fn();
    render(<GpuModelSelector value="" onChange={selected} />);
    fireEvent.focus(screen.getByRole("combobox", { name: "GPU model" }));
    await waitFor(() => expect(mocks.apiFetch).toHaveBeenCalled());
    fireEvent.click(await screen.findByRole("option", { name: /RTX 3060/ }));
    expect(selected).toHaveBeenCalledWith({ model: "RTX 3060", vram_gb: 8 });
    fireEvent.focus(screen.getByRole("combobox"));
    expect(screen.getByRole("option", { name: /B200/ })).toBeInTheDocument();
    expect(screen.getByRole("option", { name: /H100/ })).toBeInTheDocument();
    expect(screen.queryByRole("option", { name: /Mystery/ })).toBeNull();
    expect(mocks.apiFetch).toHaveBeenCalledWith("/api/pricing/reference");
    expect(mocks.apiFetch).toHaveBeenCalledWith("/api/v2/gpu/available");
  });

  it("still lists published models when the fleet is empty", async () => {
    const { GpuModelSelector } = await import("@/components/ui/gpu-model-selector");
    hostBackend([]);
    const selected = vi.fn();
    render(<GpuModelSelector value="" onChange={selected} />);
    fireEvent.focus(screen.getByRole("combobox"));
    fireEvent.click(await screen.findByRole("option", { name: /H100/ }));
    expect(selected).toHaveBeenCalledWith({ model: "H100", vram_gb: 80 });
    expect(screen.queryByRole("option", { name: /Mystery/ })).toBeNull();
  });

  it("supports keyboard selection and gives each picker's options valid distinct IDs", async () => {
    const { GpuModelSelector } = await import("@/components/ui/gpu-model-selector");
    hostBackend();
    const selected = vi.fn();
    render(<><GpuModelSelector value="" onChange={selected} /><GpuModelSelector value="" onChange={vi.fn()} /></>);
    const [first, second] = screen.getAllByRole("combobox");
    expect(first.getAttribute("aria-controls")).not.toBe(second.getAttribute("aria-controls"));
    fireEvent.focus(first);
    const option = await screen.findByRole("option", { name: /B200/ });
    expect(first.getAttribute("aria-activedescendant")).toBe(option.id);
    expect(option.id).not.toMatch(/\s/);
    fireEvent.keyDown(first, { key: "Escape" });
    expect(first).toHaveAttribute("aria-expanded", "false");
    fireEvent.keyDown(first, { key: "ArrowDown" });
    fireEvent.keyDown(first, { key: "Enter" });
    expect(selected).toHaveBeenCalledWith({ model: "B200", vram_gb: 192 });
  });

  it("reports a failed load and retries", async () => {
    const { GpuModelSelector } = await import("@/components/ui/gpu-model-selector");
    hostBackend();
    mocks.apiFetch.mockRejectedValueOnce(new Error("offline"));
    render(<GpuModelSelector value="" onChange={vi.fn()} />);
    fireEvent.focus(screen.getByRole("combobox"));
    fireEvent.click(await screen.findByRole("button", { name: "Retry" }));
    expect(await screen.findByRole("option", { name: /RTX 3060/ })).toBeInTheDocument();
    expect(mocks.apiFetch).toHaveBeenCalledTimes(4);
  });
});
