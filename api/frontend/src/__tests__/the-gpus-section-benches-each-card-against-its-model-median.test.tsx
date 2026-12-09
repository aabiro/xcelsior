import { describe, it, expect, vi, beforeEach } from "vitest";
import { fireEvent, render, screen, within } from "@testing-library/react";
import type { GpuBench, Pod, PodGpu, PublicProfile } from "@/lib/profile-api";

const api = vi.hoisted(() => ({ pod: vi.fn(), bench: vi.fn() }));

vi.mock("@/lib/profile-api", () => ({ profileApi: api }));
vi.mock("@/lib/locale", async () => (await import("./_profile-sections")).localeModule());
vi.mock("next/link", () => ({
  default: ({ href, children, ...rest }: { href: string; children: React.ReactNode }) => (
    <a href={href} {...rest}>
      {children}
    </a>
  ),
}));

import GpusSection, { HOSTING_PATH } from "@/features/profile/gpus/GpusSection";
import { makeProfile } from "./_profile-sections";

function gpu(id: string, state: PodGpu["state"] = "idle", over: Partial<PodGpu> = {}): PodGpu {
  return {
    gpu_device_id: id,
    host_id: "host-1",
    model: `RTX ${id.toUpperCase()}`,
    vram_gb: 24,
    host_name: "tower",
    state,
    busy_since: null,
    mine: false,
    pause_pending: false,
    checks_passed: state === "verify" ? 3 : 7,
    checks_total: 7,
    verified_at: state === "verify" ? null : "2026-12-01T00:00:00Z",
    benched_at: state === "verify" ? null : "2026-12-02T00:00:00Z",
    rate_micros_per_hour: { on_demand: 490_000, spot: null },
    notify_requested: false,
    ...over,
  };
}

function makePod(bays: (string | null)[], gpus: PodGpu[], tray: string[] = []): Pod {
  return {
    bays,
    tray,
    gpus: Object.fromEntries(gpus.map((g) => [g.gpu_device_id, g])),
    count: bays.filter(Boolean).length,
    level: 2,
    host: { online: true, last_report_at: null, hold: false, free_gpus: 1, pod_count: 2 },
  };
}

function bench(over: Partial<GpuBench> = {}): GpuBench {
  return {
    gpu_device_id: "a",
    title: "GeForce RTX A",
    ran_at: "2026-12-02T00:00:00Z",
    bench_version: "1.4",
    allocatable_vram_gb: 23.6,
    sustained_clock_mhz: 2610.4,
    peak_temp_c: 71.2,
    thermal_throttle_pct: 0,
    perf: {
      fp16_tflops: { value: 165, median: 150 },
      memory_bandwidth_gbps: { value: 900, median: 1000 },
      pcie_h2d_gbps: { value: 24.1, median: null },
    },
    system: { pcie: "PCIe 4.0 ×16", cpu: "Ryzen 9 5950X", ram_gb: 128, disk: null, network: null },
    ...over,
  };
}

let n = 0;
function profile(over: Partial<PublicProfile> = {}): PublicProfile {
  n += 1;
  return makeProfile({ handle: `osprey${n}`, ...over });
}

beforeEach(() => {
  vi.clearAllMocks();
});

describe("the GPUs section shows one card per GPU", () => {
  it("shows a visitor the racked cards only, and the owner their tray and where to add one", async () => {
    api.pod.mockResolvedValue(makePod(["a", "b", null, null], [gpu("a"), gpu("b", "busy"), gpu("t")], ["t"]));
    api.bench.mockResolvedValue(bench());
    const { unmount } = render(<GpusSection profile={profile()} />);
    expect(await screen.findByTestId("gpu-card-a")).toBeInTheDocument();
    expect(screen.getByTestId("gpu-card-b")).toBeInTheDocument();
    expect(screen.queryByTestId("gpu-card-t")).toBeNull();
    expect(screen.queryByTestId("add-gpu")).toBeNull();
    unmount();

    render(<GpusSection profile={profile({ is_owner: true })} />);
    expect(await screen.findByTestId("gpu-card-t")).toBeInTheDocument();
    expect(screen.getByTestId("add-gpu")).toHaveAttribute("href", HOSTING_PATH);
  });

  it("renders nothing for a member who does not host", () => {
    const { container } = render(<GpusSection profile={profile({ host: null })} />);
    expect(container).toBeEmptyDOMElement();
    expect(api.pod).not.toHaveBeenCalled();
  });
});

describe("the selected card's bench", () => {
  it("shows the measured specs and each figure against the median, on a bar that runs to 1.3 times it", async () => {
    api.pod.mockResolvedValue(makePod(["a", null, null, null], [gpu("a")]));
    api.bench.mockResolvedValue(bench());
    render(<GpusSection profile={profile()} />);
    const view = await screen.findByTestId("bench");
    expect(await within(view).findByRole("heading", { name: "GeForce RTX A" })).toBeInTheDocument();

    expect(within(view).getByTestId("spec-vram")).toHaveTextContent("23.6GB");
    expect(within(view).getByTestId("spec-clock")).toHaveTextContent("2,610MHz");
    expect(within(view).getByTestId("spec-temp")).toHaveTextContent("71°C");
    expect(within(view).getByTestId("spec-throttle")).toHaveTextContent("0%");

    expect(within(view).getByTestId("perf-fp16-delta")).toHaveTextContent("+10%");
    expect(within(view).getByTestId("perf-fp16-fill")).toHaveStyle({ width: "85%" });
    expect(within(view).getByTestId("perf-bw-delta")).toHaveTextContent("−10%");
    expect(within(view).queryByTestId("perf-h2d-fill")).toBeNull();
    expect(within(view).getByTestId("bench-system")).toHaveTextContent("PCIe 4.0 ×16 · Ryzen 9 5950X · 128 GB RAM");
    expect(view).toHaveTextContent("Median RTX A on Xcelsior · xcelsior-bench 1.4");
  });

  it("says a card still running its checks is benched once they pass, and reads no bench for it", async () => {
    api.pod.mockResolvedValue(makePod(["v", null, null, null], [gpu("v", "verify")]));
    render(<GpusSection profile={profile()} />);
    const view = await screen.findByTestId("bench");
    expect(within(view).getByTestId("bench-line")).toHaveTextContent("Running the checks · 3 of 7");
    expect(view).toHaveTextContent("The worker benches it once the checks pass");
    expect(within(view).getByTestId("spec-vram")).toHaveTextContent("—");
    expect(screen.getByTestId("gpu-card-v")).toHaveTextContent("Verifying · 3/7");
    expect(api.bench).not.toHaveBeenCalled();
  });

  it("benches the card a visitor picks", async () => {
    api.pod.mockResolvedValue(makePod(["a", "b", null, null], [gpu("a"), gpu("b")]));
    api.bench.mockImplementation((_handle: string, id: string) => Promise.resolve(bench({ gpu_device_id: id, title: `GeForce RTX ${id.toUpperCase()}` })));
    render(<GpusSection profile={profile()} />);
    fireEvent.click(await screen.findByTestId("gpu-card-b"));
    expect(screen.getByTestId("gpu-card-b")).toHaveAttribute("aria-pressed", "true");
    expect(await screen.findByRole("heading", { name: "GeForce RTX B" })).toBeInTheDocument();
  });
});
