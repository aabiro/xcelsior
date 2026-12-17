import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { useState } from "react";
import userEvent from "@testing-library/user-event";
import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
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

import GpuCarousel, { stepBetween, type CarouselGpu } from "@/features/profile/gpus/GpuCarousel";
import GpusSection from "@/features/profile/gpus/GpusSection";
import { localeModule, makeProfile } from "./_profile-sections";

const { t } = localeModule().useLocale();

const MODELS: CarouselGpu[] = [
  { key: "5090", model: "RTX 5090" },
  { key: "4090", model: "RTX 4090" },
  { key: "3090", model: "RTX 3090" },
];

function Harness({ items = MODELS, start = 0 }: { items?: CarouselGpu[]; start?: number }) {
  const [at, setAt] = useState(start);
  return (
    <GpuCarousel
      uid="t"
      items={items}
      index={at}
      onIndexChange={(next) => setAt(next)}
      label="GPUs"
      artLabel={(g) => `Drawing of the ${g.model}`}
      t={t}
      dots
    />
  );
}

const shown = () => screen.getByRole("img", { name: /^Drawing of the / });

function reduceMotion(reduce: boolean) {
  vi.stubGlobal(
    "matchMedia",
    vi.fn((query: string) => ({
      matches: reduce && query.includes("reduce"),
      media: query,
      addEventListener: () => {},
      removeEventListener: () => {},
      addListener: () => {},
      removeListener: () => {},
    })),
  );
}

beforeEach(() => {
  vi.clearAllMocks();
  reduceMotion(false);
});

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("the GPU carousel flips through its GPUs", () => {
  it("moves on with the arrows and the arrow keys, and wraps round at both ends", async () => {
    render(<Harness />);
    expect(shown()).toHaveAccessibleName("Drawing of the RTX 5090");
    expect(screen.getByTestId("gpu-carousel-pos")).toHaveTextContent("1 of 3");

    await userEvent.click(screen.getByRole("button", { name: "Next GPU" }));
    expect(shown()).toHaveAccessibleName("Drawing of the RTX 4090");
    expect(screen.getByTestId("gpu-carousel-pos")).toHaveTextContent("2 of 3");

    fireEvent.keyDown(screen.getByTestId("gpu-carousel"), { key: "ArrowRight" });
    expect(shown()).toHaveAccessibleName("Drawing of the RTX 3090");

    await userEvent.click(screen.getByRole("button", { name: "Next GPU" }));
    expect(shown()).toHaveAccessibleName("Drawing of the RTX 5090");

    fireEvent.keyDown(screen.getByTestId("gpu-carousel"), { key: "ArrowLeft" });
    expect(shown()).toHaveAccessibleName("Drawing of the RTX 3090");

    await userEvent.click(screen.getByRole("button", { name: "Show the RTX 4090" }));
    expect(shown()).toHaveAccessibleName("Drawing of the RTX 4090");
  });

  it("shows no arrows when there is only one GPU to show", () => {
    render(<Harness items={[MODELS[0]]} />);
    expect(screen.queryByRole("button", { name: "Next GPU" })).toBeNull();
    expect(screen.queryByRole("button", { name: "Previous GPU" })).toBeNull();
    expect(screen.queryByTestId("gpu-carousel-pos")).toBeNull();
  });

  it("goes the short way round, so the last GPU's next is the first, and the direct way when both are as short", () => {
    expect(stepBetween(2, 0, 3)).toBe(1);
    expect(stepBetween(0, 2, 3)).toBe(-1);
    expect(stepBetween(0, 1, 3)).toBe(1);
    expect(stepBetween(1, 0, 2)).toBe(-1);
    expect(stepBetween(0, 4, 8)).toBe(1);
    expect(stepBetween(6, 2, 8)).toBe(-1);
  });

  it("floats the next GPU in from the side the arrow points to, even with two GPUs where both ways meet", async () => {
    render(<Harness items={MODELS.slice(0, 2)} start={1} />);
    await userEvent.click(screen.getByRole("button", { name: "Next GPU" }));
    expect(shown()).toHaveAccessibleName("Drawing of the RTX 5090");
    expect(screen.getByTestId("gpu-carousel-slide")).toHaveAttribute("data-step", "1");
    await userEvent.click(screen.getByRole("button", { name: "Previous GPU" }));
    expect(screen.getByTestId("gpu-carousel-slide")).toHaveAttribute("data-step", "-1");
  });
});

describe("each GPU is drawn from its model", () => {
  it("draws a model that has its own card art in that art, and any other in the default drawing", async () => {
    render(<Harness />);
    expect(shown()).toHaveAttribute("data-kind", "rtx5090");
    await userEvent.click(screen.getByRole("button", { name: "Next GPU" }));
    expect(shown()).toHaveAttribute("data-kind", "rtx4090");
    await userEvent.click(screen.getByRole("button", { name: "Next GPU" }));
    expect(shown()).toHaveAttribute("data-kind", "default");
  });
});

describe("the carousel's motion", () => {
  it("keeps the last drawing while it drifts out, from the side it was flipped towards", async () => {
    render(<Harness />);
    expect(screen.getByTestId("gpu-carousel")).toHaveClass("is-motion");
    await userEvent.click(screen.getByRole("button", { name: "Next GPU" }));
    const leaving = document.querySelector(".pf-car__slide.is-leaving");
    expect(leaving).not.toBeNull();
    expect(leaving).toHaveAttribute("data-step", "1");
    expect(leaving).toHaveAttribute("aria-hidden", "true");
    expect(screen.getByTestId("gpu-carousel-slide")).toHaveAttribute("data-step", "1");

    // It goes once its animation ends, or after a short while should the animation never report.
    await waitFor(() => expect(document.querySelector(".pf-car__slide.is-leaving")).toBeNull(), { timeout: 1500 });

    await userEvent.click(screen.getByRole("button", { name: "Previous GPU" }));
    expect(document.querySelector(".pf-car__slide.is-leaving")).toHaveAttribute("data-step", "-1");
  });

  it("simply changes the drawing for a visitor who asked for less motion", async () => {
    reduceMotion(true);
    render(<Harness />);
    expect(screen.getByTestId("gpu-carousel")).not.toHaveClass("is-motion");
    await userEvent.click(screen.getByRole("button", { name: "Next GPU" }));
    expect(document.querySelectorAll(".pf-car__slide")).toHaveLength(1);
    expect(shown()).toHaveAccessibleName("Drawing of the RTX 4090");
  });
});

function gpu(id: string, model: string): PodGpu {
  return {
    gpu_device_id: id,
    host_id: "host-1",
    model,
    vram_gb: 24,
    host_name: "tower",
    state: "idle",
    busy_since: null,
    mine: false,
    pause_pending: false,
    checks_passed: 7,
    checks_total: 7,
    verified_at: "2026-12-01T00:00:00Z",
    benched_at: "2026-12-02T00:00:00Z",
    rate_micros_per_hour: { on_demand: 490_000 },
    notify_requested: false,
  };
}

function pod(bays: (string | null)[], gpus: PodGpu[]): Pod {
  return {
    bays,
    tray: [],
    gpus: Object.fromEntries(gpus.map((g) => [g.gpu_device_id, g])),
    count: bays.filter(Boolean).length,
    level: 1,
    perks: ["pod_tag"],
    host: { online: true, last_report_at: null, hold: false, free_gpus: 1, pod_count: 1 },
  };
}

function bench(id: string): GpuBench {
  return {
    gpu_device_id: id,
    title: "",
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
    verdict: "pass",
    concurrent_gpus: null,
    system: {
      pcie: "PCIe 4.0 ×16",
      cpu: "Ryzen 9 5950X",
      cpu_cores: null,
      cpu_threads: null,
      ram_gb: 128,
      disk: null,
      disk_free_gb: null,
      network: null,
    },
  };
}

describe("a profile's GPU drawing", () => {
  it("flips through the host's GPUs, and the card above follows it", async () => {
    api.pod.mockResolvedValue(pod(["a", "b", "c", null], [gpu("a", "RTX 5090"), gpu("b", "RTX 4090"), gpu("c", "RTX 3090")]));
    api.bench.mockImplementation(async (_handle: string, id: string) => bench(id));
    const profile: PublicProfile = makeProfile({ handle: "carousel-host" });
    render(<GpusSection profile={profile} />);

    const view = await screen.findByTestId("bench");
    const carousel = within(view).getByTestId("gpu-carousel");
    expect(within(carousel).getByTestId("gpu-carousel-pos")).toHaveTextContent("1 of 3");
    expect(screen.getByTestId("gpu-card-a")).toHaveAttribute("aria-pressed", "true");

    await userEvent.click(within(carousel).getByRole("button", { name: "Next GPU" }));
    expect(screen.getByTestId("gpu-card-b")).toHaveAttribute("aria-pressed", "true");
    expect(within(view).getByRole("heading", { name: "RTX 4090" })).toBeInTheDocument();

    await userEvent.click(within(carousel).getByRole("button", { name: "Previous GPU" }));
    await userEvent.click(within(carousel).getByRole("button", { name: "Previous GPU" }));
    expect(screen.getByTestId("gpu-card-c")).toHaveAttribute("aria-pressed", "true");

    // Picking a card moves the drawing to it, as the arrows do.
    await userEvent.click(screen.getByTestId("gpu-card-b"));
    expect(within(carousel).getByTestId("gpu-carousel-pos")).toHaveTextContent("2 of 3");
  });
});
