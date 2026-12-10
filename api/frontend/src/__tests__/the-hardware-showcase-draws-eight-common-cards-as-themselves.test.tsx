import { describe, expect, it } from "vitest";
import { render } from "@testing-library/react";
import GpuArt from "@/features/profile/gpus/GpuArt";
import { gpuArtKind } from "@/features/profile/gpus/GpuArtCards";

/**
 * The large GPU beside the benchmark is drawn after the card it is: the eight
 * cards a host is most likely to rack each have their own drawing, every
 * other model keeps the three-fan card (owner, 2026-12-10).
 */
describe("the showcase's drawing", () => {
  it("is picked from the model the worker reported, whatever the maker's prefix or the memory size", () => {
    const cases: [string, string | null][] = [
      ["NVIDIA GeForce RTX 2060", "rtx2060"],
      ["RTX 2080 SUPER", "rtx2060"],
      ["NVIDIA GeForce RTX 3060", "rtx3060"],
      ["RTX 3060 Ti", "rtx3060"],
      ["NVIDIA GeForce RTX 4090", "rtx4090"],
      ["RTX 4080 SUPER", "rtx4090"],
      ["NVIDIA GeForce RTX 5090", "rtx5090"],
      ["NVIDIA L40S", "l40s"],
      ["NVIDIA A100 80GB PCIe", "a100"],
      ["NVIDIA A100-SXM4-40GB", "a100"],
      ["NVIDIA H100 80GB HBM3", "h100"],
      ["H200", "h100"],
      ["NVIDIA B200", "b200"],
      ["GB200", "b200"],
      ["NVIDIA GeForce RTX 3090", null],
      ["RTX A6000", null],
      ["L4", null],
      ["", null],
    ];
    expect(cases.map(([model]) => gpuArtKind(model))).toEqual(cases.map(([, kind]) => kind));
  });

  it("draws each of the eight differently, and labels every drawing with the model", () => {
    const models = ["RTX 2060", "RTX 3060", "RTX 4090", "RTX 5090", "L40S", "A100", "H100", "B200", "RTX 3090"];
    const drawn = models.map((model, i) => {
      const { container, unmount } = render(<GpuArt uid={`g${i}`} state="busy" label={model} model={model} />);
      const svg = container.querySelector("svg")!;
      const out = { kind: svg.getAttribute("data-kind"), label: svg.getAttribute("aria-label"), markup: svg.innerHTML.replace(/g\d+-/g, "") };
      unmount();
      return out;
    });
    expect(drawn.map((d) => d.kind)).toEqual(["rtx2060", "rtx3060", "rtx4090", "rtx5090", "l40s", "a100", "h100", "b200", "default"]);
    expect(drawn.map((d) => d.label)).toEqual(models);
    expect(new Set(drawn.map((d) => d.markup)).size).toBe(models.length);
  });

  it("keeps a card's fans still when it is offline, and turns them while it works", () => {
    const fans = (state: "busy" | "off") =>
      render(<GpuArt uid={`f-${state}`} state={state} label="RTX 4090" model="RTX 4090" />).container.querySelectorAll(".pf-bigfan--still").length;
    expect(fans("busy")).toBe(0);
    expect(fans("off")).toBeGreaterThan(0);
  });
});
