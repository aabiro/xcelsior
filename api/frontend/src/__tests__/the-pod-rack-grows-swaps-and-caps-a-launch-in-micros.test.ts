import { describe, it, expect } from "vitest";
import type { Pod, PodGpu } from "@/lib/profile-api";
import { ApiError } from "@/lib/api";
import { formatMicrosAmount } from "@/features/profile/format";
import { launchFix, launchProblem } from "@/features/profile/pod/copy";
import { pinnedLaunch } from "@/features/profile/pod/LaunchPanel";
import {
  bayCount,
  firstEmptyBay,
  launchAim,
  launchPhase,
  legendCounts,
  levelGained,
  maxCostMicros,
  moveGpu,
  nextLevel,
  ownerActions,
  placeGpu,
  podLevel,
  unrackGpu,
  visitorActions,
} from "@/features/profile/pod/rack";
import { perfBar, deltaSign, MEDIAN_AT } from "@/features/profile/gpus/bench";

function gpu(id: string, state: PodGpu["state"] = "idle", over: Partial<PodGpu> = {}): PodGpu {
  return {
    gpu_device_id: id,
    host_id: "host-1",
    model: "RTX 4090",
    vram_gb: 24,
    host_name: "tower",
    state,
    busy_since: null,
    mine: false,
    pause_pending: false,
    checks_passed: 7,
    checks_total: 7,
    verified_at: null,
    benched_at: null,
    rate_micros_per_hour: { on_demand: 490_000, spot: null },
    notify_requested: false,
    ...over,
  };
}

function pod(bays: (string | null)[], gpus: PodGpu[], tray: string[] = []): Pick<Pod, "bays" | "gpus" | "tray"> {
  return { bays, tray, gpus: Object.fromEntries(gpus.map((g) => [g.gpu_device_id, g])) };
}

describe("the rack grows one bay past the last GPU, from four to eight", () => {
  it("keeps four bays until the fourth is filled, then opens one more each time, up to eight", () => {
    expect(bayCount([])).toBe(4);
    expect(bayCount(["a", null, null, null])).toBe(4);
    expect(bayCount(["a", "b", "c", null])).toBe(4);
    expect(bayCount(["a", "b", "c", "d"])).toBe(5);
    expect(bayCount(["a", "b", "c", "d", "e", "f", "g"])).toBe(8);
    expect(bayCount(["a", "b", "c", "d", "e", "f", "g", "h"])).toBe(8);
  });

  it("puts a tray GPU in an empty bay and opens the next bay when the rack fills", () => {
    const next = placeGpu({ bays: ["a", "b", "c", null], tray: ["d"] }, "d", 3);
    expect(next).toEqual({ bays: ["a", "b", "c", "d", null], tray: [] });
  });

  it("offers the first empty bay, a new one while the rack can grow, and none on a full rack", () => {
    expect(firstEmptyBay(["a", null, "c", null])).toBe(1);
    expect(firstEmptyBay(["a", "b", "c", "d", "e"])).toBe(5);
    expect(firstEmptyBay(["a", "b", "c", "d", "e", "f", "g", "h"])).toBe(-1);
  });
});

describe("a move on the rack swaps or takes a GPU out", () => {
  it("swaps two racked GPUs when one is dropped on the other", () => {
    expect(placeGpu({ bays: ["a", "b", null, null], tray: [] }, "a", 1)).toEqual({ bays: ["b", "a", null, null], tray: [] });
  });

  it("sends the GPU in a bay back to the tray when a tray GPU takes its place", () => {
    expect(placeGpu({ bays: ["a", "b", null, null], tray: ["c"] }, "c", 0)).toEqual({ bays: ["c", "b", null, null], tray: ["a"] });
  });

  it("takes a GPU out to the tray and shrinks the rack back to what it needs", () => {
    expect(unrackGpu({ bays: ["a", "b", "c", "d", "e", null], tray: [] }, "e")).toEqual({
      bays: ["a", "b", "c", "d", null],
      tray: ["e"],
    });
  });

  it("moves a GPU up or down by one bay, and not past either end", () => {
    const layout = { bays: ["a", "b", null, null], tray: [] };
    expect(moveGpu(layout, "b", -1).bays).toEqual(["b", "a", null, null]);
    expect(moveGpu(layout, "a", -1)).toBe(layout);
    expect(moveGpu({ bays: ["a", "b", "c", "d", "e", "f", "g", "h"], tray: [] }, "h", 1).bays.at(-1)).toBe("h");
  });
});

describe("a pod is one, four or eight verified GPUs racked", () => {
  it("names the level a count reaches and only the levels gained", () => {
    expect([0, 1, 2, 3, 4, 7, 8].map(podLevel)).toEqual([0, 1, 1, 1, 4, 4, 8]);
    expect(levelGained(0, 1)).toBe(1);
    expect(levelGained(1, 2)).toBeNull();
    expect(levelGained(3, 4)).toBe(4);
    expect(levelGained(2, 3)).toBeNull();
    expect(levelGained(4, 3)).toBeNull();
    expect(nextLevel(0)).toBe(1);
    expect(nextLevel(1)).toBe(4);
    expect(nextLevel(5)).toBe(8);
    expect(nextLevel(8)).toBeNull();
  });

  it("counts the legend over racked GPUs only, grouped as available, in use and not available", () => {
    const p = pod(["a", "b", "c", null], [gpu("a"), gpu("b", "busy"), gpu("c", "paused"), gpu("t", "idle")], ["t"]);
    expect(legendCounts(p)).toEqual({ available: 1, in_use: 1, not_available: 1 });
  });
});

describe("the owner and a visitor are offered different things", () => {
  const layout = { bays: ["a", "b", null, null], tray: ["t"] };

  it("lets the owner pause a free card, pause a busy one after its job, and reorder or take it out", () => {
    expect(ownerActions(gpu("a"), layout)).toEqual([
      { key: "pause", disabled: false },
      { key: "move_up", disabled: true },
      { key: "move_down", disabled: false },
      { key: "take_out", disabled: false },
    ]);
    expect(ownerActions(gpu("b", "busy"), layout)[0]).toEqual({ key: "pause_after", disabled: false });
    expect(ownerActions(gpu("b", "busy", { pause_pending: true }), layout)[0]).toEqual({ key: "keep_renting", disabled: false });
    expect(ownerActions(gpu("a", "paused"), layout)[0]).toEqual({ key: "resume", disabled: false });
    expect(ownerActions(gpu("t"), layout).at(-1)).toEqual({ key: "rack", disabled: false });
    expect(ownerActions(gpu("t"), { bays: ["a", "b", "c", "d", "e", "f", "g", "h"], tray: ["t"] }).at(-1)).toEqual({
      key: "rack",
      disabled: true,
    });
  });

  it("lets a visitor launch a free card with a rate, open their own, and ask about a busy one", () => {
    expect(visitorActions(gpu("a"), { signedIn: true })).toEqual(["launch"]);
    expect(visitorActions(gpu("a", "idle", { rate_micros_per_hour: { on_demand: null, spot: null } }), { signedIn: true })).toEqual([]);
    // Spot is retired: a card with only a spot rate has no rate a launch can use.
    expect(visitorActions(gpu("a", "idle", { rate_micros_per_hour: { on_demand: null, spot: 200_000 } }), { signedIn: true })).toEqual([]);
    expect(visitorActions(gpu("a", "busy", { mine: true }), { signedIn: true })).toEqual(["open_terminal"]);
    expect(visitorActions(gpu("a", "busy"), { signedIn: true })).toEqual(["notify"]);
    expect(visitorActions(gpu("a", "busy"), { signedIn: false })).toEqual(["sign_in_to_notify"]);
    expect(visitorActions(gpu("a", "verify"), { signedIn: true })).toEqual([]);
  });
});

describe("a launch request lands on the card asked for, the first free one, or none", () => {
  const p = pod(["a", "b", "c", null], [gpu("a", "busy"), gpu("b"), gpu("c")]);

  it("opens the first free card for the hero's request", () => {
    expect(launchAim(p, null, false)).toEqual({ sel: "b", launchFor: "b", noneFree: false });
  });

  it("opens the exact card the partner board asked for when it is free", () => {
    expect(launchAim(p, "c", false)).toEqual({ sel: "c", launchFor: "c", noneFree: false });
  });

  it("shows a busy card that was asked for without a launch, so a renter can ask to hear when it is free", () => {
    expect(launchAim(p, "a", false)).toEqual({ sel: "a", launchFor: null, noneFree: false });
  });

  it("says none is free when nothing on the rack can be launched", () => {
    expect(launchAim(pod(["a", null, null, null], [gpu("a", "busy")]), null, false)).toEqual({ sel: null, launchFor: null, noneFree: true });
  });

  it("shows the owner the card but never opens a launch on their own rack", () => {
    expect(launchAim(p, null, true)).toEqual({ sel: "b", launchFor: null, noneFree: false });
  });
});

describe("a launch costs at most the rate for the hours it may run, in micros", () => {
  it("multiplies integer micros and formats the result without a currency code", () => {
    expect(maxCostMicros(490_000, 4)).toBe(1_960_000);
    expect(maxCostMicros(1_250_000, 24)).toBe(30_000_000);
    expect(formatMicrosAmount(maxCostMicros(490_000, 12), "en")).toBe("$5.88");
    expect(formatMicrosAmount(maxCostMicros(490_000, 12), "fr")).toBe("5,88 $");
  });

  it("pins the launch to this card and host, on-demand, and stops it after the hours chosen", () => {
    const req = pinnedLaunch(gpu("gpu-7", "idle", { host_id: "host-9", vram_gb: 16 }), {
      handle: "kestrel",
      template: { id: "pytorch", image: "pytorch/pytorch:latest" },
      hours: 12,
    });
    expect(req).toMatchObject({
      host_id: "host-9",
      gpu_device_id: "gpu-7",
      gpu_model: "RTX 4090",
      vram_needed_gb: 16,
      num_gpus: 1,
      pricing_mode: "on_demand",
      image: "pytorch/pytorch:latest",
      launch_template_id: "pytorch",
      max_runtime_minutes: 720,
      interactive: true,
    });
    expect(req).not.toHaveProperty("max_spend_micros");
  });
});

describe("a launch follows the instance's own status", () => {
  it("reads placing, pulling, starting, running and ended from the instance", () => {
    expect(launchPhase({ status: "queued" })).toBe(0);
    expect(launchPhase({ status: "assigned" })).toBe(0);
    expect(launchPhase({ status: "leased" })).toBe(1);
    expect(launchPhase({ status: "starting", container_id: null })).toBe(1);
    expect(launchPhase({ status: "starting", container_id: "c1" })).toBe(2);
    expect(launchPhase({ status: "running" })).toBe("running");
    expect(launchPhase({ status: "failed" })).toBe("ended");
  });

  it("names a refusal in plain language and links the fix the renter can make", () => {
    const wallet = launchProblem(new ApiError(402, "x", { detail: "Insufficient wallet balance — please deposit credits" }));
    expect(wallet).toBe("balance");
    expect(launchFix(wallet, "/login")).toEqual({ key: "profile.pod.launch.fix.balance", href: "/dashboard/billing?topup=true" });
    expect(launchProblem(new ApiError(402, "x", { detail: "Wallet suspended — please add funds to resume service" }))).toBe("suspended");
    expect(launchProblem(new ApiError(403, "x", { detail: "Account is suspended by security policy" }))).toBe("blocked");
    expect(launchProblem(new ApiError(409, "x", { detail: "The host is not renting it right now" }))).toBe("paused");
    expect(launchProblem(new ApiError(404, "x", { detail: "That GPU is not on this host" }))).toBe("gone");
    expect(launchProblem(new ApiError(422, "x", { detail: "spend_cap_too_small: the spending limit must cover" }))).toBe("short");
    expect(launchProblem(new ApiError(429, "x", { detail: "Concurrent instance limit reached (2)." }))).toBe("limit");
    expect(launchProblem(new Error("network"))).toBe("other");
    expect(launchFix("blocked", "/login")).toBeNull();
  });
});

describe("a bench figure is drawn against its model's median", () => {
  it("fills the bar to 1.3 times the median and states the difference in whole percent", () => {
    expect(perfBar(150, 150)).toEqual({ fill: 77, delta: 0 });
    expect(perfBar(165, 150)).toEqual({ fill: 85, delta: 10 });
    expect(perfBar(300, 150)).toEqual({ fill: 100, delta: 100 });
    expect(perfBar(120, null)).toEqual({ fill: null, delta: null });
    expect(MEDIAN_AT).toBeCloseTo(76.9, 1);
    expect([deltaSign(10), deltaSign(-4), deltaSign(0)]).toEqual(["+", "−", "±"]);
  });
});
