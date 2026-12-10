import { describe, expect, it } from "vitest";
import { render, screen, within } from "@testing-library/react";
import Rack from "@/features/profile/pod/Rack";
import type { Pod, PodGpu } from "@/lib/profile-api";
import { translate } from "./_profile-sections";

/**
 * 2026-12-09: the owner's rack showed four empty bays, "0 of 2 racked", and
 * the header's green lights blinking "Live", as if the pod were working. A
 * pod was live from two verified GPUs racked. Below that the rack says it is
 * not live, its lights hold still, and a light veil says what it needs.
 * 2026-12-10: the owner dropped the two-GPU hurdle; one verified GPU racked
 * makes a pod live.
 */

function gpu(id: string): PodGpu {
  return {
    gpu_device_id: id,
    host_id: "host-1",
    model: "RTX 3060",
    vram_gb: 12,
    host_name: "tower",
    state: "idle",
    busy_since: null,
    mine: false,
    pause_pending: false,
    checks_passed: 7,
    checks_total: 7,
    verified_at: null,
    benched_at: null,
    rate_micros_per_hour: { on_demand: 120_000, spot: null },
    notify_requested: false,
  };
}

function pod(racked: number, online = true): Pod {
  const ids = ["a", "b", "c"].slice(0, Math.max(racked, 1));
  const bays: (string | null)[] = [null, null, null, null];
  ids.slice(0, racked).forEach((id, i) => (bays[i] = id));
  return {
    bays,
    tray: ids.slice(racked),
    gpus: Object.fromEntries(ids.map((id) => [id, gpu(id)])),
    count: racked,
    level: racked >= 1 ? 1 : 0,
    perks: racked >= 1 ? ["pod_tag"] : [],
    host: { online, last_report_at: null, hold: false, free_gpus: racked, pod_count: racked },
  };
}

function renderRack(p: Pod, isOwner = true) {
  const noop = () => {};
  return render(
    <Rack
      pod={p}
      uid="r"
      t={translate}
      locale="en"
      now={null}
      isOwner={isOwner}
      displayName="Kestrel"
      sel={null}
      launching={false}
      menuBay={-1}
      over={null}
      dragId={null}
      source={() => ({})}
      target={() => ({})}
      onSelect={noop}
      onLaunch={noop}
      onMenu={noop}
      onPlace={noop}
    />,
  );
}

describe("a rack with no verified GPU racked", () => {
  it("says it is not live, with its lights still, when nothing is racked", () => {
    renderRack(pod(0));
    const live = screen.getByTestId("rack-live");
    expect(live).toHaveTextContent("Not live");
    expect(live.querySelectorAll(".pf-blink")).toHaveLength(0);
    expect(screen.getByTestId("rack-standby")).toHaveTextContent("Rack a verified GPU and your pod goes live.");
  });

  it("tells a visitor what makes a pod live", () => {
    renderRack(pod(0), false);
    expect(screen.getByTestId("rack-standby")).toHaveTextContent("A pod goes live once a verified GPU is racked.");
  });

  it("goes live, lights running and no veil, at one", () => {
    renderRack(pod(1));
    const live = screen.getByTestId("rack-live");
    expect(live).toHaveTextContent("Live");
    expect(within(live).queryByText("Not live")).toBeNull();
    expect(live.querySelectorAll(".pf-blink")).toHaveLength(3);
    expect(screen.queryByTestId("rack-standby")).toBeNull();
  });

  it("says offline, not standby, when the worker stopped reporting", () => {
    renderRack(pod(0, false));
    expect(screen.getByTestId("rack-live")).toHaveTextContent("Offline");
    expect(screen.queryByTestId("rack-standby")).toBeNull();
  });
});
