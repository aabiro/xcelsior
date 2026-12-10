import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  activateSampleApi,
  SAMPLE_REFUSAL,
  sampleProfile,
  setSampleView,
  type SampleWorlds,
} from "@/features/profile/sample/sample-api";

/**
 * The admin's sample profiles (/sample-profile) run the real profile page
 * against `sample-api.ts`. It answers the samples' reads and writes in the
 * tab, lets reads of anything else and the session's own sign-in through, and
 * refuses every other write, so nothing on a sample reaches a real account.
 */

const gpu = (host: string, state: string) => ({ host_id: host, model: "RTX 4090", vram_gb: 24, state, pause_pending: false });

function worlds(): SampleWorlds {
  const member = {
    profile: {
      handle: "kestrel",
      kind: "member",
      is_owner: true,
      show_earnings: false,
      stats: { earned_micros: 9_000_000, earned_7d_micros: 1_000_000, gpu_hours: 10 },
      stars: { count: 10, starred_by_me: false },
      host: { online: true, pod_count: 2 },
      partner: null,
    },
    options: { backdrops: [], frames: [] },
    pod: {
      bays: ["g1", "g2", null, null],
      tray: ["g3", "g4"],
      gpus: { g1: gpu("h1", "busy"), g2: gpu("h1", "idle"), g3: gpu("h2", "idle"), g4: gpu("h2", "verify") },
      count: 2,
      level: 1,
      perks: [{ key: "one" }],
      host: { online: true, pod_count: 2 },
    },
    pod_perks: { "0": [], "1": [{ key: "one" }], "4": [{ key: "four" }], "8": [{ key: "eight" }] },
    record: { days: [] },
    reviews: {
      count: 6,
      average: 5,
      items: [1, 2, 3, 4, 5, 6].map((id) => ({ id, stars: 5, body: `r${id}`, gpu_model: "RTX 4090", reply: null })),
      eligibility: { gpu_model: "RTX 4090", job_seconds: 3600 },
    },
    regulars: { items: [] },
    activity: [
      { id: "a1", at: "2026-12-01T00:00:00Z", kind: "rented", gpu_device_id: "g1", params: {}, mine: false, owner_only: false },
      { id: "a2", at: "2026-12-02T00:00:00Z", kind: "racked", gpu_device_id: "g2", params: {}, mine: false, owner_only: true },
    ],
    bench: {},
    hosts: [{ host_id: "h1", status: "active", version: 1 }],
  };
  const partner = {
    ...structuredClone(member),
    profile: { ...structuredClone(member.profile), handle: "fennick", kind: "partner", partner: { declared: [] } },
    pod: { ...structuredClone(member.pod), bays: [null, null, null, null], tray: ["g1", "g2", "g3", "g4"], count: 0, level: 0 },
  };
  return { kestrel: member, fennick: partner } as unknown as SampleWorlds;
}

let real: ReturnType<typeof vi.fn>;
let stop: () => void;

const call = async (path: string, init?: RequestInit) => {
  const res = await window.fetch(path, init);
  return { status: res.status, body: await res.json().catch(() => null) };
};

beforeEach(() => {
  real = vi.fn(async () => new Response(JSON.stringify({ real: true }), { status: 200 }));
  window.fetch = real as unknown as typeof fetch;
  stop = activateSampleApi(worlds(), "kestrel", "owner");
});

afterEach(() => stop());

describe("a sample profile's own API", () => {
  it("refuses every write that is not the sample's own, and none of them reaches the network", async () => {
    for (const [path, method] of [
      ["/api/billing/wallet/topup", "POST"],
      ["/api/hosts/h9", "DELETE"],
      ["/api/profiles/someone-real/star", "PUT"],
      ["/api/profiles/me/handle", "PUT"],
      ["/instance/real-job-1", "DELETE"],
    ]) {
      const r = await call(path, { method });
      expect(r.status, `${method} ${path}`).toBe(409);
      expect(r.body.detail).toBe(SAMPLE_REFUSAL);
    }
    expect(real).not.toHaveBeenCalled();
  });

  it("lets the session's own sign-in calls and reads of anything else through", async () => {
    await call("/api/auth/refresh", { method: "POST" });
    await call("/api/auth/me");
    await call("/api/locations?country=CA");
    expect(real).toHaveBeenCalledTimes(3);
  });

  it("never looks up a real account by a handle the sample names", async () => {
    const r = await call("/api/profiles/jsato");
    expect(r.status).toBe(404);
    expect(real).not.toHaveBeenCalled();
  });

  it("does not launch on a real host", async () => {
    const r = await call("/instance", { method: "POST", body: JSON.stringify({ host_id: "real-host", gpu_device_id: "g1" }) });
    expect(r.status).toBe(409);
    expect(real).not.toHaveBeenCalled();
  });

  it("shows a member's visitor only the racked GPUs, hides earnings and the owner's own notes", async () => {
    setSampleView("kestrel", "visitor");
    const pod = (await call("/api/profiles/kestrel/pod")).body;
    expect(Object.keys(pod.gpus)).toEqual(["g1", "g2"]);
    expect(pod.tray).toEqual([]);
    const profile = (await call("/api/profiles/kestrel")).body;
    expect(profile.is_owner).toBe(false);
    expect(profile.stats.earned_micros).toBeNull();
    const activity = (await call("/api/profiles/kestrel/activity")).body;
    expect(activity.items.map((a: { id: string }) => a.id)).toEqual(["a1"]);
  });

  it("shows a partner's whole fleet to a visitor, racked or not", async () => {
    setSampleView("fennick", "visitor");
    const pod = (await call("/api/profiles/fennick/pod")).body;
    expect(Object.keys(pod.gpus)).toEqual(["g1", "g2", "g3", "g4"]);
  });

  it("gives the owner everything", async () => {
    const profile = sampleProfile("kestrel", "owner");
    expect(profile?.is_owner).toBe(true);
    const pod = (await call("/api/profiles/kestrel/pod")).body;
    expect(pod.tray).toEqual(["g3", "g4"]);
    const activity = (await call("/api/profiles/kestrel/activity")).body;
    expect(activity.items.map((a: { id: string }) => a.id)).toEqual(["a2", "a1"]);
  });

  it("racks with the pod's own levels and counts only verified GPUs", async () => {
    const three = (await call("/api/profiles/me/rack", { method: "PUT", body: JSON.stringify({ bays: ["g1", "g2", "g3", "g4"] }) })).body;
    expect(three.count).toBe(3);
    expect(three.level).toBe(1);
    expect(three.tray).toEqual([]);
    const one = (await call("/api/profiles/me/rack", { method: "PUT", body: JSON.stringify({ bays: ["g1", null, null, null] }) })).body;
    expect(one.count).toBe(1);
    expect(one.level).toBe(1);
    expect(one.perks).toEqual([{ key: "one" }]);
    const none = (await call("/api/profiles/me/rack", { method: "PUT", body: JSON.stringify({ bays: ["g4", null, null, null] }) })).body;
    expect(none.count).toBe(0);
    expect(none.level).toBe(0);
    expect(none.perks).toEqual([]);
    expect(one.tray).toEqual(["g2", "g3", "g4"]);
  });

  it("keeps a star in the tab, counted once however often it is pressed", async () => {
    setSampleView("kestrel", "visitor");
    await call("/api/profiles/kestrel/star", { method: "PUT" });
    const twice = (await call("/api/profiles/kestrel/star", { method: "PUT" })).body;
    expect(twice).toEqual({ count: 11, starred_by_me: true });
    const off = (await call("/api/profiles/kestrel/star", { method: "DELETE" })).body;
    expect(off).toEqual({ count: 10, starred_by_me: false });
    expect(real).not.toHaveBeenCalled();
  });

  it("pages reviews four at a time", async () => {
    const first = (await call("/api/profiles/kestrel/reviews")).body;
    expect(first.items).toHaveLength(4);
    const rest = (await call(`/api/profiles/kestrel/reviews?cursor=${first.next_cursor}`)).body;
    expect(rest.items).toHaveLength(2);
    expect(rest.next_cursor).toBeNull();
  });

  it("starts over from the API's samples and puts the browser's fetch back when the page closes", async () => {
    await call("/api/profiles/kestrel/star", { method: "PUT" });
    stop();
    expect(window.fetch).toBe(real);
    stop = activateSampleApi(worlds(), "kestrel", "visitor");
    expect((await call("/api/profiles/kestrel")).body.stars.count).toBe(10);
  });
});
