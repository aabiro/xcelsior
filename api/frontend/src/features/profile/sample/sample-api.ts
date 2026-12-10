"use client";

/**
 * The sample profiles' own API, for the admin page at /sample-profile.
 *
 * The page renders the real profile components, which read and write through
 * `fetch`. While the page is open this answers those calls for the two sample
 * handles from what `GET /api/admin/profiles/sample` returned
 * (core/sample_profiles.py), and keeps every change the admin makes (a star,
 * a rack move, an edit, a launch) in this tab only. It refuses every other
 * write the page could send, so nothing on a sample can reach a real account:
 * only the session's own sign-in calls (`/api/auth/*`) pass. Reads of anything
 * else (the image templates, the signed-in account) go to the real API.
 */
import { useEffect, useRef, useSyncExternalStore } from "react";
import type { Host } from "@/lib/api";
import type {
  ActivityItem,
  GpuBench,
  MyProfile,
  Pod,
  PodPerk,
  ProfilePatch,
  ProfileRecord,
  PublicProfile,
  Regulars,
  Review,
  ReviewsPage,
  ReviewTag,
} from "@/lib/profile-api";
import { applyPatch } from "../EditStudio";
import { fitBays, podLevel } from "../pod/rack";

export const SAMPLE_HANDLES = ["kestrel", "fennick"] as const;
export type SampleHandle = (typeof SAMPLE_HANDLES)[number];
export type SampleViewer = "owner" | "visitor";

/** One sample as the API sends it; `profile` is the owner's own view. */
export interface SampleWorld {
  profile: PublicProfile;
  options: MyProfile["options"];
  pod: Pod;
  pod_perks: Record<string, PodPerk[]>;
  record: ProfileRecord;
  reviews: Omit<ReviewsPage, "next_cursor">;
  regulars: Regulars;
  activity: ActivityItem[];
  bench: Record<string, GpuBench>;
  hosts: Host[];
}

export type SampleWorlds = Record<SampleHandle, SampleWorld>;

/** What the page says when the admin tries something a sample cannot do. */
export const SAMPLE_REFUSAL = "This is a sample profile. Nothing on it is saved or sent.";

const REVIEWS_PAGE = 4;
/** A sample launch's steps, as `fetchInstance` reports them, by seconds since launch. */
const LAUNCH_STEPS: [number, string, boolean][] = [
  [0, "queued", false],
  [3, "leased", false],
  [6, "starting", false],
  [9, "starting", true],
  [12, "running", true],
];

interface Launch {
  handle: SampleHandle;
  gpu: string;
  at: number;
  name: string;
}

interface State {
  worlds: SampleWorlds;
  current: SampleHandle;
  viewer: SampleViewer;
  launches: Map<string, Launch>;
}

let state: State | null = null;
let installs = 0;
let original: typeof fetch | null = null;
const listeners = new Set<() => void>();

const emit = () => listeners.forEach((l) => l());

function json(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });
}

const refuse = () => json({ detail: SAMPLE_REFUSAL }, 409);
const missing = () => json({ detail: "Not found" }, 404);

function isSample(handle: string): handle is SampleHandle {
  return (SAMPLE_HANDLES as readonly string[]).includes(handle);
}

// ── what each viewer sees (the API's own rules, core/profiles.py for_viewer) ──

function profileFor(s: State, handle: SampleHandle): PublicProfile {
  const p = s.worlds[handle].profile;
  if (s.viewer === "owner") {
    return { ...p, is_owner: true, viewer: { signed_in: true, can_message: false, can_star: false, blocked: false } };
  }
  return {
    ...p,
    is_owner: false,
    viewer: { signed_in: true, can_message: true, can_star: true, blocked: false },
    stats: p.stats && !p.show_earnings ? { ...p.stats, earned_micros: null, earned_7d_micros: null } : p.stats,
  };
}

/** The owner sees the tray; anyone else the rack, or a partner's whole fleet. */
function podFor(s: State, handle: SampleHandle): Pod {
  const pod = s.worlds[handle].pod;
  if (s.viewer === "owner" || s.worlds[handle].profile.kind === "partner") return pod;
  const racked = new Set(pod.bays.filter((id): id is string => !!id));
  return {
    ...pod,
    tray: [],
    gpus: Object.fromEntries(Object.entries(pod.gpus).filter(([id]) => racked.has(id))),
  };
}

function reviewsFor(s: State, handle: SampleHandle, url: URL): ReviewsPage {
  const all = s.worlds[handle].reviews;
  const model = url.searchParams.get("model");
  const items = model ? all.items.filter((r) => r.gpu_model === model) : all.items;
  const from = Number(url.searchParams.get("cursor") || 0) || 0;
  const page = items.slice(from, from + REVIEWS_PAGE);
  return {
    ...all,
    items: page,
    next_cursor: from + REVIEWS_PAGE < items.length ? String(from + REVIEWS_PAGE) : null,
    eligibility: s.viewer === "visitor" ? all.eligibility : null,
  };
}

function activityFor(s: State, handle: SampleHandle, url: URL): { items: ActivityItem[] } {
  const gpu = url.searchParams.get("gpu");
  const items = s.worlds[handle].activity
    .filter((a) => s.viewer === "owner" || !a.owner_only)
    .filter((a) => !gpu || a.gpu_device_id === gpu)
    .sort((a, b) => b.at.localeCompare(a.at));
  return { items };
}

function benchFor(s: State, handle: SampleHandle, gpuId: string): GpuBench | null {
  const world = s.worlds[handle];
  const gpu = world.pod.gpus[gpuId];
  const bench = world.bench[gpuId] ?? (gpu ? world.bench[gpu.host_id] : undefined);
  return bench ? { ...bench, gpu_device_id: gpuId } : null;
}

function me(s: State): MyProfile {
  const world = s.worlds[s.current];
  return { handle: s.current, profile: profileFor({ ...s, viewer: "owner" }, s.current), options: world.options };
}

// ── what the admin changes, kept in this tab ───────────────────────────────

function note(world: SampleWorld, kind: ActivityItem["kind"], gpu: string | null, params: ActivityItem["params"], ownerOnly: boolean) {
  world.activity = [
    { id: `sample-local-${Date.now()}-${world.activity.length}`, at: new Date().toISOString(), gpu_device_id: gpu, kind, params, mine: false, owner_only: ownerOnly },
    ...world.activity,
  ];
}

function setRack(world: SampleWorld, bays: (string | null)[]): Pod {
  const pod = world.pod;
  const known = (id: string | null) => (id && pod.gpus[id] ? id : null);
  const next = fitBays(bays.map(known));
  const before = new Map(pod.bays.map((id, i) => [id, i] as const));
  next.forEach((id, i) => {
    if (!id) return;
    if (!before.has(id)) note(world, "racked", id, { bay: i + 1 }, true);
    else if (before.get(id) !== i) note(world, "moved", id, { bay: i + 1 }, true);
  });
  for (const id of pod.bays) if (id && !next.includes(id)) note(world, "unracked", id, {}, true);
  const racked = next.filter((id): id is string => !!id);
  const count = racked.filter((id) => pod.gpus[id].state !== "verify").length;
  const level = podLevel(count);
  if (level > pod.level) note(world, "pod_level", null, { level }, false);
  const host = { ...pod.host, pod_count: count };
  world.pod = {
    ...pod,
    bays: next,
    tray: Object.keys(pod.gpus).filter((id) => !racked.includes(id)),
    count,
    level,
    perks: world.pod_perks[String(level)] ?? [],
    host,
  };
  world.profile = { ...world.profile, host };
  return world.pod;
}

function setGpu(world: SampleWorld, id: string, change: (g: Pod["gpus"][string]) => Pod["gpus"][string]): Pod {
  const gpu = world.pod.gpus[id];
  if (!gpu) return world.pod;
  world.pod = { ...world.pod, gpus: { ...world.pod.gpus, [id]: change(gpu) } };
  return world.pod;
}

function pause(world: SampleWorld, id: string, on: boolean): Pod {
  note(world, on ? "paused" : "resumed", id, {}, false);
  return setGpu(world, id, (g) =>
    g.state === "busy" ? { ...g, pause_pending: on } : { ...g, state: on ? "paused" : "idle", pause_pending: false },
  );
}

function launch(s: State, body: Record<string, unknown>): Response {
  const hostId = String(body.host_id ?? "");
  const gpuId = String(body.gpu_device_id ?? "");
  const handle = SAMPLE_HANDLES.find((h) => s.worlds[h].pod.gpus[gpuId]?.host_id === hostId);
  if (!handle) return refuse();
  const id = `sample-run-${Date.now().toString(36)}`;
  s.launches.set(id, { handle, gpu: gpuId, at: Date.now(), name: String(body.name ?? "") });
  const world = s.worlds[handle];
  setGpu(world, gpuId, (g) => ({ ...g, state: "busy", busy_since: new Date().toISOString(), mine: true }));
  note(world, "rented", gpuId, {}, false);
  return json({ ok: true, instance: { job_id: id, name: body.name, status: "queued" } });
}

function launchStatus(s: State, id: string): Response {
  const run = s.launches.get(id);
  if (!run) return missing();
  const seconds = (Date.now() - run.at) / 1000;
  const [, status, container] = [...LAUNCH_STEPS].reverse().find(([at]) => seconds >= at) ?? LAUNCH_STEPS[0];
  return json({
    ok: true,
    instance: { job_id: id, name: run.name, status, container_id: container ? `sample-${id}` : null },
  });
}

async function readBody(init: RequestInit | undefined, request: Request | null): Promise<Record<string, unknown>> {
  try {
    const text = request ? await request.clone().text() : typeof init?.body === "string" ? init.body : "";
    return text ? (JSON.parse(text) as Record<string, unknown>) : {};
  } catch {
    return {};
  }
}

// ── the router ─────────────────────────────────────────────────────────────

/** The sample's answer to one same-origin call, or null to let it through. */
async function answer(s: State, url: URL, method: string, body: () => Promise<Record<string, unknown>>): Promise<Response | null> {
  const path = url.pathname.replace(/\/+$/, "");
  const parts = path.split("/").filter(Boolean);

  if (parts[0] === "api" && parts[1] === "profiles" && parts[2] === "me") {
    const world = s.worlds[s.current];
    const rest = parts.slice(3).join("/");
    if (rest === "" && method === "GET") return json(me(s));
    if (rest === "" && method === "PATCH") {
      world.profile = applyPatch(world.profile, (await body()) as ProfilePatch);
      return json(me(s));
    }
    if (rest === "rack" && method === "PUT") return json(setRack(world, ((await body()).bays as (string | null)[]) ?? []));
    if (parts[3] === "gpus" && parts[5] === "pause" && (method === "PUT" || method === "DELETE")) {
      return json(pause(world, decodeURIComponent(parts[4] ?? ""), method === "PUT"));
    }
    if (parts[3] === "reviews" && parts[5] === "reply" && method === "PUT") {
      const id = Number(parts[4]);
      const reply = String((await body()).reply ?? "");
      const items = world.reviews.items.map((r) => (r.id === id ? { ...r, reply, replied_at: new Date().toISOString() } : r));
      world.reviews = { ...world.reviews, items };
      const review = items.find((r) => r.id === id);
      return review ? json(review) : missing();
    }
    if (rest === "stars" && method === "GET") return json({ items: [] });
    if (rest === "partner/facts" && method === "PUT" && world.profile.partner) {
      const declared = ((await body()).facts as { key: string; value: string }[]) ?? [];
      world.profile = { ...world.profile, partner: { ...world.profile.partner, declared } };
      return json({ declared });
    }
    return method === "GET" ? missing() : refuse();
  }

  if (parts[0] === "api" && parts[1] === "profiles" && parts[2] && isSample(decodeURIComponent(parts[2]))) {
    const handle = decodeURIComponent(parts[2]) as SampleHandle;
    const world = s.worlds[handle];
    const rest = parts.slice(3);
    const what = rest.join("/");
    if (method === "GET") {
      if (what === "") return json(profileFor(s, handle));
      if (what === "pod") return json(podFor(s, handle));
      if (what === "record") return json(world.record);
      if (what === "reviews") return json(reviewsFor(s, handle, url));
      if (what === "regulars") return json(world.regulars);
      if (what === "activity") return json(activityFor(s, handle, url));
      if (rest[0] === "gpus" && rest[2] === "bench") {
        const bench = benchFor(s, handle, decodeURIComponent(rest[1] ?? ""));
        return bench ? json(bench) : missing();
      }
      return missing();
    }
    if (what === "star" && (method === "PUT" || method === "DELETE")) {
      const on = method === "PUT";
      const was = world.profile.stars;
      const stars = { count: was.count + (on === was.starred_by_me ? 0 : on ? 1 : -1), starred_by_me: on };
      world.profile = { ...world.profile, stars };
      return json(stars);
    }
    if (rest[0] === "gpus" && rest[2] === "notify" && (method === "PUT" || method === "DELETE")) {
      const on = method === "PUT";
      setGpu(world, decodeURIComponent(rest[1] ?? ""), (g) => ({ ...g, notify_requested: on }));
      return json({ notify_requested: on });
    }
    if (what === "reviews" && method === "POST") {
      const b = await body();
      const eligibility = world.reviews.eligibility;
      const review: Review = {
        id: Date.now(),
        author: { handle: null, display_name: "You", avatar_url: null },
        stars: Number(b.stars) || 5,
        body: String(b.body ?? ""),
        tags: (b.tags as ReviewTag[]) ?? [],
        gpu_model: eligibility?.gpu_model ?? "",
        job_seconds: eligibility?.job_seconds ?? 0,
        created_at: new Date().toISOString(),
        reply: null,
        replied_at: null,
        mine: true,
      };
      world.reviews = { ...world.reviews, count: world.reviews.count + 1, items: [review, ...world.reviews.items], eligibility: null };
      return json(review);
    }
    return refuse();
  }

  // The people a sample names (its regulars, its reviewers) are invented: their
  // handles are never looked up, so a real account with the same handle never
  // appears on a sample.
  if (parts[0] === "api" && parts[1] === "profiles" && parts[2] && method === "GET") return missing();

  if (path === "/hosts" && method === "GET") {
    return json({ hosts: s.viewer === "owner" ? s.worlds[s.current].hosts : [] });
  }
  if (parts[0] === "api" && parts[1] === "hosts" && parts[3] === "availability" && method === "PATCH") {
    const world = s.worlds[s.current];
    const id = decodeURIComponent(parts[2] ?? "");
    const host = world.hosts.find((h) => h.host_id === id);
    if (!host) return refuse();
    const accepting = Boolean((await body()).accepting_jobs);
    const next: Host = { ...host, status: accepting ? "active" : "draining", version: (host.version ?? 0) + 1 };
    world.hosts = world.hosts.map((h) => (h.host_id === id ? next : h));
    return json({ ok: true, host: next });
  }
  if (path === "/instance" && method === "POST") return launch(s, await body());
  if (parts[0] === "instance" && parts[1]?.startsWith("sample-run-") && method === "GET") return launchStatus(s, parts[1]);

  if (method === "GET" || method === "HEAD") return null;
  if (path.startsWith("/api/auth/")) return null;
  return refuse();
}

async function sampleFetch(input: RequestInfo | URL, init?: RequestInit): Promise<Response> {
  const real = original ?? fetch;
  const s = state;
  if (!s) return real(input, init);
  const request = typeof Request !== "undefined" && input instanceof Request ? input : null;
  const url = new URL(request ? request.url : String(input), window.location.href);
  if (url.origin !== window.location.origin) return real(input, init);
  const method = (init?.method ?? request?.method ?? "GET").toUpperCase();
  const hit = await answer(s, url, method, () => readBody(init, request));
  return hit ?? real(input, init);
}

// ── turning it on and off ──────────────────────────────────────────────────

/** Start answering for the samples; returns the function that stops it. */
export function activateSampleApi(worlds: SampleWorlds, current: SampleHandle, viewer: SampleViewer): () => void {
  state = { worlds: structuredClone(worlds), current, viewer, launches: new Map() };
  installs += 1;
  if (installs === 1) {
    original = window.fetch;
    window.fetch = sampleFetch as typeof fetch;
  }
  emit();
  return () => {
    installs -= 1;
    if (installs > 0) return;
    state = null;
    // Put the browser's own fetch back, unless something wrapped ours since (it then passes through).
    if (window.fetch === sampleFetch && original) window.fetch = original;
    emit();
  };
}

/** Which sample is shown and as whom: the owner, or a signed-in visitor. */
export function setSampleView(current: SampleHandle, viewer: SampleViewer) {
  if (!state) return;
  state.current = current;
  state.viewer = viewer;
  emit();
}

/** The profile the page starts from, as `viewer` sees it. */
export function sampleProfile(handle: SampleHandle, viewer: SampleViewer): PublicProfile | null {
  return state ? profileFor({ ...state, viewer }, handle) : null;
}

function subscribe(listener: () => void) {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

/**
 * Answers for the samples while the calling page is mounted; true once it is
 * answering. `current` and `viewer` are where it starts: the page changes them
 * with `setSampleView` in the same click that changes what it shows, so the
 * profile's first reads already see the new view.
 */
export function useSampleApi(worlds: SampleWorlds | null, current: SampleHandle, viewer: SampleViewer): boolean {
  const start = useRef({ current, viewer });
  useEffect(() => {
    start.current = { current, viewer };
  });
  useEffect(() => {
    if (!worlds) return;
    return activateSampleApi(worlds, start.current.current, start.current.viewer);
  }, [worlds]);
  return useSyncExternalStore(subscribe, () => state !== null, () => false);
}
