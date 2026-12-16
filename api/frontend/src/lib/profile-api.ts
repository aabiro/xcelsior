/**
 * Public profiles: the shapes `/api/profiles/*` returns and the browser calls
 * that read and change them.
 *
 * This file is the contract between the FastAPI routes (`api/routes/profiles.py`,
 * `api/routes/pod.py`) and the profile page (`src/features/profile`). Every
 * figure is a fact the platform recorded; the page formats it and never
 * invents one. Money is integer micros; times are ISO 8601 strings in UTC.
 * Labels, colours and shapes are the page's job, so the API sends keys
 * (`state: "idle"`, `kind: "finished"`), not copy.
 */
import { apiFetch } from "@/lib/api";

export type ProfileKind = "member" | "partner";
export type TierKey = "operator" | "veteran" | "elite" | "zenith";
export type Backdrop = "grid" | "aurora" | "foil" | "nebula";
export type Frame = TierKey;
export type ReviewTag = "uptime" | "speed" | "card_choice" | "value";

/** What a GPU is doing, as the worker last reported it. */
export type GpuState =
  | "idle" // offered and free: a renter can launch it
  | "busy" // a job is running on it
  | "host" // the owner is using it, so it is not offered
  | "paused" // the owner stopped offering it
  | "hold" // a security re-check is due; free GPUs are held back
  | "verify" // the worker is still running the verification checks
  | "off"; // the worker stopped reporting

export interface Presence {
  /** `hidden` when the person turned presence off; then `last_seen_at` is null. */
  state: "online" | "offline" | "hidden";
  last_seen_at: string | null;
}

export interface BadgeProgress {
  current: number;
  target: number;
  unit: "days" | "hours" | "jobs" | "percent";
}

export interface Badge {
  key: string;
  status: "earned" | "next" | "locked";
  earned_at: string | null;
  /** Toward the badge; null once earned or when the badge has no measure. */
  progress: BadgeProgress | null;
  rarity: "common" | "rare" | "epic" | "legendary";
  /** Share of hosts with a public profile who hold it, 0-100; null with too few hosts to say. */
  held_by_pct: number | null;
  /** The badge's own threshold (100 for Century, 30 for Clean 30, ...), for copy. */
  requirement: { value: number; unit: BadgeProgress["unit"] } | null;
}

export interface TierRequirement {
  key: "days_hosted" | "counted_jobs" | "success_pct" | "uptime_pct" | "no_drops_days";
  target: number;
  current: number;
  met: boolean;
  /** counted_jobs: the shortest job that counts, and the most of them one renter may supply (hosts/ladder.py). */
  min_minutes?: number;
  max_renter_pct?: number;
  /** success_pct, uptime_pct: the days they are measured over. */
  window_days?: number;
}

export type TierPerk =
  | "payout"
  | "card_art"
  | "frame"
  | "featured"
  | "priority_support";

export interface TierStep {
  key: TierKey;
  status: "earned" | "current" | "next" | "ahead";
  /**
   * The weekdays (Monday = 0) automatic withdrawals run at this tier, from
   * `PAYOUT_WEEKDAYS` in hosts/ladder.py. What a tier changes is when a host is
   * paid and its standing, never what it keeps.
   */
  payout_weekdays: number[];
  /** When the profile's owner reached it; null if never. */
  since: string | null;
  requirements: TierRequirement[];
  perks: TierPerk[];
  /** The card art and frame this tier unlocks. */
  unlocks: { backdrop: Backdrop | null; frame: Frame };
}

export interface Ladder {
  current: TierKey;
  steps: TierStep[];
}

export interface ProfileStats {
  uptime_30d_pct: number | null;
  sla_target_pct: number | null;
  job_success_pct: number | null;
  /** "Top n% of hosts" by success rate; null with too few hosts to rank. */
  success_top_pct: number | null;
  hours_served: number;
  hours_served_7d: number;
  /** Null unless the viewer is the owner or the owner chose to show earnings. */
  earned_micros: number | null;
  earned_7d_micros: number | null;
  clean_streak_days: number;
  best_streak_days: number;
  renters: number;
  repeat_renters: number;
  jobs_run: number;
  jobs_7d: number;
}

export interface ProtectionLayer {
  key: "hardware" | "stack" | "worker" | "container" | "volumes";
  status: "ok" | "due" | "unknown";
  checked_at: string | null;
  /** Proof for the layer. Absent fields were not reported. */
  evidence: {
    gpus_matched?: number;
    runc?: string;
    container_toolkit?: string;
    container_toolkit_required?: string;
    driver?: string;
    docker?: string;
    worker_version?: string;
    signature_valid?: boolean;
  };
}

export interface Protection {
  checked_at: string | null;
  layers: ProtectionLayer[];
}

export interface HostStatus {
  online: boolean;
  last_report_at: string | null;
  /** A security re-check is due: free GPUs are held back, running jobs continue. */
  hold: boolean;
  free_gpus: number;
  /** Verified GPUs racked; 2 or more makes a pod. */
  pod_count: number;
}

export interface ProfileFacts {
  /** ISO 3166 codes; the page names them, country first. */
  /** `subdivision_name` is the ISO name, for visitors who cannot read the location catalog. */
  location: { country: string; subdivision: string | null; subdivision_name?: string | null } | null;
  joined_at: string;
  founding: boolean;
  sla_tier: string | null;
  sla_target_pct: number | null;
  identity_verified: boolean;
  payouts_verified: boolean;
  gpus_verified: number;
  gpus_total: number;
}

export interface ProfileLinks {
  github: string;
  huggingface: string;
  website: string;
}

/** A partner's path, in the order the hero draws it. Mirrors `PARTNER_STAGES` in core/profiles.py. */
export type PartnerStage = "listed" | "verified" | "core";

export interface PartnerStep {
  stage: PartnerStage;
  /** When it was reached (UTC ISO 8601); null for a step not reached yet. */
  reached_at: string | null;
}

export interface PartnerSection {
  /** Stated by the partner, shown apart from what jobs observed. */
  declared: { key: string; value: string }[];
  /** Measured from jobs the platform scheduled on the partner's hosts. */
  observed: {
    hosts: number;
    gpus: number;
    gpus_verified: number;
    uptime_30d_pct: number | null;
    job_success_pct: number | null;
    hours_served: number;
  };
  team: { handle: string; display_name: string; avatar_url: string | null; role: string }[];
  /**
   * Every stage, always in `PartnerStage` order. Listed: when an admin first made
   * the account a partner. Verified: when the first completed counted job on a
   * host it owns ended. Core: when an operator placed it on core.
   */
  path: PartnerStep[];
}

export interface PublicProfile {
  handle: string;
  kind: ProfileKind;
  /** The number on the card: "0007" for a host (first admission, founding cohort first),
   *  "P-003" for a partner (the order partners were listed), null for anyone who never hosted. */
  card_number: string | null;
  display_name: string;
  avatar_url: string | null;
  is_public: boolean;
  /** The viewer owns this profile. */
  is_owner: boolean;
  tagline: string;
  about: string;
  /**
   * The title on the card: the tier's name or an earned badge's title. Null for
   * an account that holds no tier and wears no badge title (a renter).
   */
  title: { source: "tier" | "badge"; key: string } | null;
  backdrop: Backdrop;
  frame: Frame;
  links: ProfileLinks;
  presence: Presence;
  /** Null for an account with no host. */
  host: HostStatus | null;
  tier: TierKey | null;
  stats: ProfileStats | null;
  show_earnings: boolean;
  facts: ProfileFacts;
  badges: Badge[];
  /** Up to three earned badge keys, in the owner's order. */
  showcase: string[];
  ladder: Ladder | null;
  /** What hosting unlocks, for an account that has never had a host admitted; null otherwise. */
  road_ahead: { steps: TierStep[] } | null;
  protection: Protection | null;
  stars: { count: number; starred_by_me: boolean };
  viewer: {
    signed_in: boolean;
    can_message: boolean;
    can_star: boolean;
    /** The viewer has blocked this person. */
    blocked: boolean;
  };
  partner: PartnerSection | null;
  share: {
    url: string;
    badge_svg_url: string;
    /** A sample profile's badge as a data URI (core/sample_profiles.py); real profiles never carry it. */
    badge_inline?: string;
  };
}

export interface PodGpu {
  gpu_device_id: string;
  /** The host it is in: a launch on this exact card names it with `gpu_device_id`. */
  host_id: string;
  model: string;
  vram_gb: number;
  /** The machine it is in, as its owner named it. */
  host_name: string;
  state: GpuState;
  busy_since: string | null;
  /** The viewer's own job is running on it. */
  mine: boolean;
  /** Paused by the owner while a job runs: it stops being offered when the job ends. */
  pause_pending: boolean;
  checks_passed: number | null;
  checks_total: number;
  verified_at: string | null;
  benched_at: string | null;
  /** From the published rate card; null when the card has no rate for the model. */
  rate_micros_per_hour: { on_demand: number | null };
  /** The viewer asked to hear when it is free. */
  notify_requested: boolean;
}

/** What a pod's level holds: its tag (2 GPUs), sweeps placed on it first (4), the holo rack frame (8). */
export type PodPerk = "pod_tag" | "sweeps_first" | "holo_frame";

export interface Pod {
  /** gpu_device_id per bay, or null for an empty bay. Four bays, growing to eight. */
  bays: (string | null)[];
  /** The owner's unracked GPUs. Always empty for anyone else. */
  tray: string[];
  gpus: Record<string, PodGpu>;
  count: number;
  /** 0 until a verified GPU is racked; then 1, 4 or 8 (hosts/pod.py POD_LEVELS). */
  level: 0 | 1 | 4 | 8;
  /** The perks the pod's level holds, lowest level first. */
  perks: PodPerk[];
  host: HostStatus;
}

export interface GpuBench {
  gpu_device_id: string;
  title: string;
  ran_at: string | null;
  bench_version: string;
  /** The run's verdict ("pass", "fail"); a card that failed under load carries no figures. */
  verdict: string | null;
  /** How many cards were under load together in the run, so its heat is the box at that load. */
  concurrent_gpus: number | null;
  allocatable_vram_gb: number | null;
  sustained_clock_mhz: number | null;
  peak_temp_c: number | null;
  thermal_throttle_pct: number | null;
  /** This card against the median of the same model on Xcelsior. */
  perf: {
    fp16_tflops: { value: number | null; median: number | null };
    memory_bandwidth_gbps: { value: number | null; median: number | null };
    pcie_h2d_gbps: { value: number | null; median: number | null };
  };
  system: {
    pcie: string | null;
    cpu: string | null;
    cpu_cores: number | null;
    cpu_threads: number | null;
    ram_gb: number | null;
    disk: string | null;
    /** Free space on the Docker disk, in GiB as the worker measured it. */
    disk_free_gb: number | null;
    network: string | null;
  };
}

export type ActivityKind =
  | "rented"
  | "finished"
  | "online_again"
  | "verifying"
  | "verified"
  | "host_using"
  | "host_done"
  | "paused"
  | "resumed"
  | "racked"
  | "moved"
  | "unracked"
  | "pod_level";

export interface ActivityItem {
  id: string;
  at: string;
  gpu_device_id: string | null;
  kind: ActivityKind;
  params: { hours?: number; minutes?: number; bay?: number; level?: number };
  /** The viewer's own job. */
  mine: boolean;
  /** Only the owner sees it (tray and rack moves). */
  owner_only: boolean;
}

export interface ProfileRecord {
  /** One entry per UTC day, oldest first, ending today: hours served, or paused, and that
   *  day's uptime across the account's hosts (null when nothing was observed: a gap). */
  days: { day: string; hours: number; paused: boolean; uptime_pct: number | null }[];
  /** Hours served per calendar month since the host started, oldest first. */
  months: { month: string; hours: number }[];
  /** Ended jobs by length. Job contents are never recorded. */
  job_lengths: { under_1h: number; h1_to_8: number; h8_to_24: number; multi_day: number };
}

export interface ReviewAuthor {
  handle: string | null;
  display_name: string;
  avatar_url: string | null;
}

export interface Review {
  id: number;
  author: ReviewAuthor;
  stars: number;
  body: string;
  tags: ReviewTag[];
  gpu_model: string;
  job_seconds: number;
  created_at: string;
  reply: string | null;
  replied_at: string | null;
  mine: boolean;
}

export interface ReviewEligibility {
  job_id: string;
  gpu_model: string;
  job_seconds: number;
  ended_at: string;
}

export interface ReviewsPage {
  count: number;
  praise: Record<ReviewTag, number>;
  renters: number;
  repeat_renters: number;
  /** GPU models that have reviews, for the filter. */
  models: string[];
  items: Review[];
  next_cursor: string | null;
  /** The viewer's newest reviewable job here, or null. */
  eligibility: ReviewEligibility | null;
}

/** Who rented here: everyone with a public profile is named, the rest only counted. */
export interface Regulars {
  renters: number;
  /** Renters who came back for another job. */
  returning: number;
  /** Renters with a public handle, most runs first. */
  people: { handle: string; display_name: string; avatar_url: string | null; runs: number; since: string }[];
  /** Renters without a public profile, counted but not named. */
  others: number;
}

export interface StarredHost {
  handle: string;
  display_name: string;
  avatar_url: string | null;
  tier: TierKey | null;
  online: boolean;
  free_gpus: number;
  gpu_models: string[];
  starred_at: string;
}

export interface MyProfile {
  /** Null until the account claims a username. */
  handle: string | null;
  profile: PublicProfile | null;
  options: {
    titles: { source: "tier" | "badge"; key: string }[];
    backdrops: { key: Backdrop; unlocked: boolean; requires: TierKey | "pod" | null }[];
    frames: { key: Frame; unlocked: boolean }[];
    earned_badges: string[];
  };
}

export interface ProfilePatch {
  is_public?: boolean;
  tagline?: string;
  about?: string;
  title?: { source: "tier" | "badge"; key: string };
  backdrop?: Backdrop;
  frame?: Frame;
  show_earnings?: boolean;
  show_presence?: boolean;
  links?: Partial<ProfileLinks>;
  showcase?: string[];
}

const P = "/api/profiles";
const h = (handle: string) => `${P}/${encodeURIComponent(handle)}`;
const json = (method: string, body?: unknown): RequestInit => ({
  method,
  ...(body === undefined ? {} : { body: JSON.stringify(body) }),
});

export const profileApi = {
  get: (handle: string) => apiFetch<PublicProfile>(h(handle)),
  pod: (handle: string) => apiFetch<Pod>(`${h(handle)}/pod`),
  bench: (handle: string, gpuId: string) =>
    apiFetch<GpuBench>(`${h(handle)}/gpus/${encodeURIComponent(gpuId)}/bench`),
  activity: (handle: string, gpuId?: string) =>
    apiFetch<{ items: ActivityItem[] }>(
      `${h(handle)}/activity${gpuId ? `?gpu=${encodeURIComponent(gpuId)}` : ""}`,
    ),
  record: (handle: string) => apiFetch<ProfileRecord>(`${h(handle)}/record`),
  reviews: (handle: string, opts: { model?: string; cursor?: string } = {}) => {
    const q = new URLSearchParams();
    if (opts.model) q.set("model", opts.model);
    if (opts.cursor) q.set("cursor", opts.cursor);
    const s = q.toString();
    return apiFetch<ReviewsPage>(`${h(handle)}/reviews${s ? `?${s}` : ""}`);
  },
  regulars: (handle: string) => apiFetch<Regulars>(`${h(handle)}/regulars`),
  star: (handle: string) => apiFetch<PublicProfile["stars"]>(`${h(handle)}/star`, json("PUT")),
  unstar: (handle: string) => apiFetch<PublicProfile["stars"]>(`${h(handle)}/star`, json("DELETE")),
  notifyWhenFree: (handle: string, gpuId: string) =>
    apiFetch<{ notify_requested: boolean }>(
      `${h(handle)}/gpus/${encodeURIComponent(gpuId)}/notify`,
      json("PUT"),
    ),
  cancelNotify: (handle: string, gpuId: string) =>
    apiFetch<{ notify_requested: boolean }>(
      `${h(handle)}/gpus/${encodeURIComponent(gpuId)}/notify`,
      json("DELETE"),
    ),
  postReview: (
    handle: string,
    body: { job_id: string; stars: number; tags: ReviewTag[]; body: string },
  ) => apiFetch<Review>(`${h(handle)}/reviews`, json("POST", body)),

  me: () => apiFetch<MyProfile>(`${P}/me`),
  update: (patch: ProfilePatch) => apiFetch<MyProfile>(`${P}/me`, json("PATCH", patch)),
  setRack: (bays: (string | null)[]) => apiFetch<Pod>(`${P}/me/rack`, json("PUT", { bays })),
  pauseGpu: (gpuId: string) =>
    apiFetch<Pod>(`${P}/me/gpus/${encodeURIComponent(gpuId)}/pause`, json("PUT")),
  resumeGpu: (gpuId: string) =>
    apiFetch<Pod>(`${P}/me/gpus/${encodeURIComponent(gpuId)}/pause`, json("DELETE")),
  replyToReview: (reviewId: number, reply: string) =>
    apiFetch<Review>(`${P}/me/reviews/${reviewId}/reply`, json("PUT", { reply })),
  starred: () => apiFetch<{ items: StarredHost[] }>(`${P}/me/stars`),
  /** Partner profiles only: replaces every declared fact (at most 24). */
  setPartnerFacts: (facts: PartnerSection["declared"]) =>
    apiFetch<{ declared: PartnerSection["declared"] }>(
      `${P}/me/partner/facts`,
      json("PUT", { facts }),
    ),
};

/** One account as the admin partners page sees it (`GET /api/admin/profiles`). */
export interface AdminProfileAccount {
  user_id: string;
  email: string;
  name: string;
  handle: string | null;
  kind: "member" | "partner";
  hosts: number;
  listed_at: string | null;
  verified_at: string | null;
  core_at: string | null;
}

const A = "/api/admin/profiles";

/** Platform admin, at a first-party session: the server refuses tokens and connectors. */
export const adminProfileApi = {
  /** Every partner, or the one account `q` names (id, email or handle). */
  find: (q?: string) =>
    apiFetch<{ accounts: AdminProfileAccount[] }>(
      q ? `${A}?q=${encodeURIComponent(q)}` : A,
    ),
  setKind: (userId: string, kind: "member" | "partner") =>
    apiFetch<{ ok: boolean; user_id: string; kind: string }>(
      `${A}/${encodeURIComponent(userId)}/kind`,
      json("PUT", { kind }),
    ),
  setCore: (userId: string, on: boolean) =>
    apiFetch<{ ok: boolean; user_id: string; core_since: string | null }>(
      `${A}/${encodeURIComponent(userId)}/core`,
      json(on ? "PUT" : "DELETE"),
    ),
};
