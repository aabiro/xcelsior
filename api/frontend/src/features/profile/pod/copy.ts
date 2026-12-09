/**
 * The rack's words: a GPU's status line, an activity item's sentence and when
 * it happened, and a launch refusal in plain language with the fix. Pure;
 * the translator is passed in.
 */
import type { ActivityItem, ActivityKind, GpuState, HostStatus, PodGpu } from "@/lib/profile-api";
import { ApiError } from "@/lib/api";
import { formatMicrosAmount, numberLocale, relativeAgo } from "../format";
import { agoText, tf, type Translate } from "../text";
import { hms } from "./rack";

/** The colour a status or an activity item takes (the `pf-st--*` classes). */
export type Tone = GpuState | "move" | "pod";

export function stateLabel(t: Translate, state: GpuState): string {
  return t(`profile.pod.st.${state}`);
}

/** "$0.49/hr" from integer micros, or null with no rate. */
export function rateText(t: Translate, micros: number | null, locale: string): string | null {
  return micros === null ? null : tf(t, "profile.pod.per_hour", { price: formatMicrosAmount(micros, locale) });
}

/** How long a running job has run, from `busy_since`; empty before the clock is known. */
export function runningFor(gpu: Pick<PodGpu, "busy_since">, now: number | null): string {
  if (now === null || !gpu.busy_since) return "";
  const at = Date.parse(gpu.busy_since);
  return Number.isFinite(at) ? hms(now - at) : "";
}

/** The second line of a GPU's status: its rate, its timer, whose pause, its check, when it was seen. */
export function stateDetail(
  t: Translate,
  gpu: PodGpu,
  opts: { isOwner: boolean; now: number | null; host: Pick<HostStatus, "online" | "last_report_at">; locale: string },
): string {
  switch (gpu.state) {
    case "idle":
      return rateText(t, gpu.rate_micros_per_hour.on_demand, opts.locale) ?? t("profile.pod.no_rate");
    case "busy": {
      const time = runningFor(gpu, opts.now);
      return gpu.mine && !opts.isOwner ? tf(t, "profile.pod.yours", { time }).trim() : time;
    }
    case "host":
    case "hold":
      return t("profile.pod.not_offered");
    case "paused":
      return t(opts.isOwner ? "profile.pod.by_you" : "profile.pod.by_host");
    case "verify":
      return tf(t, "profile.pod.check_n", { n: gpu.checks_passed ?? 0, total: gpu.checks_total });
    case "off": {
      const ago = !opts.host.online ? agoText(t, opts.host.last_report_at, opts.now) : null;
      return ago ? tf(t, "profile.pod.seen_ago", { ago }) : t("profile.pod.not_reporting");
    }
  }
}

// ── activity ──────────────────────────────────────────────────────────────

const TONE: Record<ActivityKind, Tone> = {
  rented: "busy",
  finished: "idle",
  online_again: "idle",
  verifying: "verify",
  verified: "idle",
  host_using: "host",
  host_done: "idle",
  paused: "paused",
  resumed: "idle",
  racked: "move",
  moved: "move",
  unracked: "move",
  pod_level: "pod",
};

export function activityTone(kind: ActivityKind): Tone {
  return TONE[kind];
}

function spanText(t: Translate, params: ActivityItem["params"], locale: string): string | null {
  const fmt = (n: number) => n.toLocaleString(numberLocale(locale), { maximumFractionDigits: 1 });
  if (typeof params.hours === "number") return tf(t, "profile.time.h", { n: fmt(params.hours) });
  if (typeof params.minutes === "number") return tf(t, "profile.time.min", { n: fmt(params.minutes) });
  return null;
}

/** One activity item as a sentence. Nothing in it names the job, its image or its renter. */
export function activityText(t: Translate, item: ActivityItem, opts: { isOwner: boolean; locale: string }): string {
  const mine = item.mine && !opts.isOwner;
  const span = spanText(t, item.params, opts.locale);
  const bay = (item.params.bay ?? 0) + 1;
  switch (item.kind) {
    case "rented":
      return t(mine ? "profile.pod.feed.rented_mine" : "profile.pod.feed.rented");
    case "finished":
      return span
        ? tf(t, mine ? "profile.pod.feed.finished_mine" : "profile.pod.feed.finished", { span })
        : t("profile.pod.feed.finished_plain");
    case "online_again":
      return span ? tf(t, "profile.pod.feed.online_again", { span }) : t("profile.pod.feed.online_again_plain");
    case "host_done":
      return span ? tf(t, "profile.pod.feed.host_done", { span }) : t("profile.pod.feed.host_done_plain");
    case "paused":
      return t(opts.isOwner ? "profile.pod.feed.paused_owner" : "profile.pod.feed.paused");
    case "racked":
      return tf(t, "profile.pod.feed.racked", { n: bay });
    case "moved":
      return tf(t, "profile.pod.feed.moved", { n: bay });
    case "pod_level":
      return item.params.level && item.params.level > 2
        ? tf(t, "profile.pod.feed.pod_level", { n: item.params.level })
        : t("profile.pod.feed.pod_level_2");
    default:
      return t(`profile.pod.feed.${item.kind}`);
  }
}

/** "Now", "4 min ago", "3 h ago"; empty before the clock is known. */
export function activityWhen(t: Translate, at: string, now: number | null): string {
  if (now === null) return "";
  const ago = relativeAgo(at, now);
  if (!ago) return "";
  if (ago.unit === "s") return t("profile.pod.now");
  return tf(t, "profile.pod.ago", { t: agoText(t, at, now) ?? "" });
}

// ── a launch the API refused ──────────────────────────────────────────────

export type LaunchProblem =
  | "sign_in"
  | "balance"
  | "suspended"
  | "blocked"
  | "gone"
  | "paused"
  | "busy"
  | "limit"
  | "short"
  | "viewer"
  | "other";

/** What went wrong with a launch, from the API's status and message. */
export function launchProblem(err: unknown): LaunchProblem {
  if (!(err instanceof ApiError)) return "other";
  const body = err.body as { detail?: unknown; error?: { message?: unknown } } | undefined;
  const detail = String(
    (typeof body?.detail === "string" ? body.detail : null) ??
      (typeof body?.error?.message === "string" ? body.error.message : null) ??
      err.message ??
      "",
  );
  switch (err.status) {
    case 401:
      return "sign_in";
    case 402:
      return /suspend/i.test(detail) ? "suspended" : "balance";
    case 403:
      // An account suspended by security policy, or a key that may not launch.
      return /suspend/i.test(detail) ? "blocked" : "viewer";
    case 404:
      return "gone";
    case 409:
      return /paused|not renting/i.test(detail) ? "paused" : "busy";
    case 422:
      return /spend_cap_too_small|spending limit/i.test(detail) ? "short" : "other";
    case 429:
      return "limit";
    case 503:
      return "busy";
    default:
      return "other";
  }
}

/** Where a refusal is fixed, when the renter can fix it. */
export function launchFix(problem: LaunchProblem, loginHref: string): { key: string; href: string } | null {
  switch (problem) {
    case "sign_in":
      return { key: "profile.pod.launch.fix.sign_in", href: loginHref };
    case "balance":
      return { key: "profile.pod.launch.fix.balance", href: "/dashboard/billing?topup=true" };
    case "suspended":
      return { key: "profile.pod.launch.fix.suspended", href: "/dashboard/billing" };
    case "limit":
      return { key: "profile.pod.launch.fix.limit", href: "/dashboard/instances" };
    default:
      return null;
  }
}
