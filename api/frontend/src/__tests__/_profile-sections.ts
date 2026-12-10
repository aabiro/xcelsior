/**
 * Shared pieces for the profile section tests (record, protection, reviews,
 * partner, starred hosts): a profile to render and a `useLocale` that reads
 * the real English dictionary, so a test sees the copy a visitor sees.
 */
import en from "@/lib/i18n/en";
import { withMcpToolCount } from "@/lib/mcp-tool-count";
import type { PublicProfile, Review, ReviewsPage } from "@/lib/profile-api";

export function translate(key: string, vars?: Record<string, string | number>): string {
  let str = withMcpToolCount(en[key] ?? key);
  if (vars) for (const [k, v] of Object.entries(vars)) str = str.replaceAll(`{${k}}`, String(v));
  return str;
}

/** The module `vi.mock("@/lib/locale", …)` returns. */
export function localeModule() {
  const value = { t: translate, locale: "en" as const, displayLocale: "en" as const, toggleLocale: () => {} };
  return { useLocale: () => value };
}

export function makeProfile(overrides: Partial<PublicProfile> = {}): PublicProfile {
  return {
    handle: "tester",
    kind: "member",
    card_number: null,
    display_name: "Test Host",
    avatar_url: null,
    is_public: true,
    is_owner: false,
    tagline: "",
    about: "",
    title: null,
    backdrop: "grid",
    frame: "operator",
    links: { github: "", huggingface: "", website: "" },
    presence: { state: "online", last_seen_at: null },
    host: { online: true, last_report_at: null, hold: false, free_gpus: 1, pod_count: 1 },
    tier: "operator",
    keeps_bps: null,
    stats: null,
    show_earnings: false,
    facts: {
      location: null,
      joined_at: "2026-01-05T00:00:00Z",
      founding: false,
      sla_tier: null,
      sla_target_pct: null,
      identity_verified: false,
      payouts_verified: false,
      gpus_verified: 1,
      gpus_total: 1,
    },
    badges: [],
    showcase: [],
    ladder: null,
    road_ahead: null,
    protection: null,
    stars: { count: 0, starred_by_me: false },
    viewer: { signed_in: true, can_message: false, can_star: true, blocked: false },
    partner: null,
    share: { url: "", badge_svg_url: "" },
    ...overrides,
  };
}

export function makeReviewsPage(overrides: Partial<ReviewsPage> = {}): ReviewsPage {
  return {
    count: 0,
    praise: { uptime: 0, speed: 0, card_choice: 0, value: 0 },
    renters: 0,
    repeat_renters: 0,
    models: [],
    items: [],
    next_cursor: null,
    eligibility: null,
    ...overrides,
  };
}

export function makeReview(id: number, stars: number, over: Partial<Review> = {}): Review {
  return {
    id,
    author: { handle: `renter${id}`, display_name: `Renter ${id}`, avatar_url: null },
    stars,
    body: `Run ${id} went fine.`,
    tags: ["uptime"],
    gpu_model: "RTX 4090",
    job_seconds: 6 * 3600,
    created_at: "2026-11-20T12:00:00Z",
    reply: null,
    replied_at: null,
    mine: false,
    ...over,
  };
}
