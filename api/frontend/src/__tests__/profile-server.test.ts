import { afterEach, describe, expect, it, vi } from "vitest";

const jar = vi.hoisted(() => ({ cookie: null as string | null }));
vi.mock("next/headers", () => ({
  headers: async () => new Headers(jar.cookie ? { cookie: jar.cookie } : {}),
}));

import en from "@/lib/i18n/en";
import type { PublicProfile } from "@/lib/profile-api";
import {
  fetchProfile,
  fetchPublicProfileIndex,
  jsonLdScript,
  hasSessionCookie,
  plausibleHandle,
  profileDescription,
  readProfileForRequest,
  profileJsonLd,
  profileMetadata,
  profileRedirectTarget,
} from "@/lib/profile-server";

const t = (key: string) => (en as Record<string, string>)[key] ?? key;

function profile(over: Partial<PublicProfile> = {}): PublicProfile {
  return {
    handle: "kestrel",
    kind: "member",
    card_number: null,
    display_name: "Kestrel",
    avatar_url: null,
    is_public: true,
    is_owner: false,
    tagline: "Two 4090s in a cold basement.",
    about: "",
    title: { source: "tier", key: "veteran" },
    backdrop: "grid",
    frame: "veteran",
    links: { github: "kestrel", huggingface: "", website: "" },
    presence: { state: "online", last_seen_at: null },
    host: { online: true, last_report_at: null, hold: false, free_gpus: 1, pod_count: 2 },
    tier: "veteran",
    keeps_bps: 8700,
    stats: {
      uptime_30d_pct: 99.7,
      sla_target_pct: 99.5,
      job_success_pct: 99.1,
      success_top_pct: 6,
      hours_served: 3412,
      hours_served_7d: 64,
      earned_micros: null,
      earned_7d_micros: null,
      clean_streak_days: 47,
      best_streak_days: 82,
      renters: 186,
      repeat_renters: 76,
      jobs_run: 1164,
      jobs_7d: 21,
    },
    show_earnings: false,
    facts: {
      location: { country: "CA", subdivision: "ON" },
      joined_at: "2026-04-14T12:00:00Z",
      founding: true,
      sla_tier: "secure",
      sla_target_pct: 99.5,
      identity_verified: true,
      payouts_verified: true,
      gpus_verified: 2,
      gpus_total: 2,
    },
    badges: [],
    showcase: [],
    ladder: null,
    road_ahead: null,
    protection: null,
    stars: { count: 12, starred_by_me: false },
    viewer: { signed_in: false, can_message: false, can_star: false, blocked: false },
    partner: null,
    share: { url: "https://xcelsior.ca/@kestrel", badge_svg_url: "https://xcelsior.ca/@kestrel/badge.svg" },
    ...over,
  };
}

afterEach(() => vi.unstubAllGlobals());

describe("a profile asked for by another spelling redirects to its own handle", () => {
  it("redirects a renamed handle to the current one", () => {
    expect(profileRedirectTarget("old-name", profile())).toBe("/@kestrel");
  });

  it("redirects a different case to the canonical handle", () => {
    expect(profileRedirectTarget("Kestrel", profile())).toBe("/@kestrel");
  });

  it("leaves the profile's own handle where it is, with or without the @", () => {
    expect(profileRedirectTarget("kestrel", profile())).toBeNull();
    expect(profileRedirectTarget("%40kestrel", profile())).toBeNull();
  });
});

describe("only something shaped like a handle reaches the API", () => {
  it("accepts handles and refuses paths, dots and spaces", () => {
    expect(plausibleHandle("kestrel_2")).toBe("kestrel_2");
    expect(plausibleHandle("%40kestrel")).toBe("kestrel");
    expect(plausibleHandle("..")).toBeNull();
    expect(plausibleHandle("a%2Fb")).toBeNull();
    expect(plausibleHandle("two words")).toBeNull();
    expect(plausibleHandle("%E0%A4%A")).toBeNull();
  });

  it("answers missing without a request for an impossible handle", async () => {
    const fetchSpy = vi.fn();
    vi.stubGlobal("fetch", fetchSpy);
    expect(await fetchProfile("../admin")).toEqual({ kind: "missing" });
    expect(fetchSpy).not.toHaveBeenCalled();
  });
});

describe("the page reads the profile as the visitor", () => {
  it("forwards only the cookie and never caches a read made with one", async () => {
    const fetchSpy = vi.fn(async () => new Response(JSON.stringify(profile()), { status: 200 }));
    vi.stubGlobal("fetch", fetchSpy);
    const read = await fetchProfile("kestrel", { cookie: "xcelsior_session=abc" });
    expect(read.kind).toBe("ok");
    const [url, init] = fetchSpy.mock.calls[0] as unknown as [string, RequestInit & { next?: unknown }];
    expect(url).toMatch(/\/api\/profiles\/kestrel$/);
    expect(init.headers).toEqual({ accept: "application/json", cookie: "xcelsior_session=abc" });
    expect(init.cache).toBe("no-store");
    expect(init.next).toBeUndefined();
  });

  it("tells a missing profile from a failed read", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => new Response("{}", { status: 404 })));
    expect(await fetchProfile("kestrel")).toEqual({ kind: "missing" });
    vi.stubGlobal("fetch", vi.fn(async () => new Response("{}", { status: 503 })));
    expect(await fetchProfile("kestrel")).toEqual({ kind: "error" });
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => {
        throw new Error("down");
      }),
    );
    expect(await fetchProfile("kestrel")).toEqual({ kind: "error" });
  });
});

describe("a signed-out visitor's read is shared, a signed-in one never is", () => {
  afterEach(() => {
    jar.cookie = null;
    vi.unstubAllGlobals();
  });

  it("knows a session cookie from other cookies", () => {
    expect(hasSessionCookie("theme=dark; xcelsior_session=abc")).toBe(true);
    expect(hasSessionCookie("xcelsior_session=abc")).toBe(true);
    expect(hasSessionCookie("theme=dark; ph_id=1")).toBe(false);
    expect(hasSessionCookie("xcelsior_session=")).toBe(false);
    expect(hasSessionCookie(null)).toBe(false);
  });

  it("reads without a cookie and briefly cached when nobody is signed in", async () => {
    jar.cookie = "theme=dark";
    const fetchMock = vi.fn(async () => new Response(JSON.stringify(profile()), { status: 200 }));
    vi.stubGlobal("fetch", fetchMock);
    await readProfileForRequest("shared-anon");
    const init = (fetchMock.mock.calls[0] as unknown as [string, RequestInit & { next?: { revalidate: number } }])[1];
    expect(new Headers(init.headers).get("cookie")).toBeNull();
    expect(init.next?.revalidate).toBe(30);
  });

  it("reads as the visitor and uncached when they are signed in", async () => {
    jar.cookie = "xcelsior_session=abc";
    const fetchMock = vi.fn(async () => new Response(JSON.stringify(profile()), { status: 200 }));
    vi.stubGlobal("fetch", fetchMock);
    await readProfileForRequest("signed-in");
    const init = (fetchMock.mock.calls[0] as unknown as [string, RequestInit])[1];
    expect(new Headers(init.headers).get("cookie")).toBe("xcelsior_session=abc");
    expect(init.cache).toBe("no-store");
  });
});

describe("the head says who this is with the record's own figures", () => {
  it("titles the page with the name and handle and links the canonical URL", () => {
    const meta = profileMetadata(profile(), t, "en");
    expect(meta.title).toBe("Kestrel (@kestrel)");
    expect(meta.alternates?.canonical).toBe("https://xcelsior.ca/@kestrel");
    expect(meta.openGraph).toMatchObject({ type: "profile", url: "https://xcelsior.ca/@kestrel" });
    expect(meta.twitter).toMatchObject({ card: "summary_large_image" });
    expect(meta.robots).toEqual({ index: true, follow: true });
  });

  it("describes a host from the tagline, tier and stats", () => {
    expect(profileDescription(profile(), t, "en")).toBe(
      "Two 4090s in a cold basement · Veteran host on Xcelsior · 99.7% uptime · 3,412 hours served · 1,164 jobs run",
    );
  });

  it("says nothing it was not given", () => {
    const quiet = profile({ tagline: "", host: null, tier: null, stats: null });
    expect(profileDescription(quiet, t, "en")).toBe("Member on Xcelsior");
  });

  it("keeps a private profile out of search engines", () => {
    expect(profileMetadata(profile({ is_public: false, is_owner: true }), t, "en").robots).toEqual({
      index: false,
      follow: false,
    });
  });
});

describe("the structured data names a person, or an organization for a partner", () => {
  it("describes a member as a Person with their links", () => {
    const ld = profileJsonLd(profile());
    expect(ld["@type"]).toBe("ProfilePage");
    expect(ld.mainEntity).toMatchObject({
      "@type": "Person",
      name: "Kestrel",
      alternateName: "@kestrel",
      sameAs: ["https://github.com/kestrel"],
    });
  });

  it("describes a partner as an Organization", () => {
    expect(profileJsonLd(profile({ kind: "partner" })).mainEntity).toMatchObject({ "@type": "Organization" });
  });

  it("cannot close its script tag early", () => {
    const script = jsonLdScript(profileJsonLd(profile({ tagline: "</script><script>alert(1)</script>" })));
    expect(script).not.toContain("</script>");
    expect(JSON.parse(script).mainEntity.description).toBe("</script><script>alert(1)</script>");
  });
});

describe("the sitemap lists public profiles and fails soft", () => {
  it("keeps only items with a usable handle", async () => {
    const items = [
      { handle: "kestrel", kind: "member", updated_at: "2026-12-01T00:00:00Z" },
      { handle: "../x", kind: "member", updated_at: "2026-12-01T00:00:00Z" },
    ];
    vi.stubGlobal("fetch", vi.fn(async () => new Response(JSON.stringify({ items }), { status: 200 })));
    expect((await fetchPublicProfileIndex())?.map((i) => i.handle)).toEqual(["kestrel"]);
  });

  it("returns null when the index cannot be read", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => new Response("nope", { status: 500 })));
    expect(await fetchPublicProfileIndex()).toBeNull();
  });
});
