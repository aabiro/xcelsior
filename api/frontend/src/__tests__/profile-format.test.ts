import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import {
  ABOUT_MAX,
  agoKey,
  badgeMarkdown,
  isRecentlySeen,
  LINK_LIMITS,
  linkHref,
  linkProblem,
  normaliseLink,
  profileLinks,
  relativeAgo,
  SHOWCASE_MAX,
  TAGLINE_MAX,
  toggleShowcase,
} from "@/features/profile/format";
import {
  BADGE_CATALOG,
  BADGE_KEYS,
  ROAD,
  ROAD_Y,
  badgeVisual,
  roadCentres,
  signatureContours,
} from "@/features/profile/badge-catalog";

const NOW = Date.parse("2026-12-09T12:00:00Z");
const ago = (seconds: number) => new Date(NOW - seconds * 1000).toISOString();

describe("a last-seen time reads in seconds, minutes, hours or days", () => {
  it("counts seconds under a minute, never zero", () => {
    expect(relativeAgo(ago(12), NOW)).toEqual({ n: 12, unit: "s" });
    expect(relativeAgo(ago(0), NOW)).toEqual({ n: 1, unit: "s" });
  });

  it("counts whole minutes under an hour and whole hours under a day", () => {
    expect(relativeAgo(ago(5 * 60 + 40), NOW)).toEqual({ n: 5, unit: "min" });
    expect(relativeAgo(ago(3 * 3600 + 59 * 60), NOW)).toEqual({ n: 3, unit: "h" });
  });

  it("says one day in the singular and two days in the plural", () => {
    expect(relativeAgo(ago(26 * 3600), NOW)).toEqual({ n: 1, unit: "day" });
    expect(relativeAgo(ago(2 * 86400 + 60), NOW)).toEqual({ n: 2, unit: "days" });
    expect(agoKey("days")).toBe("profile.time.days");
  });

  it("treats a time in the future as just now and an unreadable one as unknown", () => {
    expect(relativeAgo(new Date(NOW + 60_000).toISOString(), NOW)).toEqual({ n: 1, unit: "s" });
    expect(relativeAgo("not a date", NOW)).toBeNull();
    expect(relativeAgo(null, NOW)).toBeNull();
  });

  it("calls anything under a day recent", () => {
    expect(isRecentlySeen(ago(3 * 3600), NOW)).toBe(true);
    expect(isRecentlySeen(ago(2 * 86400), NOW)).toBe(false);
  });
});

describe("profile links are stored bare and shown with their site", () => {
  it("strips a pasted URL down to the handle or host", () => {
    expect(normaliseLink("github", "https://github.com/kestrel/")).toBe("kestrel");
    expect(normaliseLink("huggingface", "hf.co/kestrel-labs")).toBe("kestrel-labs");
    expect(normaliseLink("website", "https://kestrel.dev/")).toBe("kestrel.dev");
    expect(normaliseLink("github", "@kestrel")).toBe("kestrel");
  });

  it("refuses what the site could not hold", () => {
    expect(linkProblem("github", "-kestrel")).toBe("invalid");
    expect(linkProblem("github", "kes--trel")).toBe("invalid");
    expect(linkProblem("website", "not a site")).toBe("invalid");
    expect(linkProblem("website", "")).toBeNull();
    expect(linkProblem("github", "kestrel")).toBeNull();
  });

  it("links to the site in a fixed order and skips empty or broken links", () => {
    const links = profileLinks({ github: "kestrel", huggingface: "", website: "bad site" });
    expect(links.map((l) => l.key)).toEqual(["github"]);
    expect(linkHref("huggingface", "k")).toBe("https://huggingface.co/k");
  });

  it("shows a website the API kept with its scheme, a port or a path", () => {
    expect(profileLinks({ github: "", huggingface: "", website: "https://kestrel.dev/" })).toEqual([
      { key: "website", href: "https://kestrel.dev", text: "kestrel.dev" },
    ]);
    expect(linkProblem("website", "kestrel.dev:8443/gpus?x=1")).toBeNull();
    expect(linkProblem("website", "café.example")).toBeNull();
  });
});

// The limits the studio enforces are the API's; a copy that drifts would let
// the owner type what the save then refuses.
describe("the studio's limits are the API's", () => {
  it("matches core/profiles.py, when it is in the tree", () => {
    const backend = join(process.cwd(), "..", "..", "core", "profiles.py");
    if (!existsSync(backend)) return;
    const source = readFileSync(backend, "utf8");
    const constant = (name: string) => Number(source.match(new RegExp(`^${name} = (\\d+)$`, "m"))?.[1]);
    expect(TAGLINE_MAX).toBe(constant("TAGLINE_MAX"));
    expect(ABOUT_MAX).toBe(constant("ABOUT_MAX"));
    expect(LINK_LIMITS.website).toBe(constant("WEBSITE_MAX"));
    expect(SHOWCASE_MAX).toBe(constant("SHOWCASE_MAX"));
  });
});

describe("the card shows at most three badges", () => {
  it("adds a badge, removes a picked one, and drops the oldest past three", () => {
    expect(SHOWCASE_MAX).toBe(3);
    expect(toggleShowcase(["a", "b"], "c")).toEqual(["a", "b", "c"]);
    expect(toggleShowcase(["a", "b", "c"], "b")).toEqual(["a", "c"]);
    expect(toggleShowcase(["a", "b", "c"], "d")).toEqual(["b", "c", "d"]);
  });
});

describe("the README badge snippet links the badge to the profile", () => {
  it("uses the URLs the API gave", () => {
    const md = badgeMarkdown({
      handle: "kestrel",
      share: { url: "https://xcelsior.ca/@kestrel", badge_svg_url: "https://xcelsior.ca/@kestrel/badge.svg" },
    });
    expect(md).toBe("[![Xcelsior host @kestrel](https://xcelsior.ca/@kestrel/badge.svg)](https://xcelsior.ca/@kestrel)");
  });

  it("falls back to the canonical URLs when the API sent none", () => {
    expect(badgeMarkdown({ handle: "kestrel", share: { url: "", badge_svg_url: "" } })).toContain(
      "(https://xcelsior.ca/@kestrel/badge.svg)](https://xcelsior.ca/@kestrel)",
    );
  });
});

// The backend's badge catalog (core/badges.py, builder C) and this list must
// name the same badges; the contract fixes the eleven keys.
const CONTRACT_BADGES = [
  "founding",
  "first_light",
  "century",
  "hours_1k",
  "hours_5k",
  "clean_30",
  "clean_60",
  "clean_90",
  "always_on",
  "marathon",
  "one_year",
];

describe("the badge catalog names exactly the backend's badges", () => {
  it("holds the eleven keys of the contract, once each", () => {
    expect([...BADGE_KEYS].sort()).toEqual([...CONTRACT_BADGES].sort());
    expect(Object.keys(BADGE_CATALOG).sort()).toEqual([...CONTRACT_BADGES].sort());
  });

  it("matches every key the backend catalog defines, when it is in the tree", () => {
    const backend = join(process.cwd(), "..", "..", "core", "badges.py");
    if (!existsSync(backend)) return;
    const source = readFileSync(backend, "utf8");
    for (const key of BADGE_KEYS) expect(source).toMatch(new RegExp(`["']${key}["']`));
  });

  it("gives each badge its own look", () => {
    const looks = BADGE_KEYS.map((k) => `${BADGE_CATALOG[k].shape}|${BADGE_CATALOG[k].c1}|${BADGE_CATALOG[k].c2}`);
    expect(new Set(looks).size).toBe(BADGE_KEYS.length);
    expect(badgeVisual("no_such_badge")).toBeNull();
  });

  it("puts every badge but founding on the road, between the four tier gates", () => {
    const badges = ROAD.flatMap((s) => ("badge" in s ? [s.badge] : []));
    const gates = ROAD.flatMap((s) => ("gate" in s ? [s.gate] : []));
    expect(gates).toEqual(["operator", "veteran", "elite", "zenith"]);
    expect(badges.sort()).toEqual(CONTRACT_BADGES.filter((k) => k !== "founding").sort());
    expect(ROAD_Y).toHaveLength(ROAD.length);
    const xs = roadCentres(ROAD.map(() => 56));
    expect(xs.every((x, i) => i === 0 || x > xs[i - 1])).toBe(true);
  });
});

describe("the card's signature is drawn from the months hosted", () => {
  it("draws one ring per month, the same for the same handle", () => {
    const months = [{ hours: 10 }, { hours: 300 }, { hours: 120 }];
    const a = signatureContours(months, "kestrel");
    expect(a).toHaveLength(3);
    expect(signatureContours(months, "kestrel")).toEqual(a);
    expect(signatureContours(months, "osprey")[1].d).not.toBe(a[1].d);
  });

  it("draws nothing for a host with no months", () => {
    expect(signatureContours([], "kestrel")).toEqual([]);
  });
});
