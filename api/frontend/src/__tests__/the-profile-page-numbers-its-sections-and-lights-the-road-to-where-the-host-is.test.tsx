import { describe, it, expect, vi, beforeEach } from "vitest";
import { fireEvent, render, screen, within } from "@testing-library/react";
import { ProfileInApp } from "@/features/profile/chrome";
import type { Badge, Ladder, PublicProfile } from "@/lib/profile-api";
import { makeProfile } from "./_profile-sections";

vi.mock("@/lib/locale", async () => (await import("./_profile-sections")).localeModule());
vi.mock("next/navigation", () => ({ useRouter: () => ({ push: vi.fn() }) }));
vi.mock("next/link", () => ({
  default: ({ href, children, ...rest }: { href: string; children: React.ReactNode }) => (
    <a href={href} {...rest}>
      {children}
    </a>
  ),
}));
vi.mock("@/features/profile/partner", () => ({
  PartnerProfile: ({ profile }: { profile: PublicProfile }) => <div data-testid="partner-layout">{profile.handle}</div>,
}));

import ProfilePage, { profileSections, visitorView } from "@/features/profile/ProfilePage";
import JourneySection, { buildRoad } from "@/features/profile/JourneySection";
import UnlockOverlay, { TIER_SEEN_KEY, recordTierSeen } from "@/features/profile/UnlockOverlay";

const LADDER: Ladder = {
  current: "veteran",
  steps: [
    {
      key: "operator",
      status: "earned",
      payout_weekdays: [0],
      since: "2026-04-14T00:00:00Z",
      requirements: [],
      perks: ["payout"],
      unlocks: { backdrop: "grid", frame: "operator" },
    },
    {
      key: "veteran",
      status: "current",
      payout_weekdays: [0, 3],
      since: "2026-07-02T00:00:00Z",
      requirements: [{ key: "days_hosted", target: 30, current: 200, met: true }],
      perks: ["payout", "card_art"],
      unlocks: { backdrop: "aurora", frame: "veteran" },
    },
    {
      key: "elite",
      status: "next",
      payout_weekdays: [0, 1, 2, 3, 4, 5, 6],
      since: null,
      requirements: [
        { key: "days_hosted", target: 90, current: 200, met: true },
        { key: "no_drops_days", target: 60, current: 47, met: false },
      ],
      perks: ["payout", "card_art"],
      unlocks: { backdrop: "foil", frame: "elite" },
    },
    {
      key: "zenith",
      status: "ahead",
      payout_weekdays: [0, 1, 2, 3, 4, 5, 6],
      since: null,
      requirements: [{ key: "days_hosted", target: 365, current: 200, met: false }],
      perks: ["featured", "priority_support"],
      unlocks: { backdrop: "nebula", frame: "zenith" },
    },
  ],
};

function badge(key: string, status: Badge["status"], progress: Badge["progress"] = null): Badge {
  return {
    key,
    status,
    earned_at: status === "earned" ? "2026-05-01T00:00:00Z" : null,
    progress,
    rarity: "epic",
    held_by_pct: status === "earned" ? 15 : null,
    requirement: { value: 60, unit: "days" },
  };
}

const BADGES: Badge[] = [
  badge("first_light", "earned"),
  badge("century", "earned"),
  badge("clean_30", "earned"),
  badge("hours_1k", "earned"),
  badge("always_on", "earned"),
  badge("marathon", "next", { current: 10, target: 24, unit: "hours" }),
  badge("clean_60", "next", { current: 47, target: 60, unit: "days" }),
  badge("clean_90", "locked", { current: 47, target: 90, unit: "days" }),
];

function host(overrides: Partial<PublicProfile> = {}) {
  return makeProfile({ tier: "veteran", ladder: LADDER, badges: BADGES, ...overrides });
}

beforeEach(() => {
  window.localStorage.clear();
});

describe("sections are numbered in the order they appear", () => {
  it("numbers a host's sections without gaps, protection only when there is some", () => {
    expect(profileSections(host())).toEqual([
      { key: "about", code: "01" },
      { key: "journey", code: "02" },
      { key: "gpus", code: "03" },
      { key: "record", code: "04" },
      { key: "reviews", code: "05" },
    ]);
    const guarded = profileSections(host({ protection: { checked_at: null, layers: [] } }));
    expect(guarded.map((s) => `${s.code} ${s.key}`)).toEqual(["01 about", "02 journey", "03 gpus", "04 record", "05 protection", "06 reviews"]);
  });

  it("gives a host not yet admitted its GPUs with no road to walk", () => {
    expect(profileSections(host({ ladder: null })).map((s) => `${s.code} ${s.key}`)).toEqual(["01 about", "02 gpus", "03 record", "04 reviews"]);
  });

  it("gives a member About, and their badges when they hold one, and nothing a host has", () => {
    const member = makeProfile({ host: null, tier: null, ladder: null, badges: [] });
    expect(profileSections(member)).toEqual([{ key: "about", code: "01" }]);
    expect(profileSections({ ...member, badges: [badge("founding", "earned")] }).map((s) => s.key)).toEqual(["about", "badges"]);
  });

  it("shows the owner what a visitor sees: no owner controls, no hidden earnings", () => {
    const own = host({
      is_owner: true,
      show_earnings: false,
      stats: {
        uptime_30d_pct: 99,
        sla_target_pct: null,
        job_success_pct: 99,
        success_top_pct: null,
        hours_served: 1,
        hours_served_7d: 0,
        earned_micros: 5_000_000,
        earned_7d_micros: 1_000_000,
        clean_streak_days: 1,
        best_streak_days: 1,
        renters: 1,
        repeat_renters: 0,
        jobs_run: 1,
        jobs_7d: 0,
      },
    });
    const seen = visitorView(own);
    expect(seen.is_owner).toBe(false);
    expect(seen.viewer.can_star).toBe(false);
    expect(seen.stats?.earned_micros).toBeNull();
    expect(visitorView({ ...own, show_earnings: true }).stats?.earned_micros).toBe(5_000_000);
  });
});

describe("each kind of profile gets its own page", () => {
  it("gives a partner its own layout in place of the member sections", () => {
    render(<ProfilePage initial={makeProfile({ kind: "partner", handle: "northgrid", host: null, tier: null })} />);
    expect(screen.getByTestId("partner-layout")).toHaveTextContent("northgrid");
    expect(screen.queryByRole("heading", { name: /About/ })).toBeNull();
  });

  it("gives a member the hero and About, with no figures, and ends on one plain Share", () => {
    render(<ProfilePage initial={makeProfile({ host: null, tier: null, ladder: null, title: null })} />);
    expect(screen.getByRole("heading", { level: 1 })).toHaveTextContent("Test Host");
    expect(screen.getByRole("heading", { name: /\[ 01 \]\s*About/ })).toBeInTheDocument();
    expect(screen.queryByTestId("partner-layout")).toBeNull();
    expect(screen.queryByTestId("stat-uptime")).toBeNull();
    const footer = screen.getByTestId("profile-footer");
    expect(within(footer).getAllByRole("button").map((b) => b.textContent)).toEqual(["Share this profile"]);
    expect(within(footer).queryByRole("link")).toBeNull();
    // Under the site's bar the site footer carries the legal line, so the profile's own footer does not repeat it.
    expect(footer).not.toHaveTextContent("Xcelsior Compute Inc.");
  });

  it("carries the legal line in its footer inside the app, whose chrome has no site footer", () => {
    render(
      <ProfileInApp.Provider value>
        <ProfilePage initial={makeProfile({ host: null, tier: null, ladder: null, title: null })} />
      </ProfileInApp.Provider>,
    );
    expect(screen.getByTestId("profile-footer")).toHaveTextContent("© 2026 Xcelsior Compute Inc. All rights reserved.");
  });
});

// The owner of an account with no machine saw a page that stopped after About
// and read as broken (2026-12-09): the hero now shows where a host's figures go,
// and the road below shows when each tier is paid, all locked.
describe("an owner with no machine sees what hosting unlocks", () => {
  const ROAD_AHEAD: NonNullable<PublicProfile["road_ahead"]> = {
    steps: LADDER.steps.map((step, i) => ({ ...step, status: i === 0 ? "next" : "ahead", since: null })),
  };
  const mine = () =>
    makeProfile({ is_owner: true, host: null, tier: null, ladder: null, stats: null, title: null, road_ahead: ROAD_AHEAD });

  it("numbers About and the road, and nothing empty", () => {
    expect(profileSections(mine()).map((s) => `${s.code} ${s.key}`)).toEqual(["01 about", "02 journey"]);
    expect(profileSections(visitorView(mine())).map((s) => s.key)).toEqual(["about"]);
  });

  it("shows the figures' places, one line on what fills them, and a way to start", () => {
    render(<ProfilePage initial={mine()} />);
    const traces = screen.getByTestId("stat-traces");
    expect(traces).toHaveTextContent("Add a GPU and these fill in from your first job.");
    expect(screen.getByRole("link", { name: "Start hosting" })).toHaveAttribute("href", "/dashboard/hosting");
    expect(screen.getByRole("heading", { name: /\[ 02 \]\s*Journey/ })).toBeInTheDocument();
    expect(screen.getAllByText("Paid Mon").length).toBeGreaterThan(0);
    expect(screen.getAllByText("Paid daily").length).toBeGreaterThan(0);
    expect(screen.queryByText(/Keeps? \d+%/)).toBeNull();
    expect(screen.queryByRole("heading", { name: /Record|Reviews|Protection/ })).toBeNull();
  });

  it("says Operator comes with a machine, never that one was admitted", () => {
    render(<ProfilePage initial={mine()} />);
    fireEvent.click(screen.getByRole("button", { name: "Operator" }));
    expect(screen.getByText(/^Add a machine\. It joins at Operator once it passes all \d+ checks\.$/)).toBeInTheDocument();
    expect(screen.queryByText(/^Admitted:/)).toBeNull();
  });

  it("shows a visitor none of it", () => {
    render(<ProfilePage initial={mine()} />);
    fireEvent.click(screen.getByTestId("view-public"));
    expect(screen.queryByTestId("stat-traces")).toBeNull();
    expect(screen.queryByRole("heading", { name: /Journey/ })).toBeNull();
  });
});

describe("the road lights up to where the host is", () => {
  it("marks the badge in progress closest to done as Next and lights the road to it", () => {
    const { stops, next, litTo } = buildRoad(host());
    expect(stops[next].id).toBe("badge:clean_60");
    expect(litTo).toBe(next);
  });

  it("lights the road to the last stop reached when nothing is in progress", () => {
    const { stops, next, litTo } = buildRoad(host({ badges: BADGES.filter((b) => b.status === "earned") }));
    expect(next).toBe(-1);
    expect(stops[litTo].id).toBe("badge:always_on");
  });

  it("opens on the Next badge and shows any stop picked, with what it unlocks", () => {
    render(<JourneySection profile={host()} code="02" owner={false} />);
    expect(screen.getByRole("heading", { level: 3 })).toHaveTextContent("Clean 60");
    expect(screen.getByText("Next · 47 of 60 days")).toBeInTheDocument();
    expect(screen.getByRole("progressbar")).toHaveAttribute("aria-valuenow", "78");
    expect(screen.getByText("Unlocks Elite")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Veteran" }));
    expect(screen.getByRole("heading", { level: 3 })).toHaveTextContent("Veteran");
    expect(screen.getByText(/Tier 2 · Held since/)).toBeInTheDocument();
    expect(screen.getByText("Paid every Monday and Thursday")).toBeInTheDocument();
    expect(screen.queryByText(/Keeps? \d+%/)).toBeNull();

    fireEvent.click(screen.getByRole("button", { name: "Elite" }));
    expect(screen.getByText("Tier 3 · 13 days away")).toBeInTheDocument();
    expect(screen.getByText("Unlocks")).toBeInTheDocument();
  });
});

describe("a new tier gets its moment once, for the owner", () => {
  it("records the first visit without a moment, and greets a higher tier after", () => {
    expect(recordTierSeen("kestrel", "operator")).toBeNull();
    expect(window.localStorage.getItem(`${TIER_SEEN_KEY}kestrel`)).toBe("operator");
    expect(recordTierSeen("kestrel", "veteran")).toBe("operator");
    expect(recordTierSeen("kestrel", "veteran")).toBeNull();
  });

  it("does nothing when the browser keeps no storage", () => {
    const spy = vi.spyOn(Storage.prototype, "getItem").mockImplementation(() => {
      throw new Error("blocked");
    });
    expect(recordTierSeen("kestrel", "elite")).toBeNull();
    spy.mockRestore();
  });

  it("shows the owner the tier they reached, and a visitor nothing", () => {
    window.localStorage.setItem(`${TIER_SEEN_KEY}osprey`, "operator");
    const { unmount } = render(<UnlockOverlay profile={host({ handle: "visited" })} owner={false} onShare={() => {}} />);
    expect(screen.queryByRole("dialog")).toBeNull();
    unmount();
    render(<UnlockOverlay profile={host({ handle: "osprey" })} owner onShare={() => {}} />);
    expect(screen.getByRole("dialog", { name: "Veteran unlocked" })).toBeInTheDocument();
    expect(screen.getByText("Mon, Thu")).toBeInTheDocument();
    expect(screen.getByText("Before: Mon")).toBeInTheDocument();
    expect(screen.queryByText(/You keep/)).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "See profile" }));
    expect(screen.queryByRole("dialog")).toBeNull();
  });
});
