import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { act, cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import type { PublicProfile, TierStep } from "@/lib/profile-api";
import { makeProfile } from "./_profile-sections";

// The owner opened their own profile and could not tell what the pod rack
// wanted from them (four empty bays, "Not live"). The tour walks the owner
// through each part once, on the first visit, most of all how GPUs go from the
// tray into bays. A visitor, and the owner's own visitor preview, never see it.

const fixtures = vi.hoisted(() => ({
  pod: {
    bays: [null, null, null, null],
    tray: ["g1"],
    gpus: {
      g1: {
        gpu_device_id: "g1",
        host_id: "h1",
        model: "RTX 4090",
        vram_gb: 24,
        host_name: "tower",
        state: "idle",
        busy_since: null,
        mine: false,
        pause_pending: false,
        checks_passed: 6,
        checks_total: 6,
        verified_at: "2026-12-01T00:00:00Z",
        benched_at: null,
        rate_micros_per_hour: { on_demand: null, spot: null },
        notify_requested: false,
      },
    },
    count: 0,
    level: 0,
    perks: [],
    host: { online: true, last_report_at: null, hold: false, free_gpus: 0, pod_count: 0 },
  },
}));

// The pod answers at once; every other read (record, reviews, bench) stays loading.
vi.mock("@/lib/profile-api", () => ({
  profileApi: new Proxy(
    {},
    { get: (_target, key) => (key === "pod" ? () => Promise.resolve(fixtures.pod) : () => new Promise(() => {})) },
  ),
}));
vi.mock("@/lib/locale", async () => (await import("./_profile-sections")).localeModule());
vi.mock("next/navigation", () => ({ useRouter: () => ({ push: vi.fn() }), usePathname: () => "/@tester" }));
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

import ProfilePage from "@/features/profile/ProfilePage";
import { PROFILE_TOUR_EVENT, TOUR_SEEN_KEY } from "@/features/profile/tour";
import { EDGE, placeCard, planStop } from "@/features/profile/tour/geometry";

function step(key: TierStep["key"], status: TierStep["status"]): TierStep {
  return {
    key,
    status,
    keeps_bps: 8500,
    since: null,
    requirements: [],
    perks: ["keep_share"],
    unlocks: { backdrop: "grid", frame: key },
  };
}

const STEPS: TierStep[] = [step("operator", "current"), step("veteran", "next"), step("elite", "ahead"), step("zenith", "ahead")];

/** An owner with no machine yet: the card, Edit, the road ahead, and a way to start. */
function newOwner(handle = "newcomer"): PublicProfile {
  return makeProfile({
    handle,
    is_owner: true,
    host: null,
    tier: null,
    ladder: null,
    stats: null,
    title: null,
    road_ahead: { steps: STEPS.map((s, i) => ({ ...s, status: i === 0 ? "next" : "ahead" })) },
  });
}

/** A host with one verified GPU in the tray and four empty bays. */
function hostOwner(handle = "rackowner"): PublicProfile {
  return makeProfile({
    handle,
    is_owner: true,
    tier: "operator",
    ladder: { current: "operator", steps: STEPS },
    host: { online: true, last_report_at: null, hold: false, free_gpus: 0, pod_count: 0 },
  });
}

const tour = () => screen.queryByRole("dialog", { name: "Tour of your profile" });
const inTour = () => within(screen.getByRole("dialog", { name: "Tour of your profile" }));
const title = () => inTour().getByRole("heading").textContent;
const count = () => inTour().getByTestId("tour-count").textContent;
const button = (name: string | RegExp) => inTour().getByRole("button", { name });

/** Long enough for an opening tour to find the page settled. */
function settle(ms = 1500) {
  act(() => {
    vi.advanceTimersByTime(ms);
  });
}

/** Lets the pod's read land and the rack render, however many turns that takes. */
async function readPod() {
  for (let i = 0; i < 50 && !document.querySelector('[data-tour="rack"]'); i++) {
    await act(async () => {
      await Promise.resolve();
    });
  }
  expect(document.querySelector('[data-tour="rack"]'), "the rack never rendered").not.toBeNull();
}

/** A whole host page re-renders at every stop; give it room on a busy machine. */
const PAGE_WALK_MS = 30_000;

beforeEach(() => {
  window.localStorage.clear();
  vi.useFakeTimers();
  // The spotlight follows its part each frame; jsdom has no layout, so the tests read the card, not the box.
  vi.stubGlobal("requestAnimationFrame", () => 0);
  vi.stubGlobal("cancelAnimationFrame", () => {});
  window.scrollTo = vi.fn() as unknown as typeof window.scrollTo;
});

afterEach(() => {
  cleanup();
  delete (document.documentElement as { scrollHeight?: number }).scrollHeight;
  vi.useRealTimers();
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

describe("the tour opens by itself once, for the owner only", () => {
  it("opens on the owner's first visit at the card, and not on the next visit", () => {
    const { unmount } = render(<ProfilePage initial={newOwner()} />);
    expect(tour()).toBeNull();
    settle();
    expect(tour()).toBeInTheDocument();
    expect(title()).toBe("Your card");
    expect(count()).toBe("Step 1 of 4");
    expect(window.localStorage.getItem(`${TOUR_SEEN_KEY}newcomer`)).not.toBeNull();
    unmount();

    render(<ProfilePage initial={newOwner()} />);
    settle(6000);
    expect(tour()).toBeNull();
  });

  it("walks an owner with no machine through the card, Edit and the road ahead, ending on how to start hosting", () => {
    render(<ProfilePage initial={newOwner()} />);
    settle();
    const seen = [title()];
    for (let i = 0; i < 3; i++) {
      fireEvent.click(button(/Next/));
      seen.push(title());
    }
    expect(seen).toEqual(["Your card", "Make it yours", "The road ahead", "Start hosting"]);
    expect(button(/Done/)).toBeInTheDocument();
  });

  it("never opens for a visitor, who has no Tour button and whom the replay event does not reach", () => {
    render(<ProfilePage initial={makeProfile({ handle: "visited", is_owner: false })} />);
    settle(6000);
    expect(tour()).toBeNull();
    expect(screen.queryByTestId("tour-replay")).toBeNull();
    act(() => {
      window.dispatchEvent(new CustomEvent(PROFILE_TOUR_EVENT));
    });
    expect(tour()).toBeNull();
  });

  it("never opens in the owner's visitor preview, which keeps the first visit for when the owner looks as themselves", () => {
    render(<ProfilePage initial={newOwner("previewer")} />);
    fireEvent.click(screen.getByTestId("view-public"));
    settle(6000);
    expect(tour()).toBeNull();
    expect(screen.queryByTestId("tour-replay")).toBeNull();
    act(() => {
      window.dispatchEvent(new CustomEvent(PROFILE_TOUR_EVENT));
    });
    expect(tour()).toBeNull();
    expect(window.localStorage.getItem(`${TOUR_SEEN_KEY}previewer`)).toBeNull();

    fireEvent.click(screen.getByRole("button", { name: "As you" }));
    settle();
    expect(tour()).toBeInTheDocument();
  });

  it("never opens on a partner's page, which has no Tour button", () => {
    render(<ProfilePage initial={makeProfile({ kind: "partner", handle: "northgrid", is_owner: true, host: null, tier: null })} />);
    settle(6000);
    expect(tour()).toBeNull();
    expect(screen.queryByTestId("tour-replay")).toBeNull();
  });

  it("does not open by itself when the browser keeps no storage, and the Tour button still works", () => {
    vi.spyOn(Storage.prototype, "getItem").mockImplementation(() => {
      throw new Error("blocked");
    });
    vi.spyOn(Storage.prototype, "setItem").mockImplementation(() => {
      throw new Error("blocked");
    });
    render(<ProfilePage initial={newOwner("nostore")} />);
    settle(6000);
    expect(tour()).toBeNull();
    fireEvent.click(screen.getByTestId("tour-replay"));
    expect(tour()).toBeInTheDocument();
  });
});

describe("moving through the tour", () => {
  it("walks a host's parts in page order, skips one not on the page, and Done closes it", async () => {
    render(<ProfilePage initial={hostOwner()} />);
    await readPod();
    settle();
    expect(count()).toBe("Step 1 of 10");
    const seen = [title()];
    for (let i = 0; i < 9; i++) {
      fireEvent.click(button(/Next/));
      seen.push(title());
    }
    // No protection yet, so its stop is passed over.
    expect(seen).toEqual([
      "Your card",
      "Make it yours",
      "Your road",
      "Your pod",
      "Rack your GPUs",
      "Grow the pod",
      "Your GPUs",
      "Your record",
      "Reviews",
      "Share it",
    ]);
    expect(count()).toBe("Step 10 of 10");
    fireEvent.click(button("Back"));
    expect(title()).toBe("Reviews");
    fireEvent.click(button(/Next/));
    fireEvent.click(button(/Done/));
    expect(tour()).toBeNull();
  }, PAGE_WALK_MS);

  it("says how a pod goes live at the rack, and that GPUs are dragged from the tray into bays", async () => {
    render(<ProfilePage initial={hostOwner("dragger")} />);
    await readPod();
    settle();
    for (let i = 0; i < 3; i++) fireEvent.click(button(/Next/));
    expect(screen.getByText("Your GPUs in one rack. It shows Not live until two verified GPUs are racked.")).toBeInTheDocument();
    fireEvent.click(button(/Next/));
    expect(screen.getByText(/Drag a GPU from this tray into an empty bay/)).toBeInTheDocument();
  }, PAGE_WALK_MS);

  it("goes back with Back, which is off at the first part", () => {
    render(<ProfilePage initial={newOwner("backer")} />);
    settle();
    expect(button("Back")).toBeDisabled();
    fireEvent.click(button(/Next/));
    expect(title()).toBe("Make it yours");
    fireEvent.click(button("Back"));
    expect(title()).toBe("Your card");
  });

  it("moves with the arrow keys and closes with Esc", () => {
    render(<ProfilePage initial={newOwner("keys")} />);
    settle();
    fireEvent.keyDown(document, { key: "ArrowRight" });
    expect(title()).toBe("Make it yours");
    fireEvent.keyDown(document, { key: "ArrowLeft" });
    expect(title()).toBe("Your card");
    fireEvent.keyDown(document, { key: "Escape" });
    expect(tour()).toBeNull();
  });

  it("closes with Skip at any part", () => {
    render(<ProfilePage initial={newOwner("skipper")} />);
    settle();
    fireEvent.click(button(/Next/));
    fireEvent.click(button("Skip"));
    expect(tour()).toBeNull();
  });

  it("keeps focus in the card: it opens focused, and Tab from the last button comes round to the first", () => {
    render(<ProfilePage initial={newOwner("focus")} />);
    settle();
    const dialog = screen.getByRole("dialog", { name: "Tour of your profile" });
    expect(document.activeElement).toBe(dialog);
    const next = button(/Next/);
    next.focus();
    fireEvent.keyDown(document, { key: "Tab" });
    expect(document.activeElement).toBe(button("Skip"));
    fireEvent.keyDown(document, { key: "Tab", shiftKey: true });
    expect(document.activeElement).toBe(next);
  });
});

describe("starting it again", () => {
  it("starts from the first part from the Tour button, or from the replay event another page sends", () => {
    window.localStorage.setItem(`${TOUR_SEEN_KEY}again`, "1");
    render(<ProfilePage initial={newOwner("again")} />);
    settle(6000);
    expect(tour()).toBeNull();

    fireEvent.click(screen.getByTestId("tour-replay"));
    expect(title()).toBe("Your card");
    fireEvent.keyDown(document, { key: "Escape" });

    expect(PROFILE_TOUR_EVENT).toBe("xcelsior:profile-tour");
    act(() => {
      window.dispatchEvent(new CustomEvent(PROFILE_TOUR_EVENT));
    });
    expect(title()).toBe("Your card");
    fireEvent.keyDown(document, { key: "Escape" });

    act(() => {
      window.dispatchEvent(new CustomEvent(PROFILE_TOUR_EVENT, { detail: { handle: "someone-else" } }));
    });
    expect(tour()).toBeNull();
  });
});

describe("the page scrolls each part into view", () => {
  function farRack() {
    Object.defineProperty(document.documentElement, "scrollHeight", { configurable: true, value: 6000 });
    const rack = document.querySelector<HTMLElement>('[data-tour="rack"]');
    expect(rack).not.toBeNull();
    vi.spyOn(rack as HTMLElement, "getBoundingClientRect").mockReturnValue({
      x: 40,
      y: 2000,
      left: 40,
      top: 2000,
      width: 520,
      height: 380,
      right: 560,
      bottom: 2380,
      toJSON: () => ({}),
    } as DOMRect);
  }

  async function toRack(handle: string) {
    render(<ProfilePage initial={hostOwner(handle)} />);
    await readPod();
    settle();
    farRack();
    for (let i = 0; i < 3; i++) fireEvent.click(button(/Next/));
    expect(title()).toBe("Your pod");
  }

  it("scrolls smoothly", async () => {
    await toRack("smooth");
    expect(window.scrollTo).toHaveBeenLastCalledWith(expect.objectContaining({ behavior: "smooth" }));
  }, PAGE_WALK_MS);

  it("scrolls at once when motion is reduced", async () => {
    const before = window.matchMedia;
    window.matchMedia = vi.fn((query: string) => ({
      matches: query.includes("reduced-motion"),
      media: query,
      onchange: null,
      addEventListener: () => {},
      removeEventListener: () => {},
      addListener: () => {},
      removeListener: () => {},
      dispatchEvent: () => false,
    })) as unknown as typeof window.matchMedia;
    try {
      await toRack("still");
      expect(window.scrollTo).toHaveBeenLastCalledWith(expect.objectContaining({ behavior: "instant" }));
    } finally {
      window.matchMedia = before;
    }
  }, PAGE_WALK_MS);
});

describe("the card stays on screen", () => {
  const phone = { w: 390, h: 844, inset: 67 };
  const card = { w: 360, h: 220 };

  it("goes below or above the part on a phone, never beside it, and never off the screen", () => {
    const cases = [
      { x: 16, y: 120, w: 358, h: 200 },
      { x: 16, y: 600, w: 358, h: 200 },
      { x: 16, y: 80, w: 358, h: 700 },
      { x: 300, y: -400, w: 80, h: 40 },
      { x: 10, y: 1200, w: 120, h: 44 },
    ];
    for (const spot of cases) {
      const at = placeCard(spot, phone, card, planStop(spot, phone, card).side);
      expect(["below", "above", "over"]).toContain(at.side);
      expect(at.x).toBeGreaterThanOrEqual(EDGE);
      expect(at.x + card.w).toBeLessThanOrEqual(phone.w - EDGE);
      expect(at.y).toBeGreaterThanOrEqual(EDGE);
      expect(at.y + card.h).toBeLessThanOrEqual(phone.h - EDGE);
    }
  });

  it("sits beside a narrow part on a wide screen", () => {
    const desk = { w: 1440, h: 900, inset: 67 };
    const spot = { x: 120, y: 200, w: 380, h: 520 };
    expect(placeCard(spot, desk, card, planStop(spot, desk, card).side).side).toBe("right");
  });

  it("plans a part taller than the screen to land at the top, under the site bar, with room for the card below", () => {
    const tall = { x: 16, y: 900, w: 358, h: 1400 };
    const plan = planStop(tall, phone, card);
    expect(plan.top).toBe(phone.inset + EDGE);
    expect(plan.top + plan.maxH + card.h).toBeLessThanOrEqual(phone.h);
  });
});
