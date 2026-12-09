import { describe, it, expect, vi, beforeEach } from "vitest";
import { render, screen, within } from "@testing-library/react";
import type { PartnerStep, PublicProfile } from "@/lib/profile-api";

const api = vi.hoisted(() => ({
  pod: vi.fn(),
  record: vi.fn(),
  reviews: vi.fn(),
  setPartnerFacts: vi.fn(),
  star: vi.fn(),
  unstar: vi.fn(),
  notifyWhenFree: vi.fn(),
  cancelNotify: vi.fn(),
}));
const hostsApi = vi.hoisted(() => ({ fetchHosts: vi.fn(), updateHostAvailability: vi.fn() }));

vi.mock("@/lib/profile-api", () => ({ profileApi: api }));
vi.mock("@/lib/api", () => hostsApi);
vi.mock("sonner", () => ({ toast: { error: vi.fn(), success: vi.fn() } }));
vi.mock("next/navigation", () => ({ useRouter: () => ({ push: vi.fn() }) }));
vi.mock("@/lib/locale", async () => (await import("./_profile-sections")).localeModule());
vi.mock("next/link", () => ({
  default: ({ href, children, ...rest }: { href: string; children: React.ReactNode }) => (
    <a href={href} {...rest}>
      {children}
    </a>
  ),
}));

import { PartnerProfile } from "@/features/profile/partner";
import { makeProfile, makeReviewsPage } from "./_profile-sections";

const LISTED = "2026-09-02T14:00:00Z";
const VERIFIED = "2026-09-04T09:30:00Z";
const CORE = "2026-10-01T12:00:00Z";

function partner(path: PartnerStep[], over: Partial<PublicProfile> = {}): PublicProfile {
  return makeProfile({
    handle: "fennick",
    kind: "partner",
    display_name: "Fennick Compute",
    tagline: "Four racks on InfiniBand.",
    partner: {
      declared: [],
      observed: { hosts: 2, gpus: 4, gpus_verified: 4, uptime_30d_pct: null, job_success_pct: null, hours_served: 0 },
      team: [],
      path,
    },
    ...over,
  });
}

const steps = (verified: string | null, core: string | null): PartnerStep[] => [
  { stage: "listed", reached_at: LISTED },
  { stage: "verified", reached_at: verified },
  { stage: "core", reached_at: core },
];

beforeEach(() => {
  vi.clearAllMocks();
  api.pod.mockResolvedValue({
    bays: [],
    tray: [],
    gpus: {
      g1: {
        gpu_device_id: "g1",
        host_id: "id-node-a",
        model: "NVIDIA H100 80GB",
        vram_gb: 80,
        host_name: "node-a",
        state: "idle",
        busy_since: null,
        mine: false,
        pause_pending: false,
        checks_passed: 9,
        checks_total: 9,
        verified_at: null,
        benched_at: null,
        rate_micros_per_hour: { on_demand: null, spot: null },
        notify_requested: false,
      },
    },
    count: 1,
    level: 1,
    host: { online: true, last_report_at: null, hold: false, free_gpus: 1, pod_count: 1 },
  });
  api.record.mockResolvedValue({ days: [], months: [], job_lengths: { under_1h: 0, h1_to_8: 0, h8_to_24: 0, multi_day: 0 } });
  api.reviews.mockResolvedValue(makeReviewsPage());
  hostsApi.fetchHosts.mockResolvedValue({ hosts: [] });
});

function stepOf(path: HTMLElement, stage: string): HTMLElement {
  const li = path.querySelector<HTMLElement>(`li[data-stage="${stage}"]`);
  if (!li) throw new Error(`no ${stage} step`);
  return li;
}

describe("a partner's path", () => {
  it("draws the three steps in order, each reached one with the day it was reached", () => {
    render(<PartnerProfile profile={partner(steps(VERIFIED, CORE))} />);
    const path = screen.getByTestId("partner-path");
    expect(path.tagName).toBe("OL");
    expect(path).toHaveAccessibleName("Partner path");
    const items = Array.from(path.querySelectorAll("li"));
    expect(items.map((li) => li.dataset.stage)).toEqual(["listed", "verified", "core"]);
    expect(items.map((li) => li.dataset.reached)).toEqual(["true", "true", "true"]);

    expect(within(stepOf(path, "listed")).getByText("Listed")).toBeInTheDocument();
    expect(within(stepOf(path, "listed")).getByText("Sep 2")).toHaveAttribute("datetime", LISTED);
    expect(within(stepOf(path, "verified")).getByText("Verified by jobs")).toBeInTheDocument();
    expect(within(stepOf(path, "verified")).getByText("Sep 4")).toHaveAttribute("datetime", VERIFIED);
    expect(within(stepOf(path, "core")).getByText("Core capacity")).toBeInTheDocument();
    expect(within(stepOf(path, "core")).getByText("Oct 1")).toHaveAttribute("datetime", CORE);
    // A line joins each step to the one before it; the first has none.
    expect(items.map((li) => li.querySelectorAll(".pgx-pt-step-line").length)).toEqual([0, 1, 1]);
  });

  it("draws a step not reached yet as unreached, with no date", () => {
    render(<PartnerProfile profile={partner(steps(null, null))} />);
    const path = screen.getByTestId("partner-path");
    expect(stepOf(path, "listed").dataset.reached).toBe("true");
    for (const stage of ["verified", "core"]) {
      const li = stepOf(path, stage);
      expect(li.dataset.reached).toBe("false");
      expect(li).toHaveClass("is-ahead");
      expect(li.querySelector("time")).toBeNull();
      expect(within(li).getByText("not reached yet")).toHaveClass("pgx-sr");
    }
    expect(path.querySelectorAll("time")).toHaveLength(1);
  });

  it("dates Partner since from the day it was listed, not the day the account joined", () => {
    render(<PartnerProfile profile={partner(steps(null, null))} />);
    expect(screen.getByText("Partner since Sep 2026")).toBeInTheDocument();
    expect(screen.queryByText(/Partner since Jan 2026/)).not.toBeInTheDocument();
  });

  it("says core only while the partner is on core", async () => {
    const { unmount } = render(<PartnerProfile profile={partner(steps(VERIFIED, null))} />);
    expect(screen.queryByTestId("partner-core")).not.toBeInTheDocument();
    expect(screen.getByText("@fennick")).toBeInTheDocument();
    expect(await screen.findByText("On 1 machine")).toBeInTheDocument();
    expect(screen.queryByText("Live · core capacity")).not.toBeInTheDocument();
    unmount();

    render(<PartnerProfile profile={partner(steps(VERIFIED, CORE))} />);
    expect(screen.getByTestId("partner-core")).toHaveTextContent("· Core capacity");
    expect(screen.getByText("@fennick · Core capacity")).toBeInTheDocument();
    expect(await screen.findByText("Live · core capacity")).toBeInTheDocument();
  });
});
