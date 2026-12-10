import { describe, it, expect, vi } from "vitest";
import { fireEvent, render, screen, within } from "@testing-library/react";
import type { Ladder } from "@/lib/profile-api";
import { makeProfile } from "./_profile-sections";

vi.mock("@/lib/locale", async () => (await import("./_profile-sections")).localeModule());

import JourneySection from "@/features/profile/JourneySection";

/**
 * Picking a tier the host has not reached opens its requirements one by one:
 * met or not, where the host stands, and what counts toward it, with the
 * rules' figures (ten-minute jobs, a quarter per renter, thirty days) taken
 * from the API rather than written into the page. The tag says "1 of 4 met",
 * never "1 of 4 met away".
 */

const LADDER: Ladder = {
  current: "operator",
  steps: [
    {
      key: "operator",
      status: "current",
      keeps_bps: 8500,
      since: "2026-08-29T14:00:27Z",
      requirements: [],
      perks: ["keep_share", "payout_weekly"],
      unlocks: { backdrop: "grid", frame: "operator" },
    },
    {
      key: "veteran",
      status: "next",
      keeps_bps: 8700,
      since: null,
      requirements: [
        { key: "days_hosted", target: 30, current: 25, met: false },
        { key: "counted_jobs", target: 25, current: 0, met: false, min_minutes: 10, max_renter_pct: 25 },
        { key: "success_pct", target: 98, current: 100, met: true, window_days: 30 },
        { key: "no_drops_days", target: 30, current: 26, met: false },
      ],
      perks: ["keep_share", "payout_twice_weekly"],
      unlocks: { backdrop: "aurora", frame: "veteran" },
    },
    {
      key: "elite",
      status: "ahead",
      keeps_bps: 9000,
      since: null,
      requirements: [{ key: "days_hosted", target: 90, current: 25, met: false }],
      perks: ["keep_share", "payout_daily"],
      unlocks: { backdrop: "foil", frame: "elite" },
    },
    {
      key: "zenith",
      status: "ahead",
      keeps_bps: 9000,
      since: null,
      requirements: [{ key: "uptime_pct", target: 99.9, current: 99.86, met: false, window_days: 30 }],
      perks: ["keep_share"],
      unlocks: { backdrop: null, frame: "zenith" },
    },
  ],
};

function renderJourney(owner: boolean) {
  const profile = makeProfile({ is_owner: owner, tier: "operator", ladder: LADDER, badges: [] });
  render(<JourneySection profile={profile} code="02" owner={owner} />);
}

function item(list: HTMLElement, key: string): HTMLElement {
  const li = list.querySelector<HTMLElement>(`[data-req="${key}"]`);
  if (!li) throw new Error(`no ${key}`);
  return li;
}

describe("a tier not reached yet", () => {
  it("tells the owner how many are met, each one's figure, what is left, and how to get it", () => {
    renderJourney(true);
    fireEvent.click(screen.getByRole("button", { name: "Veteran" }));
    expect(screen.getByText("Tier 2 · 1 of 4 met")).toBeInTheDocument();
    expect(screen.queryByText(/met away/)).not.toBeInTheDocument();

    const list = screen.getByTestId("tier-requirements");
    expect(within(list).getByRole("heading", { name: "To reach Veteran" })).toBeInTheDocument();
    expect(within(list).getAllByRole("listitem")).toHaveLength(4);

    const days = item(list, "days_hosted");
    expect(days).toHaveTextContent("30 days hosted");
    expect(days).toHaveTextContent("Now 25 days");
    expect(days).toHaveTextContent("5 days to go");
    expect(days).toHaveTextContent(/Keep a machine online/);

    const jobs = item(list, "counted_jobs");
    expect(jobs).toHaveTextContent("25 jobs");
    expect(jobs).toHaveTextContent("Now 0 jobs");
    expect(jobs).toHaveTextContent("at least 10 minutes");
    expect(jobs).toHaveTextContent("more than 25% of them");

    const success = item(list, "success_pct");
    expect(success).toHaveClass("is-met");
    expect(success).toHaveTextContent("Met");
    expect(success).toHaveTextContent("over the last 30 days");
  });

  it("gives a visitor the same list in the host's terms, not the owner's", () => {
    renderJourney(false);
    fireEvent.click(screen.getByRole("button", { name: "Veteran" }));
    const list = screen.getByTestId("tier-requirements");
    expect(within(list).getByRole("heading", { name: "What Veteran takes" })).toBeInTheDocument();
    expect(list).not.toHaveTextContent(/your machine|Keep a machine online/i);
    expect(item(list, "counted_jobs")).toHaveTextContent("Renter jobs that ran at least 10 minutes");
  });

  it("never rounds a figure up to the target it is short of", () => {
    renderJourney(true);
    fireEvent.click(screen.getByRole("button", { name: "Zenith" }));
    const uptime = item(screen.getByTestId("tier-requirements"), "uptime_pct");
    expect(uptime).toHaveTextContent("Now 99.86%");
    expect(uptime).toHaveTextContent("Not yet");
  });

  it("leaves out a line whose rule the API did not send", () => {
    const ladder = structuredClone(LADDER);
    delete ladder.steps[1].requirements[1].min_minutes;
    const profile = makeProfile({ is_owner: true, tier: "operator", ladder, badges: [] });
    render(<JourneySection profile={profile} code="02" owner />);
    fireEvent.click(screen.getByRole("button", { name: "Veteran" }));
    const jobs = item(screen.getByTestId("tier-requirements"), "counted_jobs");
    expect(jobs).not.toHaveTextContent("{minutes}");
    expect(jobs).not.toHaveTextContent(/Rent your GPUs out/);
  });

  it("does not open for the tier the host holds; it says what it took", () => {
    renderJourney(true);
    fireEvent.click(screen.getByRole("button", { name: "Operator" }));
    expect(screen.queryByTestId("tier-requirements")).not.toBeInTheDocument();
  });
});
