import { describe, it, expect, vi, beforeEach } from "vitest";
import { render, screen, waitFor } from "@testing-library/react";
import type { ProfileRecord } from "@/lib/profile-api";

const api = vi.hoisted(() => ({ record: vi.fn() }));

vi.mock("@/lib/profile-api", () => ({ profileApi: api }));
vi.mock("@/lib/locale", async () => (await import("./_profile-sections")).localeModule());

import { RecordSection } from "@/features/profile/record";
import { calendarCells, levelOf, DAYS } from "@/features/profile/record/calendar";
import { makeProfile } from "./_profile-sections";

function day(offset: number): string {
  const d = new Date(Date.UTC(2026, 3, 1) + offset * 86_400_000);
  return d.toISOString().slice(0, 10);
}

/** 60 days from Apr 1: hours cycle 0, 4, 10, 16, 22; three days in May are paused. */
function record(): ProfileRecord {
  const hours = [0, 4, 10, 16, 22];
  const days = Array.from({ length: 60 }, (_, i) => ({
    day: day(i),
    hours: hours[i % hours.length],
    paused: i >= 40 && i < 43,
    uptime_pct: null,
  }));
  return { days, months: [], job_lengths: { under_1h: 0, h1_to_8: 0, h8_to_24: 0, multi_day: 0 } };
}

describe("the record calendar", () => {
  beforeEach(() => {
    api.record.mockReset();
  });

  it("uses the design's five levels for a one-GPU day", () => {
    expect([0, 4, 8.9, 9, 13.9, 14, 18.9, 19, 24].map((h) => levelOf(h))).toEqual([0, 1, 1, 2, 2, 3, 3, 4, 4]);
  });

  it("stretches the scale to the busiest day when a host serves more than 24 hours a day", () => {
    const cells = calendarCells([
      { day: "2026-04-01", hours: 96, paused: false, uptime_pct: null },
      { day: "2026-04-02", hours: 24, paused: false, uptime_pct: null },
    ]);
    const tail = cells.slice(-2);
    expect(tail.map((c) => c.level)).toEqual([4, 1]);
  });

  it("pads the front so the newest day is last and every column holds seven days", () => {
    const cells = calendarCells(record().days);
    expect(cells).toHaveLength(DAYS);
    expect(cells[0].day).toBeNull();
    expect(cells[DAYS - 1].day).toBe(day(59));
  });

  it("draws a paused day frozen at level 0, never as a missed day, and says the record was not punished", async () => {
    api.record.mockResolvedValue(record());
    const { container } = render(<RecordSection profile={makeProfile({ handle: "calendar-a" })} />);
    await waitFor(() => expect(screen.getByText(/record frozen, not punished/)).toBeInTheDocument());

    const paused = container.querySelectorAll(".pgx-cell.is-paused");
    expect(paused).toHaveLength(3);
    paused.forEach((cell) => expect(cell.getAttribute("data-l")).toBe("0"));
    expect(screen.getByText("Paused 3 days in May · record frozen, not punished")).toBeInTheDocument();

    const level = (d: string) => container.querySelector(`[data-day="${d}"]`)?.getAttribute("data-l");
    expect([level(day(0)), level(day(1)), level(day(2)), level(day(3)), level(day(4))]).toEqual(["0", "1", "2", "3", "4"]);
    expect(container.querySelector(`[data-day="${day(0)}"]`)?.classList.contains("is-paused")).toBe(false);
  });

  it("names the hours served when nothing was paused", async () => {
    const r = record();
    r.days = r.days.map((d) => ({ ...d, paused: false }));
    api.record.mockResolvedValue(r);
    render(<RecordSection profile={makeProfile({ handle: "calendar-b" })} />);
    const total = r.days.reduce((s, d) => s + d.hours, 0);
    await waitFor(() => expect(screen.getByText(`${total} h served in the last 35 weeks`)).toBeInTheDocument());
    expect(screen.getByTestId("record-calendar")).toHaveAttribute(
      "aria-label",
      `Hours served each day: ${total} h over the last 35 weeks, 0 days paused.`,
    );
  });

  it("says so when the record cannot load", async () => {
    api.record.mockRejectedValue(new Error("down"));
    render(<RecordSection profile={makeProfile({ handle: "calendar-c" })} />);
    await waitFor(() => expect(screen.getByText("Couldn't load the record.")).toBeInTheDocument());
  });
});
