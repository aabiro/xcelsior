import { describe, it, expect, vi, beforeEach } from "vitest";
import { act, cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import type { PublicProfile } from "@/lib/profile-api";
import { makeProfile } from "./_profile-sections";

const api = vi.hoisted(() => ({ star: vi.fn(), unstar: vi.fn(), me: vi.fn(), update: vi.fn() }));
const router = vi.hoisted(() => ({ push: vi.fn() }));
const toast = vi.hoisted(() => ({ success: vi.fn(), error: vi.fn() }));

vi.mock("@/lib/profile-api", () => ({ profileApi: api }));
vi.mock("@/lib/locale", async () => (await import("./_profile-sections")).localeModule());
vi.mock("next/navigation", () => ({ useRouter: () => router }));
vi.mock("sonner", () => ({ toast }));

import ProfileHero from "@/features/profile/ProfileHero";

const STATS: NonNullable<PublicProfile["stats"]> = {
  uptime_30d_pct: 99.7,
  sla_target_pct: 99.5,
  job_success_pct: 99.1,
  success_top_pct: 8,
  hours_served: 3412,
  hours_served_7d: 61,
  earned_micros: null,
  earned_7d_micros: null,
  clean_streak_days: 47,
  best_streak_days: 63,
  renters: 40,
  repeat_renters: 14,
  jobs_run: 1164,
  jobs_7d: 12,
};

function hero(profile: PublicProfile, opts: { owner?: boolean; preview?: boolean; composer?: boolean } = {}) {
  const onProfileChange = vi.fn();
  const onShare = vi.fn();
  render(
    <ProfileHero
      profile={profile}
      owner={opts.owner ?? false}
      preview={opts.preview ?? false}
      months={[]}
      onProfileChange={onProfileChange}
      onShare={onShare}
      renderComposer={
        opts.composer
          ? (close) => (
              <button type="button" onClick={close}>
                composer for {profile.handle}
              </button>
            )
          : undefined
      }
      podOnPage={false}
    />,
  );
  return { onProfileChange, onShare };
}

beforeEach(() => {
  vi.clearAllMocks();
  api.me.mockResolvedValue({
    handle: "tester",
    profile: null,
    options: { titles: [], backdrops: [], frames: [], earned_badges: [] },
  });
});

describe("the owner edits; a visitor stars and shares", () => {
  it("gives the owner Edit profile and a star count, and no Star button", async () => {
    hero(makeProfile({ is_owner: true, stars: { count: 1248, starred_by_me: false } }), { owner: true });
    expect(screen.getByTestId("edit")).toHaveTextContent("Edit profile");
    expect(screen.getByText("1,248 stars")).toBeInTheDocument();
    expect(screen.queryByTestId("star")).toBeNull();
    fireEvent.click(screen.getByTestId("edit"));
    expect(screen.getByRole("group", { name: "Make it yours" })).toBeInTheDocument();
    // Edit stays Edit; the studio closes from its own Done, bottom right (owner, 2026-12-10).
    expect(screen.getByTestId("edit")).toHaveTextContent("Edit profile");
    await act(async () => {});
    expect(api.me).toHaveBeenCalledTimes(1);
    fireEvent.click(screen.getByTestId("studio-done"));
    expect(screen.queryByRole("group", { name: "Make it yours" })).toBeNull();
  });

  it("gives a visitor Star and Share, and no Edit profile", () => {
    const { onShare } = hero(makeProfile());
    expect(screen.queryByTestId("edit")).toBeNull();
    expect(screen.getByTestId("star")).toHaveAttribute("aria-pressed", "false");
    fireEvent.click(screen.getByTestId("share"));
    expect(onShare).toHaveBeenCalledTimes(1);
  });

  it("stars at once and keeps what the API answers", async () => {
    api.star.mockResolvedValue({ count: 8, starred_by_me: true });
    hero(makeProfile({ stars: { count: 6, starred_by_me: false } }));
    fireEvent.click(screen.getByTestId("star"));
    expect(screen.getByTestId("star")).toHaveTextContent("Starred · 7");
    await act(async () => {});
    expect(api.star).toHaveBeenCalledWith("tester");
    expect(screen.getByTestId("star")).toHaveTextContent("Starred · 8");
  });

  it("puts the star back and says so when the API refuses it", async () => {
    api.star.mockRejectedValue(new Error("no"));
    hero(makeProfile({ stars: { count: 6, starred_by_me: false } }));
    fireEvent.click(screen.getByTestId("star"));
    await act(async () => {});
    expect(screen.getByTestId("star")).toHaveTextContent("Star · 6");
    expect(toast.error).toHaveBeenCalledWith("Couldn't update the star.");
  });

  it("sends a signed-out visitor to sign in and back to this profile", () => {
    hero(makeProfile({ viewer: { signed_in: false, can_message: false, can_star: false, blocked: false } }));
    fireEvent.click(screen.getByTestId("star"));
    expect(router.push).toHaveBeenCalledWith("/login?redirect=%2F%40tester");
    expect(api.star).not.toHaveBeenCalled();
  });

  it("opens the message box under the buttons, and closes it from inside", () => {
    hero(makeProfile({ viewer: { signed_in: true, can_message: true, can_star: true, blocked: false } }), { composer: true });
    fireEvent.click(screen.getByTestId("message"));
    fireEvent.click(screen.getByRole("button", { name: "composer for tester" }));
    expect(screen.queryByRole("button", { name: "composer for tester" })).toBeNull();
  });

  it("says a host is not taking messages instead of opening the box", () => {
    hero(makeProfile({ viewer: { signed_in: true, can_message: false, can_star: true, blocked: false } }), { composer: true });
    const message = screen.getByTestId("message");
    expect(message).toHaveAttribute("aria-disabled", "true");
    expect(within(message).getByRole("tooltip")).toHaveTextContent("Not taking messages");
    fireEvent.click(message);
    expect(screen.queryByRole("button", { name: "composer for tester" })).toBeNull();
  });

  it("shows the owner the visitor's buttons in the preview: the star answers a click, and nothing is saved", () => {
    hero(makeProfile({ is_owner: false, stars: { count: 4, starred_by_me: false } }), { preview: true, composer: true });
    const star = screen.getByTestId("star");
    expect(star).not.toHaveAttribute("aria-disabled");
    expect(screen.queryAllByRole("tooltip").filter((tip) => tip.closest(".pf-actions"))).toHaveLength(0);
    fireEvent.click(star);
    expect(star).toHaveAttribute("aria-pressed", "true");
    expect(star).toHaveTextContent("5");
    fireEvent.click(star);
    expect(star).toHaveAttribute("aria-pressed", "false");
    expect(star).toHaveTextContent("4");
    expect(api.star).not.toHaveBeenCalled();
    expect(api.unstar).not.toHaveBeenCalled();
    expect(screen.queryByTestId("edit")).toBeNull();
  });
});

describe("the hero says only what the profile holds", () => {
  it("renders a renter with no title, tier, host or figures", () => {
    hero(makeProfile({ title: null, tier: null, host: null, stats: null, ladder: null }));
    expect(screen.getByRole("heading", { level: 1 })).toHaveTextContent("Test Host");
    expect(screen.queryByTestId("stat-uptime")).toBeNull();
    expect(screen.getByLabelText("Test Host's profile card")).toHaveTextContent("Member");
  });

  it("names the tier and never wears a badge as a title", () => {
    hero(makeProfile({ tier: "veteran", title: { source: "badge", key: "marathon" } }));
    expect(screen.getAllByText("Veteran").length).toBeGreaterThan(0);
    expect(screen.queryByText(/Marathon/)).toBeNull();
  });

  it("says when an offline host was last seen", () => {
    const threeHoursAgo = new Date(Date.now() - 3 * 3600 * 1000 - 60_000).toISOString();
    hero(makeProfile({ host: { online: false, last_report_at: threeHoursAgo, hold: false, free_gpus: 0, pod_count: 1 } }));
    expect(screen.getByTestId("presence")).toHaveTextContent("Offline · Last seen 3 h ago");
  });

  it("prints the card's number, and nothing in its place for someone who never hosted", () => {
    hero(makeProfile({ card_number: "0007" }));
    expect(screen.getByText("N° 0007")).toBeInTheDocument();
    cleanup();
    hero(makeProfile({ card_number: null, host: null }));
    expect(screen.queryByText(/^N° /)).toBeNull();
  });

  it("says all in use only when a verified GPU is racked, and plain online when none is", () => {
    hero(makeProfile({ host: { online: true, last_report_at: null, hold: false, free_gpus: 0, pod_count: 2 } }));
    expect(screen.getByTestId("presence")).toHaveTextContent("Online · All in use");
    cleanup();
    hero(makeProfile({ host: { online: true, last_report_at: null, hold: false, free_gpus: 0, pod_count: 0 } }));
    expect(screen.getByTestId("presence")).toHaveTextContent(/^Online$/);
  });

  it("shows a host on a security hold as taking no new jobs", () => {
    hero(makeProfile({ host: { online: true, last_report_at: null, hold: true, free_gpus: 2, pod_count: 2 } }));
    expect(screen.getByTestId("presence")).toHaveTextContent("Online · No new jobs");
    expect(screen.getByText("Pod · 2")).toBeInTheDocument();
  });

  it("shows renters and jobs when earnings are hidden, and earnings only to whom they are shown", () => {
    hero(makeProfile({ stats: STATS }));
    expect(screen.queryByTestId("stat-earned")).toBeNull();
    expect(screen.getByTestId("stat-renters")).toHaveTextContent("35% came back");
    expect(screen.getByTestId("stat-jobs")).toHaveTextContent("+12 this week");
    expect(screen.getByTestId("stat-uptime")).toHaveTextContent("Above 99.5% SLA");
  });

  it("tells the owner their earnings are theirs alone while they are hidden", () => {
    hero(
      makeProfile({
        is_owner: true,
        show_earnings: false,
        stats: { ...STATS, earned_micros: 1_819_000_000, earned_7d_micros: 52_000_000 },
      }),
      { owner: true },
    );
    expect(screen.getByTestId("stat-earned")).toHaveTextContent("$1,819");
    expect(screen.getByTestId("stat-earned")).toHaveTextContent("Only you see this");
  });
});
