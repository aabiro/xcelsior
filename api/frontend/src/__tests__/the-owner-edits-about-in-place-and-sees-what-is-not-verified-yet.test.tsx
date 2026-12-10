import { describe, it, expect, vi, beforeEach } from "vitest";
import { act, cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import type { PublicProfile } from "@/lib/profile-api";
import { makeProfile } from "./_profile-sections";

const api = vi.hoisted(() => ({ star: vi.fn(), unstar: vi.fn(), me: vi.fn(), update: vi.fn() }));
const toast = vi.hoisted(() => ({ success: vi.fn(), error: vi.fn() }));

vi.mock("@/lib/profile-api", () => ({ profileApi: api }));
vi.mock("@/lib/locale", async () => (await import("./_profile-sections")).localeModule());
vi.mock("next/navigation", () => ({ useRouter: () => ({ push: vi.fn() }) }));
vi.mock("sonner", () => ({ toast }));
vi.mock("next/link", () => ({
  default: ({ href, children, ...rest }: { href: string; children: React.ReactNode }) => (
    <a href={href} {...rest}>
      {children}
    </a>
  ),
}));
vi.mock("@/features/serverless/region-names", () => ({
  useSubdivisionNames: () => ({}),
  subdivisionName: (code: string) => code,
}));

import AboutSection from "@/features/profile/AboutSection";
import ProfileHero from "@/features/profile/ProfileHero";

const PAYOUTS = "/dashboard/earnings";

function about(profile: PublicProfile, owner: boolean) {
  const onAboutSaved = vi.fn();
  render(<AboutSection profile={profile} code="01" owner={owner} onAboutSaved={onAboutSaved} />);
  return { onAboutSaved };
}

function hero(profile: PublicProfile, owner: boolean) {
  render(
    <ProfileHero
      profile={profile}
      owner={owner}
      preview={false}
      months={[]}
      onProfileChange={vi.fn()}
      onShare={vi.fn()}
      podOnPage={false}
    />,
  );
}

beforeEach(() => {
  cleanup();
  vi.clearAllMocks();
  api.me.mockResolvedValue({
    handle: "tester",
    profile: null,
    options: { titles: [], backdrops: [], frames: [], earned_badges: [] },
  });
});

describe("the owner edits About where it is", () => {
  it("opens the text from the pencil, saves it, and hands the new text back", async () => {
    api.update.mockResolvedValue({ profile: { about: "Two cards, cooled, checked weekly." } });
    const { onAboutSaved } = about(makeProfile({ is_owner: true }), true);

    expect(screen.getByText("Tell renters what you run and how you look after it.")).toBeInTheDocument();
    fireEvent.click(screen.getByTestId("about-edit"));
    fireEvent.change(screen.getByTestId("about-input"), { target: { value: "  Two cards, cooled, checked weekly.  " } });
    await act(async () => {
      fireEvent.click(screen.getByTestId("about-save"));
    });

    expect(api.update).toHaveBeenCalledWith({ about: "Two cards, cooled, checked weekly." });
    expect(onAboutSaved).toHaveBeenCalledWith("Two cards, cooled, checked weekly.");
    expect(screen.queryByTestId("about-input")).toBeNull();
  });

  it("closes without a write when the text did not change", async () => {
    about(makeProfile({ is_owner: true, about: "Same words." }), true);
    fireEvent.click(screen.getByTestId("about-edit"));
    await act(async () => {
      fireEvent.click(screen.getByTestId("about-save"));
    });
    expect(api.update).not.toHaveBeenCalled();
    expect(screen.queryByTestId("about-input")).toBeNull();
  });

  it("gives a visitor the text and no pencil", () => {
    about(makeProfile({ about: "Same words." }), false);
    expect(screen.getByText("Same words.")).toBeInTheDocument();
    expect(screen.queryByTestId("about-edit")).toBeNull();
  });
});

describe("what is not verified yet reads as missing", () => {
  it("dims the Verified fact and sends the owner host to payout setup", () => {
    about(makeProfile({ is_owner: true }), true);
    const fact = screen.getByTestId("fact-verified");
    expect(fact).toHaveClass("is-missing");
    expect(within(fact).getByText("Not yet")).toBeInTheDocument();
    expect(within(fact).getByRole("link", { name: /Set up payouts/ })).toHaveAttribute("href", PAYOUTS);
  });

  it("shows a visitor the same missing fact with no way in", () => {
    about(makeProfile(), false);
    const fact = screen.getByTestId("fact-verified");
    expect(fact).toHaveClass("is-missing");
    expect(within(fact).queryByRole("link")).toBeNull();
  });

  it("drops the mark once payouts are verified", () => {
    const base = makeProfile({ is_owner: true });
    about({ ...base, facts: { ...base.facts, payouts_verified: true } }, true);
    expect(screen.getByTestId("fact-verified")).not.toHaveClass("is-missing");
  });

  it("puts a dashed seal on the owner's hero that leads to payout setup, and none for a visitor", () => {
    hero(makeProfile({ is_owner: true }), true);
    expect(screen.getByTestId("seal-off")).toHaveAttribute("href", PAYOUTS);
    expect(screen.getByRole("img", { name: "Not verified yet" })).toBeInTheDocument();
    cleanup();
    hero(makeProfile(), false);
    expect(screen.queryByTestId("seal-off")).toBeNull();
  });
});

describe("Show when I'm online, turned off, hides the line", () => {
  it("shows no Online line for a hidden host even while the machine reports in", () => {
    hero(makeProfile({ presence: { state: "hidden", last_seen_at: null } }), false);
    expect(screen.queryByTestId("presence")).toBeNull();
    expect(screen.queryByText(/^Online/)).toBeNull();
  });

  it("shows the line when presence is on", () => {
    hero(makeProfile(), false);
    expect(screen.getByTestId("presence")).toHaveTextContent(/^Online/);
  });
});
