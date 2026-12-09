import { describe, it, expect, vi, beforeEach } from "vitest";
import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";

const api = vi.hoisted(() => ({
  reviews: vi.fn(),
  regulars: vi.fn(),
  record: vi.fn(),
  postReview: vi.fn(),
  replyToReview: vi.fn(),
}));

vi.mock("@/lib/profile-api", () => ({ profileApi: api }));
vi.mock("sonner", () => ({ toast: { error: vi.fn(), success: vi.fn() } }));
vi.mock("@/lib/locale", async () => (await import("./_profile-sections")).localeModule());
vi.mock("next/link", () => ({
  default: ({ href, children, ...rest }: { href: string; children: React.ReactNode }) => (
    <a href={href} {...rest}>
      {children}
    </a>
  ),
}));

import { ReviewsSection } from "@/features/profile/reviews";
import { makeProfile, makeReview, makeReviewsPage } from "./_profile-sections";

beforeEach(() => {
  vi.clearAllMocks();
  api.record.mockRejectedValue(new Error("no record in this test"));
});

describe("the regulars", () => {
  it("link only renters with a public handle and count the rest without a name or a link", async () => {
    api.reviews.mockResolvedValue(makeReviewsPage());
    api.regulars.mockResolvedValue({
      renters: 12,
      returning: 5,
      people: [
        { handle: "mira", display_name: "Mira Lab", avatar_url: null, runs: 9, since: "2026-04-02T00:00:00Z" },
        { handle: "tjk", display_name: "", avatar_url: null, runs: 3, since: "2026-07-15T00:00:00Z" },
      ],
      others: 3,
    });
    render(<ReviewsSection profile={makeProfile({ handle: "regs-a" })} />);

    expect(await screen.findByText(/5 of 12 renters came back/)).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "See all the regulars" }));

    const dialog = screen.getByRole("dialog", { name: "The regulars" });
    const links = within(dialog).getAllByRole("link");
    expect(links.map((a) => a.getAttribute("href"))).toEqual(["/@mira", "/@tjk"]);
    expect(within(dialog).getByText("9 runs · since Apr 2026")).toBeInTheDocument();
    const others = within(dialog).getByTestId("regulars-others");
    expect(others).toHaveTextContent("And 3 more renters who came back");
    expect(within(others).queryByRole("link")).not.toBeInTheDocument();

    await userEvent.keyboard("{Escape}");
    await waitFor(() => expect(screen.queryByRole("dialog")).not.toBeInTheDocument());
  });

  it("says only how many came back when none has a public profile", async () => {
    api.reviews.mockResolvedValue(makeReviewsPage());
    api.regulars.mockResolvedValue({ renters: 6, returning: 2, people: [], others: 2 });
    render(<ReviewsSection profile={makeProfile({ handle: "regs-b" })} />);
    await userEvent.click(await screen.findByRole("button", { name: "See all the regulars" }));
    const dialog = screen.getByRole("dialog");
    expect(within(dialog).queryAllByRole("link")).toHaveLength(0);
    expect(within(dialog).getByTestId("regulars-others")).toHaveTextContent("2 renters came back");
  });

  it("are not shown before anyone has come back", async () => {
    api.reviews.mockResolvedValue(makeReviewsPage());
    api.regulars.mockResolvedValue({ renters: 4, returning: 0, people: [], others: 0 });
    render(<ReviewsSection profile={makeProfile({ handle: "regs-c" })} />);
    await screen.findByText("No reviews yet");
    expect(screen.queryByRole("button", { name: "See all the regulars" })).not.toBeInTheDocument();
  });

  it("show a reviewer without a public handle by name only, with no link", async () => {
    api.regulars.mockResolvedValue({ renters: 0, returning: 0, people: [], others: 0 });
    api.reviews.mockResolvedValue(
      makeReviewsPage({ count: 1, items: [makeReview(8, 5, { author: { handle: null, display_name: "A renter", avatar_url: null } })] }),
    );
    render(<ReviewsSection profile={makeProfile({ handle: "regs-d" })} />);
    const card = (await screen.findByText("Run 8 went fine.")).closest("article")!;
    expect(within(card).getByText("A renter")).toBeInTheDocument();
    expect(within(card).queryByRole("link")).not.toBeInTheDocument();
  });
});
