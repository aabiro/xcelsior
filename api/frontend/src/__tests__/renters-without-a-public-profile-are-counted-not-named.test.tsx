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

describe("who rented here", () => {
  it("links only renters with a public handle and counts the rest without a name or a link", async () => {
    api.reviews.mockResolvedValue(makeReviewsPage());
    api.regulars.mockResolvedValue({
      renters: 12,
      returning: 5,
      people: [
        { handle: "mira", display_name: "Mira Lab", avatar_url: null, runs: 9, since: "2026-04-02T00:00:00Z" },
        { handle: "tjk", display_name: "", avatar_url: null, runs: 1, since: "2026-07-15T00:00:00Z" },
      ],
      others: 10,
    });
    render(<ReviewsSection profile={makeProfile({ handle: "regs-a" })} />);

    expect(await screen.findByText(/12 renters · 5 came back/)).toBeInTheDocument();
    // Two faces, one faceless circle, and the count left on top.
    const pile = screen.getByTestId("renters-pile");
    expect(pile.querySelectorAll(".pgx-pile-faceless")).toHaveLength(1);
    expect(within(pile).getByText("+9")).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "See everyone who rented here" }));

    const dialog = screen.getByRole("dialog", { name: "Who rented here" });
    const links = within(dialog).getAllByRole("link");
    expect(links.map((a) => a.getAttribute("href"))).toEqual(["/@mira", "/@tjk"]);
    expect(within(dialog).getByText("9 runs · since Apr 2026")).toBeInTheDocument();
    expect(within(dialog).getByText("1 run · since Jul 2026")).toBeInTheDocument();
    const others = within(dialog).getByTestId("renters-others");
    expect(others).toHaveTextContent("And 10 more without a public profile");
    expect(within(others).queryByRole("link")).not.toBeInTheDocument();

    await userEvent.keyboard("{Escape}");
    await waitFor(() => expect(screen.queryByRole("dialog")).not.toBeInTheDocument());
  });

  it("says only how many rented when none has a public profile", async () => {
    api.reviews.mockResolvedValue(makeReviewsPage());
    api.regulars.mockResolvedValue({ renters: 6, returning: 2, people: [], others: 6 });
    render(<ReviewsSection profile={makeProfile({ handle: "regs-b" })} />);
    await userEvent.click(await screen.findByRole("button", { name: "See everyone who rented here" }));
    const dialog = screen.getByRole("dialog");
    expect(within(dialog).queryAllByRole("link")).toHaveLength(0);
    expect(within(dialog).getByTestId("renters-others")).toHaveTextContent("Renters without a public profile: 6");
  });

  it("shows from the first renter, before anyone has come back", async () => {
    api.reviews.mockResolvedValue(makeReviewsPage());
    api.regulars.mockResolvedValue({
      renters: 1,
      returning: 0,
      people: [{ handle: "solo", display_name: "Solo", avatar_url: null, runs: 1, since: "2026-11-02T00:00:00Z" }],
      others: 0,
    });
    render(<ReviewsSection profile={makeProfile({ handle: "regs-c" })} />);
    expect(await screen.findByText(/Who rented here · 1 renter$/)).toBeInTheDocument();
    expect(screen.queryByText(/came back/)).not.toBeInTheDocument();
    expect(within(screen.getByTestId("renters-pile")).queryByText(/^\+/)).not.toBeInTheDocument();
  });

  it("is not shown before anyone has rented here", async () => {
    api.reviews.mockResolvedValue(makeReviewsPage());
    api.regulars.mockResolvedValue({ renters: 0, returning: 0, people: [], others: 0 });
    render(<ReviewsSection profile={makeProfile({ handle: "regs-d" })} />);
    await screen.findByText("No reviews yet");
    expect(screen.queryByTestId("renters")).not.toBeInTheDocument();
  });

  it("show a reviewer without a public handle by name only, with no link", async () => {
    api.regulars.mockResolvedValue({ renters: 0, returning: 0, people: [], others: 0 });
    api.reviews.mockResolvedValue(
      makeReviewsPage({ count: 1, items: [makeReview(8, 5, { author: { handle: null, display_name: "A renter", avatar_url: null } })] }),
    );
    render(<ReviewsSection profile={makeProfile({ handle: "regs-e" })} />);
    const card = (await screen.findByText("Run 8 went fine.")).closest("article")!;
    expect(within(card).getByText("A renter")).toBeInTheDocument();
    expect(within(card).queryByRole("link")).not.toBeInTheDocument();
  });
});
