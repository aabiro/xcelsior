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
const toast = vi.hoisted(() => ({ error: vi.fn(), success: vi.fn() }));

vi.mock("@/lib/profile-api", () => ({ profileApi: api }));
vi.mock("sonner", () => ({ toast }));
vi.mock("@/lib/locale", async () => (await import("./_profile-sections")).localeModule());
vi.mock("next/link", () => ({
  default: ({ href, children, ...rest }: { href: string; children: React.ReactNode }) => (
    <a href={href} {...rest}>
      {children}
    </a>
  ),
}));

import { ReviewsSection } from "@/features/profile/reviews";
import { makeProfile, makeReview as review, makeReviewsPage } from "./_profile-sections";

const ITEMS = [review(1, 5, { tags: ["uptime", "speed"] }), review(2, 4, { tags: ["value"] }), review(3, 5)];

beforeEach(() => {
  vi.clearAllMocks();
  api.regulars.mockResolvedValue({ renters: 0, returning: 0, people: [], others: 0 });
  api.record.mockRejectedValue(new Error("no record in this test"));
});

describe("reviews", () => {
  it("count reviews and praise, and never show an average score", async () => {
    api.reviews.mockResolvedValue(
      makeReviewsPage({
        count: 3,
        praise: { uptime: 2, speed: 1, card_choice: 0, value: 1 },
        renters: 8,
        repeat_renters: 2,
        models: ["RTX 4090"],
        items: ITEMS,
      }),
    );
    const { container } = render(<ReviewsSection profile={makeProfile({ handle: "praise-a" })} />);
    await waitFor(() => expect(screen.getByTestId("review-count")).toHaveTextContent("3"));

    const praise = screen.getByTestId("praise");
    expect(within(praise).getByText("Rock solid")).toBeInTheDocument();
    expect(within(praise).getByText("Fast start")).toBeInTheDocument();
    expect(within(praise).getByText("Right card")).toBeInTheDocument();
    expect(within(praise).getByText("Great value")).toBeInTheDocument();
    expect(praise.querySelector('[data-tag="uptime"]')).toHaveTextContent("×2");
    expect(praise.querySelector('[data-tag="card_choice"]')).toHaveTextContent("×0");
    expect(screen.getByText("25% of renters came back")).toBeInTheDocument();

    // each review keeps its own stars, but nothing sums them up
    expect(screen.getAllByLabelText("5 of 5 stars")).toHaveLength(2);
    const text = container.textContent ?? "";
    expect(text).not.toMatch(/4[.,]7|4[.,]67/);
    expect(text).not.toMatch(/average|moyenne|out of 5|\/\s?5\b/i);
    expect(container.querySelectorAll("[aria-label*='average' i]")).toHaveLength(0);
  });

  it("show no count before the first review: the four kinds of praise wait at zero, and an empty board says who can post one", async () => {
    api.reviews.mockResolvedValue(makeReviewsPage());
    render(<ReviewsSection profile={makeProfile({ handle: "praise-b" })} />);
    await waitFor(() => expect(screen.getByTestId("reviews-none")).toHaveTextContent("No reviews yet"));
    expect(screen.queryByTestId("review-count")).not.toBeInTheDocument();
    const praise = screen.getByTestId("praise");
    expect(praise).toHaveClass("is-zero");
    expect(within(praise).getAllByText("×0")).toHaveLength(4);
    expect(screen.getByTestId("reviews-empty")).toHaveTextContent("Nothing posted yet");
    expect(screen.getByTestId("reviews-empty")).toHaveTextContent("Renters who run a job here can review it. None have yet.");
    // The sample review card is the tour's, hidden from assistive tech and shown only while the tour runs (CSS).
    expect(screen.getByTestId("reviews-sample")).toHaveAttribute("aria-hidden", "true");
  });

  it("filter by GPU model only when there is more than one to choose", async () => {
    api.reviews.mockResolvedValue(makeReviewsPage({ count: 3, models: ["RTX 4090", "RTX 3090"], items: ITEMS }));
    render(<ReviewsSection profile={makeProfile({ handle: "praise-c" })} />);
    const group = await screen.findByRole("group", { name: "Reviews by GPU" });
    await userEvent.click(within(group).getByRole("button", { name: "RTX 3090" }));
    await waitFor(() => expect(api.reviews).toHaveBeenLastCalledWith("praise-c", { model: "RTX 3090" }));
  });

  it("load the next page from the cursor", async () => {
    api.reviews
      .mockResolvedValueOnce(makeReviewsPage({ count: 4, items: ITEMS, next_cursor: "c2" }))
      .mockResolvedValueOnce(makeReviewsPage({ count: 4, items: [review(4, 3)], next_cursor: null }));
    render(<ReviewsSection profile={makeProfile({ handle: "praise-d" })} />);
    await userEvent.click(await screen.findByRole("button", { name: "Load more" }));
    await waitFor(() => expect(screen.getByText("Run 4 went fine.")).toBeInTheDocument());
    expect(api.reviews).toHaveBeenLastCalledWith("praise-d", { model: undefined, cursor: "c2" });
    expect(screen.queryByRole("button", { name: "Load more" })).not.toBeInTheDocument();
  });
});
