import { describe, it, expect, vi, beforeEach } from "vitest";
import { render, screen, waitFor } from "@testing-library/react";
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
import { makeProfile, makeReview, makeReviewsPage } from "./_profile-sections";

const ELIGIBLE = { job_id: "job-77", gpu_model: "RTX 4090", job_seconds: 26 * 3600, ended_at: "2026-12-07T09:00:00Z" };

beforeEach(() => {
  vi.clearAllMocks();
  api.regulars.mockResolvedValue({ renters: 0, returning: 0, people: [], others: 0 });
  api.record.mockRejectedValue(new Error("no record in this test"));
});

describe("the review form", () => {
  it("is not there for a visitor without an ended job here", async () => {
    api.reviews.mockResolvedValue(makeReviewsPage({ count: 1, items: [makeReview(1, 5)] }));
    render(<ReviewsSection profile={makeProfile({ handle: "form-a" })} />);
    await screen.findByText("Run 1 went fine.");
    expect(screen.queryByTestId("review-form")).not.toBeInTheDocument();
  });

  it("is not there for the owner, even with an eligible job", async () => {
    api.reviews.mockResolvedValue(makeReviewsPage({ eligibility: ELIGIBLE }));
    render(<ReviewsSection profile={makeProfile({ handle: "form-b", is_owner: true })} />);
    await screen.findByText("When a renter's job here ends, they can review it. Reviews show here.");
    expect(screen.queryByTestId("review-form")).not.toBeInTheDocument();
  });

  it("names the job it reviews, waits for stars, and posts against that job", async () => {
    api.reviews.mockResolvedValue(makeReviewsPage({ eligibility: ELIGIBLE }));
    api.postReview.mockResolvedValue(
      makeReview(9, 4, { body: "Smooth overnight run.", tags: ["speed"], author: { handle: "me", display_name: "Me", avatar_url: null } }),
    );
    render(<ReviewsSection profile={makeProfile({ handle: "form-c" })} />);

    await screen.findByTestId("review-form");
    expect(screen.getByText("You ran a 26 h job on the RTX 4090 · Dec 7 · how was it?")).toBeInTheDocument();
    const post = screen.getByRole("button", { name: "Post review" });
    expect(post).toBeDisabled();

    await userEvent.click(screen.getByRole("radio", { name: "4 of 5 stars" }));
    await userEvent.click(screen.getByRole("button", { name: "Speed" }));
    await userEvent.type(screen.getByLabelText("Your review"), "  Smooth overnight run.  ");
    expect(post).toBeEnabled();
    await userEvent.click(post);

    await waitFor(() =>
      expect(api.postReview).toHaveBeenCalledWith("form-c", { job_id: "job-77", stars: 4, tags: ["speed"], body: "Smooth overnight run." }),
    );
    expect(await screen.findByText("Thanks · your review is live below")).toBeInTheDocument();
    expect(screen.getByText("Smooth overnight run.")).toBeInTheDocument();
    expect(screen.queryByTestId("review-form")).not.toBeInTheDocument();
    expect(screen.getByTestId("review-count")).toHaveTextContent("1");
  });

  it("keeps the form and says why when the server refuses", async () => {
    api.reviews.mockResolvedValue(makeReviewsPage({ eligibility: ELIGIBLE }));
    api.postReview.mockRejectedValue(new Error("You already reviewed this job."));
    render(<ReviewsSection profile={makeProfile({ handle: "form-d" })} />);
    await screen.findByTestId("review-form");
    await userEvent.click(screen.getByRole("radio", { name: "5 of 5 stars" }));
    await userEvent.click(screen.getByRole("button", { name: "Post review" }));
    await waitFor(() => expect(toast.error).toHaveBeenCalledWith("You already reviewed this job."));
    expect(screen.getByTestId("review-form")).toBeInTheDocument();
  });
});
