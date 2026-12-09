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
import { makeProfile, makeReview, makeReviewsPage } from "./_profile-sections";

beforeEach(() => {
  vi.clearAllMocks();
  api.regulars.mockResolvedValue({ renters: 0, returning: 0, people: [], others: 0 });
  api.record.mockRejectedValue(new Error("no record in this test"));
});

describe("a host's reply", () => {
  it("is written under the review and saved to that review", async () => {
    const original = makeReview(5, 4);
    api.reviews.mockResolvedValue(makeReviewsPage({ count: 1, items: [original] }));
    api.replyToReview.mockResolvedValue({ ...original, reply: "Thanks, the driver is updated now.", replied_at: "2026-12-08T10:00:00Z" });
    render(<ReviewsSection profile={makeProfile({ handle: "reply-a", is_owner: true, display_name: "Kestrel Labs" })} />);

    const card = (await screen.findByText("Run 5 went fine.")).closest("article")!;
    await userEvent.click(within(card).getByRole("button", { name: "Reply" }));
    await userEvent.type(within(card).getByLabelText("Your reply"), "Thanks, the driver is updated now.");
    await userEvent.click(within(card).getByRole("button", { name: "Save reply" }));

    await waitFor(() => expect(api.replyToReview).toHaveBeenCalledWith(5, "Thanks, the driver is updated now."));
    expect(await within(card).findByText("Kestrel Labs replied")).toBeInTheDocument();
    expect(within(card).getByText("Thanks, the driver is updated now.")).toBeInTheDocument();
    expect(within(card).getByRole("button", { name: "Edit reply" })).toBeInTheDocument();
  });

  it("is removed by saving it empty", async () => {
    const replied = makeReview(6, 5, { reply: "Glad it ran well.", replied_at: "2026-12-01T00:00:00Z" });
    api.reviews.mockResolvedValue(makeReviewsPage({ count: 1, items: [replied] }));
    api.replyToReview.mockResolvedValue({ ...replied, reply: null, replied_at: null });
    render(<ReviewsSection profile={makeProfile({ handle: "reply-b", is_owner: true })} />);

    const card = (await screen.findByText("Run 6 went fine.")).closest("article")!;
    await userEvent.click(within(card).getByRole("button", { name: "Edit reply" }));
    await userEvent.clear(within(card).getByRole("textbox"));
    await userEvent.click(within(card).getByRole("button", { name: "Remove reply" }));
    await waitFor(() => expect(api.replyToReview).toHaveBeenCalledWith(6, ""));
    await waitFor(() => expect(within(card).queryByText("Glad it ran well.")).not.toBeInTheDocument());
  });

  it("cannot be started by a visitor", async () => {
    api.reviews.mockResolvedValue(makeReviewsPage({ count: 1, items: [makeReview(7, 5, { reply: "Thank you." })] }));
    render(<ReviewsSection profile={makeProfile({ handle: "reply-c", display_name: "Kestrel Labs" })} />);
    const card = (await screen.findByText("Run 7 went fine.")).closest("article")!;
    expect(within(card).getByText("Kestrel Labs replied")).toBeInTheDocument();
    expect(within(card).queryByRole("button")).not.toBeInTheDocument();
  });
});
