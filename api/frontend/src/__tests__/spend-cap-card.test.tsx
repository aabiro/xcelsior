import { act, fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { LocaleProvider } from "@/lib/locale";

// The instance page shows the spending limit an approval set, how much of it is
// used and how long the rest lasts, and lets a person add to it. An instance
// with no limit says so and offers nothing to raise.

const { FakeApiError } = vi.hoisted(() => ({
  FakeApiError: class FakeApiError extends Error {
    status: number;
    body: unknown;
    constructor(status: number, message: string, body?: unknown) {
      super(message);
      this.status = status;
      this.body = body;
    }
  },
}));
const fetchCap = vi.fn();
const extendCap = vi.fn();
vi.mock("@/lib/api", () => ({
  ApiError: FakeApiError,
  fetchInstanceSpendCap: (...a: unknown[]) => fetchCap(...a),
  extendInstanceSpendCap: (...a: unknown[]) => extendCap(...a),
}));
const toastSuccess = vi.fn();
vi.mock("sonner", () => ({ toast: { success: (...a: unknown[]) => toastSuccess(...a), error: vi.fn() } }));
vi.mock("next/navigation", () => ({
  usePathname: () => "/dashboard/instances/j1",
  useRouter: () => ({}),
}));

import { SpendCapCard, type SpendCapCardProps } from "@/components/instances/spend-cap-card";
import { MONEY_REFRESH_MS } from "@/hooks/useSteadyValue";

const capped = {
  ok: true,
  job_id: "j1",
  capped: true,
  launch_cap_micros: 100_000,
  extensions_micros: 0,
  cap_micros: 100_000,
  spent_micros: 40_000,
  remaining_micros: 60_000,
  hourly_burn_micros: 480_000,
  remaining_seconds: 450,
  stop_margin_seconds: 60,
  running: true,
  stopped_at_cap: false,
};

const uncapped = {
  ok: true,
  job_id: "j1",
  capped: false,
  launch_cap_micros: null,
  extensions_micros: null,
  cap_micros: null,
  spent_micros: null,
  remaining_micros: null,
  hourly_burn_micros: null,
  remaining_seconds: null,
  stop_margin_seconds: null,
  running: true,
  stopped_at_cap: false,
};

function renderCard(props: Partial<SpendCapCardProps> = {}) {
  return render(
    <LocaleProvider>
      <SpendCapCard jobId="j1" live={false} terminal={false} readOnly={false} {...props} />
    </LocaleProvider>,
  );
}

beforeEach(() => {
  fetchCap.mockReset();
  extendCap.mockReset();
  toastSuccess.mockReset();
});

afterEach(() => {
  vi.useRealTimers();
});

describe("budget panel", () => {
  it("shows the limit, what is spent, what is left, and the time left at the current rate", async () => {
    fetchCap.mockResolvedValue(capped);
    renderCard();

    const card = await screen.findByTestId("spend-cap-card");
    expect(within(card).getByText("Spending limit")).toBeInTheDocument();
    expect(within(card).getByText("$0.10")).toBeInTheDocument();
    expect(within(card).getByText("$0.04")).toBeInTheDocument();
    expect(within(card).getByText("$0.06")).toBeInTheDocument();
    expect(within(card).getByText("About 7m 30s")).toBeInTheDocument();
    expect(within(card).getByText("at $0.48/hr")).toBeInTheDocument();
    expect(
      within(card).getByText(
        "The instance stops itself when it reaches this limit, up to 60 seconds early so the bill stays within it.",
      ),
    ).toBeInTheDocument();
    expect(within(card).getByRole("button", { name: "Add budget" })).toBeInTheDocument();
    expect(fetchCap).toHaveBeenCalledWith("j1");
  });

  it("says plainly when an instance has no spending limit, and offers nothing to raise", async () => {
    fetchCap.mockResolvedValue(uncapped);
    renderCard();

    const line = await screen.findByTestId("spend-cap-none");
    expect(within(line).getByText("No spending limit")).toBeInTheDocument();
    expect(
      within(line).getByText("This instance runs until it is stopped or your wallet runs out."),
    ).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Add budget" })).toBeNull();
    expect(screen.queryByTestId("spend-cap-card")).toBeNull();
  });

  it("adds minutes to the limit and shows the new figures", async () => {
    fetchCap.mockResolvedValue(capped);
    extendCap.mockResolvedValue({
      ok: true,
      applied: true,
      plan_id: "plan-ext",
      spend_cap: {
        ...capped,
        extensions_micros: 240_000,
        cap_micros: 340_000,
        remaining_micros: 300_000,
        remaining_seconds: 2_250,
      },
    });
    renderCard();

    const card = await screen.findByTestId("spend-cap-card");
    fireEvent.change(within(card).getByLabelText("Minutes to add"), { target: { value: "30" } });
    expect(within(card).getByText("About $0.24 at $0.48/hr")).toBeInTheDocument();
    fireEvent.click(within(card).getByRole("button", { name: "Add budget" }));

    expect(await within(card).findByText("$0.34")).toBeInTheDocument();
    expect(within(card).getByText("$0.10 at launch + $0.24 added")).toBeInTheDocument();
    expect(within(card).getByText("About 37m 30s")).toBeInTheDocument();
    expect(extendCap).toHaveBeenCalledWith("j1", { add_minutes: 30 });
    expect(toastSuccess).toHaveBeenCalledWith("Budget added. The limit is now $0.34.");
  });

  it("adds an amount in micros", async () => {
    fetchCap.mockResolvedValue(capped);
    extendCap.mockResolvedValue({ ok: true, applied: true, plan_id: "p", spend_cap: capped });
    renderCard();

    const card = await screen.findByTestId("spend-cap-card");
    fireEvent.click(within(card).getByRole("button", { name: "Amount" }));
    fireEvent.change(within(card).getByLabelText("Amount to add"), { target: { value: "0.5" } });
    expect(within(card).getByText("About 1h 02m at $0.48/hr")).toBeInTheDocument();
    fireEvent.click(within(card).getByRole("button", { name: "Add budget" }));

    await vi.waitFor(() => expect(extendCap).toHaveBeenCalledWith("j1", { add_micros: 500_000 }));
  });

  it("explains a wallet that cannot cover the amount, with a way to add funds", async () => {
    fetchCap.mockResolvedValue(capped);
    extendCap.mockRejectedValue(
      new FakeApiError(402, "Payment Required", { code: "insufficient_funds", status: 402 }),
    );
    renderCard();

    const card = await screen.findByTestId("spend-cap-card");
    fireEvent.change(within(card).getByLabelText("Minutes to add"), { target: { value: "60" } });
    fireEvent.click(within(card).getByRole("button", { name: "Add budget" }));

    const alert = await within(card).findByRole("alert");
    expect(alert).toHaveTextContent("Your wallet can't cover this amount. Add funds, then try again.");
    expect(within(alert).getByRole("link", { name: "Add funds" })).toHaveAttribute(
      "href",
      "/dashboard/billing?topup=true",
    );
  });

  it("explains an instance that has no limit to raise", async () => {
    fetchCap.mockResolvedValue(capped);
    extendCap.mockRejectedValue(
      new FakeApiError(409, "instance has no spending limit", { code: "instance_not_capped" }),
    );
    renderCard();

    const card = await screen.findByTestId("spend-cap-card");
    fireEvent.change(within(card).getByLabelText("Minutes to add"), { target: { value: "10" } });
    fireEvent.click(within(card).getByRole("button", { name: "Add budget" }));

    expect(await within(card).findByRole("alert")).toHaveTextContent(
      "This instance has no spending limit, so there is nothing to add to.",
    );
  });

  it("shows a team viewer the limit without the control to raise it", async () => {
    fetchCap.mockResolvedValue(capped);
    renderCard({ readOnly: true });

    await screen.findByTestId("spend-cap-card");
    expect(screen.queryByRole("button", { name: "Add budget" })).toBeNull();
  });

  it("says an instance stopped at its limit", async () => {
    fetchCap.mockResolvedValue({
      ...capped,
      spent_micros: 100_000,
      remaining_micros: 0,
      remaining_seconds: 0,
      running: false,
      stopped_at_cap: true,
    });
    renderCard();

    expect(
      await screen.findByText(/This instance stopped at its spending limit\. Add budget, then start it again\./),
    ).toBeInTheDocument();
  });

  it("re-reads the spend once a minute while the instance runs, like every running cost", async () => {
    vi.useFakeTimers({ toFake: ["setInterval", "clearInterval"] });
    fetchCap.mockResolvedValue(capped);
    renderCard({ live: true });

    await act(async () => {});
    expect(fetchCap).toHaveBeenCalledTimes(1);
    await act(async () => {
      vi.advanceTimersByTime(MONEY_REFRESH_MS - 1);
    });
    expect(fetchCap).toHaveBeenCalledTimes(1);
    await act(async () => {
      vi.advanceTimersByTime(1);
    });
    expect(fetchCap).toHaveBeenCalledTimes(2);
  });
});
