import { render, screen, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import LaunchPlansIndexPage from "@/app/(dashboard)/dashboard/launch-plans/page";
import { PendingApprovalsLink } from "@/components/dashboard/pending-approvals-link";
import { LocaleProvider } from "@/lib/locale";

// An agent prepared a plan that needed the owner's approval and the owner
// never saw it: this page said "a launch plan does not have a list". It must
// list what is waiting, say what each plan launches or raises and for how
// much, when it expires, and open the plan's own page.

const api = vi.hoisted(() => ({
  fetchLaunchPlans: vi.fn(),
  PENDING_PLANS_LIMIT: 50,
}));

vi.mock("@/lib/api", () => api);
vi.mock("next/navigation", () => ({
  useParams: () => ({}),
  usePathname: () => "/dashboard/launch-plans",
  useRouter: () => ({}),
}));

const minutesFromNow = (minutes: number) => new Date(Date.now() + minutes * 60_000).toISOString();

function row(overrides: Record<string, unknown>) {
  return {
    plan_id: "plan-1",
    action_type: "create_instance",
    status: "quoted",
    approval_mode: "human",
    estimate_micros: 13_300,
    currency: "CAD",
    spend_cap: null,
    display_name: "smoke-test · 1× RTX 4090",
    job_id: null,
    needs_person: true,
    expired: false,
    created_at: minutesFromNow(-5),
    expires_at: minutesFromNow(52),
    decided_at: null,
    approval_url: "/dashboard/launch-plans/plan-1",
    ...overrides,
  };
}

const cappedLaunch = row({
  spend_cap: {
    max_spend_micros: 13_300,
    hourly_burn_micros: 79_800,
    runway_minutes: 10,
    stop_margin_seconds: 60,
  },
});
const budgetRaise = row({
  plan_id: "plan-2",
  action_type: "extend_spend_cap",
  estimate_micros: 50_000,
  display_name: "smoke-test",
  job_id: "job-42",
  approval_url: "/dashboard/launch-plans/plan-2",
});
const approved = row({
  plan_id: "plan-3",
  status: "approved",
  needs_person: false,
  display_name: "yesterday · 1× H100",
  estimate_micros: 80_000,
  decided_at: minutesFromNow(-120),
  approval_url: "/dashboard/launch-plans/plan-3",
});
const lapsed = row({
  plan_id: "plan-4",
  needs_person: false,
  expired: true,
  display_name: "missed · 1× L40S",
  decided_at: minutesFromNow(-30),
  approval_url: "/dashboard/launch-plans/plan-4",
});
const selfApproving = row({
  plan_id: "plan-5",
  approval_mode: "standing_policy",
  needs_person: false,
  display_name: "envelope · 1× RTX 4090",
  approval_url: "/dashboard/launch-plans/plan-5",
});

const cappedSweep = row({
  plan_id: "plan-6",
  action_type: "create_image_sweep",
  estimate_micros: 6_000_000,
  display_name: "sweep · 4 × 1× H100",
  spend_cap: {
    max_spend_micros: 1_500_000,
    hourly_burn_micros: 3_000_000,
    runway_minutes: 30,
    stop_margin_seconds: 60,
    members: 4,
    total_max_spend_micros: 6_000_000,
  },
  approval_url: "/dashboard/launch-plans/plan-6",
});

function serve(pending: unknown[], all: unknown[]) {
  api.fetchLaunchPlans.mockImplementation((status: string) =>
    Promise.resolve({ ok: true, status, plans: status === "pending" ? pending : all }),
  );
}

const renderPage = () =>
  render(
    <LocaleProvider>
      <LaunchPlansIndexPage />
    </LocaleProvider>,
  );

beforeEach(() => {
  api.fetchLaunchPlans.mockReset();
});

afterEach(() => {
  localStorage.removeItem("xcelsior-locale");
});

describe("the plans page", () => {
  it("lists each waiting plan with what it launches, its limit, its expiry and a link", async () => {
    serve([cappedLaunch, budgetRaise], [cappedLaunch, budgetRaise]);
    renderPage();

    const rows = await screen.findAllByTestId("pending-plan");
    expect(rows).toHaveLength(2);

    const launch = within(rows[0]);
    expect(launch.getByText("Launch")).toBeInTheDocument();
    expect(launch.getByText("smoke-test · 1× RTX 4090")).toBeInTheDocument();
    expect(launch.getByText("Limit $0.0133 · About 10 min at $0.0798/hr")).toBeInTheDocument();
    expect(launch.getByText("Expires in 52 minutes")).toBeInTheDocument();
    expect(launch.getByRole("link")).toHaveAttribute("href", "/dashboard/launch-plans/plan-1");

    const raise = within(rows[1]);
    expect(raise.getByText("More budget")).toBeInTheDocument();
    expect(raise.getByText("Adds $0.05 to the limit")).toBeInTheDocument();
    expect(raise.getByRole("link")).toHaveAttribute("href", "/dashboard/launch-plans/plan-2");

    expect(api.fetchLaunchPlans).toHaveBeenCalledWith("pending", 50);
    expect(screen.queryByText(/does not have a list/)).toBeNull();
  });

  it("shows recently decided plans below, and not the ones nobody has decided", async () => {
    serve([cappedLaunch], [cappedLaunch, approved, lapsed, selfApproving]);
    renderPage();

    expect(await screen.findByRole("heading", { name: "Recently decided" })).toBeInTheDocument();
    const decided = screen.getAllByTestId("decided-plan");
    expect(decided.map((el) => within(el).getByRole("link").getAttribute("href"))).toEqual([
      "/dashboard/launch-plans/plan-3",
      "/dashboard/launch-plans/plan-4",
    ]);
    expect(within(decided[0]).getByText("Approved")).toBeInTheDocument();
    expect(within(decided[0]).getByText("No spending limit, $0.08/hr")).toBeInTheDocument();
    expect(within(decided[0]).getByText("2 hours ago")).toBeInTheDocument();
    expect(within(decided[1]).getByText("Expired")).toBeInTheDocument();
    expect(screen.queryByText("envelope · 1× RTX 4090")).toBeNull();
  });

  it("states a sweep's limit per instance and in all", async () => {
    serve([cappedSweep], [cappedSweep]);
    renderPage();

    const [sweep] = await screen.findAllByTestId("pending-plan");
    expect(
      within(sweep).getByText("Limit $1.50 per instance · 4 instances, up to $6.00"),
    ).toBeInTheDocument();
  });

  it("says plainly when nothing is waiting", async () => {
    serve([], []);
    renderPage();

    expect(await screen.findByTestId("no-pending-plans")).toHaveTextContent(
      "Nothing is waiting for your approval.",
    );
    expect(screen.queryByRole("heading", { name: "Recently decided" })).toBeNull();
  });

  it("says the same in French", async () => {
    localStorage.setItem("xcelsior-locale", "fr");
    serve([cappedLaunch], [cappedLaunch]);
    renderPage();

    // The French dictionary loads after the first render; wait for it.
    expect(await screen.findByText("Lancement")).toBeInTheDocument();
    const [first] = screen.getAllByTestId("pending-plan");
    expect(
      within(first).getByText(/^Limite de 0,0133\s*\$ · Environ 10 min à 0,0798\s*\$\/h$/),
    ).toBeInTheDocument();
    expect(within(first).getByText("Expire dans 52 minutes")).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: "Plans en attente de votre approbation" })).toBeInTheDocument();
  });

  it("reports a list that could not be read", async () => {
    api.fetchLaunchPlans.mockRejectedValue(new Error("Service unavailable"));
    renderPage();

    expect(await screen.findByRole("alert")).toHaveTextContent("Service unavailable");
  });
});

describe("the count of approvals waiting, where agents are connected", () => {
  it("links to the list when something is waiting", async () => {
    serve([cappedLaunch, budgetRaise], []);
    render(
      <LocaleProvider>
        <PendingApprovalsLink />
      </LocaleProvider>,
    );

    const link = await screen.findByTestId("pending-approvals-link");
    expect(link).toHaveTextContent("2 approvals waiting");
    expect(link).toHaveAttribute("href", "/dashboard/launch-plans");
  });

  it("says nothing when nothing is waiting", async () => {
    serve([], []);
    render(
      <LocaleProvider>
        <PendingApprovalsLink />
      </LocaleProvider>,
    );

    await vi.waitFor(() => expect(api.fetchLaunchPlans).toHaveBeenCalledWith("pending", 50));
    expect(screen.queryByTestId("pending-approvals-link")).toBeNull();
  });
});
