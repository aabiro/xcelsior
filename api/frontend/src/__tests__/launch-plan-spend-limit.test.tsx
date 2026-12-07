import { fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import LaunchPlanApprovalPage from "@/app/(dashboard)/dashboard/launch-plans/[planId]/page";
import { LocaleProvider } from "@/lib/locale";

// An agent told a person "10-minute smoke test, $0.0133" while the approval
// page said "Maximum authorized $0.08" (one hour) and nothing stopped the
// instance. The page must show exactly what is being approved: the limit and
// that the instance stops at it, or plainly that there is no limit.

const api = vi.hoisted(() => ({
  approveLaunchPlan: vi.fn(),
  fetchLaunchPlan: vi.fn(),
  fetchPipeline: vi.fn(),
}));

vi.mock("@/lib/api", () => api);
vi.mock("next/navigation", () => ({
  useParams: () => ({ planId: "plan-1" }),
  usePathname: () => "/dashboard/launch-plans/plan-1",
  useRouter: () => ({}),
}));

function plan(overrides: Record<string, unknown>) {
  return {
    ok: true,
    plan: {
      plan_id: "plan-1",
      status: "awaiting_approval",
      approval_mode: "human",
      expires_at: "2026-12-06T18:00:00Z",
      version: 3,
      required_scopes: ["instances:operate"],
      ...overrides,
    },
  };
}

const cappedLaunch = plan({
  action_type: "create_instance",
  estimate_micros: 13_300,
  canonical_spec: { name: "smoke-test", max_spend_micros: 13_300 },
  spend_cap: {
    max_spend_micros: 13_300,
    hourly_burn_micros: 79_800,
    runway_minutes: 10,
    stop_margin_seconds: 60,
  },
});

const renderPage = () =>
  render(
    <LocaleProvider>
      <LaunchPlanApprovalPage />
    </LocaleProvider>,
  );

beforeEach(() => {
  api.approveLaunchPlan.mockReset();
  api.fetchLaunchPlan.mockReset();
  api.fetchPipeline.mockReset();
});

afterEach(() => {
  localStorage.removeItem("xcelsior-locale");
});

describe("an instance launch with a spending limit", () => {
  it("shows the limit, how long it lasts, and that the instance stops itself there", async () => {
    api.fetchLaunchPlan.mockResolvedValue(cappedLaunch);
    renderPage();

    const panel = await screen.findByTestId("plan-spend-limit");
    expect(within(panel).getByText("Spending limit")).toBeInTheDocument();
    expect(within(panel).getByText("$0.0133")).toBeInTheDocument();
    expect(within(panel).getByText("About 10 min at $0.0798/hr")).toBeInTheDocument();
    expect(
      within(panel).getByText("The instance stops itself when it reaches this limit."),
    ).toBeInTheDocument();
    // A stopped instance bills nothing itself; only attached volumes do.
    expect(
      within(panel).getByText("The limit covers GPU time. Volumes you attach are billed separately."),
    ).toBeInTheDocument();
    expect(screen.queryByText("Maximum authorized")).toBeNull();
    expect(screen.queryByText("$0.08")).toBeNull();
    expect(screen.getByRole("button", { name: "Approve this exact plan" })).toBeInTheDocument();
  });

  it("says the same in French", async () => {
    localStorage.setItem("xcelsior-locale", "fr");
    api.fetchLaunchPlan.mockResolvedValue(cappedLaunch);
    renderPage();

    expect(await screen.findByText("Limite de dépenses")).toBeInTheDocument();
    expect(screen.getByText(/^Environ 10 min à 0,0798\s*\$\/h$/)).toBeInTheDocument();
    expect(
      screen.getByText("L’instance s’arrête d’elle-même lorsqu’elle atteint cette limite."),
    ).toBeInTheDocument();
    expect(
      screen.getByText(
        "La limite couvre le temps GPU. Les volumes que vous associez sont facturés séparément.",
      ),
    ).toBeInTheDocument();
  });
});

describe("an instance launch with no spending limit", () => {
  it("says there is no limit and that the figure is one hour of use, not a maximum", async () => {
    api.fetchLaunchPlan.mockResolvedValue(
      plan({
        action_type: "create_instance",
        estimate_micros: 80_000,
        canonical_spec: { name: "long-run" },
        spend_cap: null,
      }),
    );
    renderPage();

    const panel = await screen.findByTestId("plan-no-spend-limit");
    expect(within(panel).getByText("No spending limit")).toBeInTheDocument();
    expect(within(panel).getByText("One hour of use")).toBeInTheDocument();
    expect(within(panel).getByText("$0.08")).toBeInTheDocument();
    expect(
      within(panel).getByText(
        "This instance runs until it is stopped or your wallet runs out. The figure shown is one hour of use, not a limit.",
      ),
    ).toBeInTheDocument();
    expect(screen.queryByText("Maximum authorized")).toBeNull();
    expect(screen.queryByTestId("plan-spend-limit")).toBeNull();
  });
});

describe("a plan that adds to an instance's budget", () => {
  const extension = plan({
    action_type: "extend_spend_cap",
    estimate_micros: 50_000,
    canonical_spec: { job_id: "job-42", add_micros: 50_000, instance_name: "smoke-test" },
    job_id: "job-42",
  });

  it("names the instance and the amount, and approves through the same flow", async () => {
    api.fetchLaunchPlan
      .mockResolvedValueOnce(extension)
      .mockResolvedValueOnce({ ...extension, plan: { ...extension.plan, status: "approved" } });
    api.approveLaunchPlan.mockResolvedValue({ ok: true });
    renderPage();

    expect(
      await screen.findByRole("heading", { name: "Add to an instance's budget" }),
    ).toBeInTheDocument();
    const panel = screen.getByTestId("plan-spend-limit-extension");
    expect(within(panel).getByText("Added to the spending limit")).toBeInTheDocument();
    expect(within(panel).getByText("$0.05")).toBeInTheDocument();
    expect(screen.getByText("smoke-test")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "job-42" })).toHaveAttribute(
      "href",
      "/dashboard/instances/job-42",
    );
    expect(screen.queryByText("Maximum authorized")).toBeNull();
    // The page's own safety copy stays.
    expect(screen.getByText(/Your agent prepared this plan but cannot approve it/)).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Approve this exact plan" }));
    expect(
      await screen.findByText("Approved. Return to your agent to execute plan plan-1."),
    ).toBeInTheDocument();
    expect(api.approveLaunchPlan).toHaveBeenCalledWith("plan-1", 3);
  });
});

describe("a sweep", () => {
  const sweep = (overrides: Record<string, unknown>) =>
    plan({
      action_type: "create_image_sweep",
      canonical_spec: { name: "sweep", count: 4, gpu_model: "H100" },
      ...overrides,
    });

  it("with a limit, states the most it may spend and the limit of each instance", async () => {
    api.fetchLaunchPlan.mockResolvedValue(
      sweep({
        estimate_micros: 6_000_000,
        spend_cap: {
          max_spend_micros: 1_500_000,
          hourly_burn_micros: 3_000_000,
          runway_minutes: 30,
          stop_margin_seconds: 60,
          members: 4,
          total_max_spend_micros: 6_000_000,
        },
      }),
    );
    renderPage();

    expect(await screen.findByText("Maximum authorized")).toBeInTheDocument();
    expect(screen.getByTestId("plan-sweep-limit")).toHaveTextContent(
      "Limit $1.50 per instance · 4 instances, up to $6.00",
    );
  });

  it("without one, calls its estimate the first hour, not a maximum", async () => {
    // One hour of each instance; nothing stops them there.
    api.fetchLaunchPlan.mockResolvedValue(sweep({ estimate_micros: 12_000_000, spend_cap: null }));
    renderPage();

    expect(await screen.findByText("First-hour GPU estimate")).toBeInTheDocument();
    expect(screen.queryByText("Maximum authorized")).toBeNull();
    expect(screen.queryByTestId("plan-sweep-limit")).toBeNull();
  });
});
