import { fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import LaunchPlanApprovalPage from "@/app/(dashboard)/dashboard/launch-plans/[planId]/page";
import { LocaleProvider } from "@/lib/locale";

// An agent told a person "10-minute smoke test, $0.0133" while the approval
// page said "Maximum authorized $0.08" (one hour) and nothing stopped the
// instance. The page must show exactly what is being approved: the limit and
// that the instance stops at it, or plainly that there is no limit.

const api = vi.hoisted(() => ({
  ApiError: class ApiError extends Error {
    constructor(public status: number, message: string) { super(message); }
  },
  approveLaunchPlan: vi.fn(),
  fetchLaunchPlan: vi.fn(),
  fetchInstance: vi.fn(),
  fetchPipeline: vi.fn(),
  revokeLaunchPlan: vi.fn(),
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
      expires_at: "2099-12-06T18:00:00Z",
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
  api.revokeLaunchPlan.mockReset();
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
    expect(screen.getByRole("button", { name: "Approve" })).toBeInTheDocument();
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
    expect(screen.getByText(/Your agent can't approve it itself/)).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Approve" }));
    const done = await screen.findByTestId("plan-approved");
    expect(within(done).getByText("Approved")).toBeInTheDocument();
    expect(within(done).getByText("Go back to your chat. Your agent starts it from there.")).toBeInTheDocument();
    expect(within(done).getByRole("button", { name: "Back to your chat" })).toBeInTheDocument();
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

describe("the approval page reads as the question the agent asked", () => {
  const ask = plan({
    action_type: "create_instance",
    estimate_micros: 13_334,
    canonical_spec: {
      name: "rtx2060-ssh-test",
      gpu_model: "RTX 2060",
      num_gpus: 1,
      image: "nvidia/cuda:12.4.1-devel-ubuntu22.04",
      max_spend_micros: 13_334,
    },
    spend_cap: { max_spend_micros: 13_334, hourly_burn_micros: 80_000, runway_minutes: 10, stop_margin_seconds: 60 },
  });

  it("asks in plain words, says nothing is charged yet, and keeps the details out of the way", async () => {
    api.fetchLaunchPlan.mockResolvedValue(ask);
    renderPage();
    expect(await screen.findByRole("heading", { name: "Start 1 × RTX 2060 for up to 10 minutes?" })).toBeInTheDocument();
    expect(screen.getByText("Ubuntu 22.04 with CUDA 12.4")).toBeInTheDocument();
    expect(screen.getByText(/Nothing runs and nothing is charged until you approve/)).toBeInTheDocument();
    expect(screen.getByTestId("plan-status")).toHaveTextContent("Waiting for you");
    expect(screen.queryByText("Plan version")).toBeNull();
    expect(screen.queryByText("Server-bound approval")).toBeNull();
    // The specification is there, folded away.
    expect(screen.getByTestId("plan-technical-details")).not.toHaveAttribute("open");
    expect(screen.getByRole("button", { name: "Approve" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Decline" })).toBeInTheDocument();
  });

  it("asks the same in French", async () => {
    localStorage.setItem("xcelsior-locale", "fr");
    api.fetchLaunchPlan.mockResolvedValue(ask);
    renderPage();
    expect(await screen.findByRole("heading", { name: "Démarrer 1 × RTX 2060 pendant au plus 10 minutes ?" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Approuver" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Refuser" })).toBeInTheDocument();
  });

  it("declines in one click, and says nothing will run", async () => {
    api.fetchLaunchPlan
      .mockResolvedValueOnce(ask)
      .mockResolvedValueOnce({ ...ask, plan: { ...ask.plan, status: "revoked" } });
    api.revokeLaunchPlan.mockResolvedValue({ ok: true });
    renderPage();
    fireEvent.click(await screen.findByRole("button", { name: "Decline" }));
    const declined = await screen.findByTestId("plan-declined");
    expect(within(declined).getByText("Nothing will run, and nothing was charged.")).toBeInTheDocument();
    expect(api.revokeLaunchPlan).toHaveBeenCalledWith("plan-1", "Declined on the approval page");
    expect(screen.queryByRole("button", { name: "Approve" })).toBeNull();
  });

  it("after approval, says so in large type and shows the instance starting, step by step", async () => {
    api.fetchLaunchPlan.mockResolvedValue({ ...ask, plan: { ...ask.plan, status: "succeeded", job_id: "job-9" } });
    api.fetchInstance.mockResolvedValue({ ok: true, instance: { status: "starting", host_id: "h1" } });
    renderPage();
    const done = await screen.findByTestId("plan-approved");
    expect(within(done).getByText("Approved")).toBeInTheDocument();
    expect(await within(done).findByText("Starting the container…")).toBeInTheDocument();
    expect(within(done).getByText("Placed on a GPU host")).toBeInTheDocument();
    expect(within(done).queryByTestId("instance-ready-choices")).not.toBeInTheDocument();
    expect(screen.getByTestId("plan-status")).toHaveTextContent("Started");
  });

  it("once SSH is ready, offers the web console or the chat as equal choices", async () => {
    api.fetchLaunchPlan.mockResolvedValue({ ...ask, plan: { ...ask.plan, status: "succeeded", job_id: "job-9" } });
    api.fetchInstance.mockResolvedValue({ ok: true, instance: { status: "running", host_id: "h1", ssh_status: { ok: true } } });
    renderPage();
    const choices = await screen.findByTestId("instance-ready-choices");
    expect(within(choices).getByRole("link", { name: "Open the web console" })).toHaveAttribute("href", "/dashboard/instances/job-9");
    expect(within(choices).getByRole("button", { name: "Back to your chat" })).toBeInTheDocument();
    expect(within(choices).getByText("Your agent has the SSH details in your chat.")).toBeInTheDocument();
  });

  it("an instance that already ended says why instead of showing steps", async () => {
    api.fetchLaunchPlan.mockResolvedValue({ ...ask, plan: { ...ask.plan, status: "succeeded", job_id: "job-9" } });
    api.fetchInstance.mockResolvedValue({ ok: true, instance: { status: "stopped", stop_reason: "spend_cap" } });
    renderPage();
    expect(await screen.findByTestId("instance-startup-ended")).toHaveTextContent("It stopped itself at its spending limit, as approved.");
  });

  it("while approved and not yet started, says it is waiting for the agent", async () => {
    api.fetchLaunchPlan.mockResolvedValue({ ...ask, plan: { ...ask.plan, status: "approved" } });
    renderPage();
    const done = await screen.findByTestId("plan-approved");
    expect(within(done).getByText("Waiting for your agent to start it…")).toBeInTheDocument();
    expect(within(done).getByRole("button", { name: "Back to your chat" })).toBeInTheDocument();
  });

  // People approved in a tab the chat opened, then lost the chat's tab and
  // asked their agent again. The button closes this tab; when the browser
  // won't let it, the page says where to go instead.
  it("takes the person back to the chat by closing the tab, or says how", async () => {
    const close = vi.spyOn(window, "close").mockImplementation(() => {});
    try {
      api.fetchLaunchPlan.mockResolvedValue({ ...ask, plan: { ...ask.plan, status: "approved" } });
      renderPage();
      const done = await screen.findByTestId("plan-approved");
      expect(within(done).queryByText(/This tab can't close itself/)).toBeNull();
      fireEvent.click(within(done).getByRole("button", { name: "Back to your chat" }));
      expect(close).toHaveBeenCalledOnce();
      expect(await within(done).findByText("This tab can't close itself. Switch to your chat's tab to carry on.")).toBeInTheDocument();
    } finally {
      close.mockRestore();
    }
  });

  it("an expired plan says nothing ran and offers no approval", async () => {
    api.fetchLaunchPlan.mockResolvedValue({ ...ask, plan: { ...ask.plan, expires_at: "2020-01-01T00:00:00Z" } });
    renderPage();
    const gone = await screen.findByTestId("plan-expired");
    expect(within(gone).getByText(/Nothing ran and nothing was charged/)).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Approve" })).toBeNull();
    expect(screen.getByTestId("plan-status")).toHaveTextContent("Expired");
  });
});

describe("a link that names no plan of this account", () => {
  it("says so plainly and asks for a new link, instead of the API's wording", async () => {
    api.fetchLaunchPlan.mockRejectedValueOnce(new api.ApiError(400, "A value in the request is not a valid identifier."));
    render(<LocaleProvider><LaunchPlanApprovalPage /></LocaleProvider>);
    expect(await screen.findByRole("heading", { name: "Approval unavailable" })).toBeInTheDocument();
    expect(screen.getByTestId("plan-unavailable")).toHaveTextContent("This link doesn't match a plan on your account");
    expect(screen.queryByText(/not a valid identifier/)).not.toBeInTheDocument();
  });
});
