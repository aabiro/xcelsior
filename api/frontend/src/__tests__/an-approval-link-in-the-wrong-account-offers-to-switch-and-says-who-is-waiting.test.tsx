import { fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import LaunchPlanApprovalPage from "@/app/(dashboard)/dashboard/launch-plans/[planId]/page";
import { BackToChat, phoneOf } from "@/components/launch-plans/back-to-chat";
import { LocaleProvider } from "@/lib/locale";

/**
 * 2026-12-09, from the production logs: the owner opened an agent's approval
 * link on an iPhone, signed in with GitHub into their other account, and the
 * page said only that the link didn't match. They found Sign out in Settings,
 * signed in again, and approved five minutes after the agent asked. The agent
 * had stopped waiting by then, the page said "Your agent starts it from
 * there", and the chat sat silent. "Back to your chat" did nothing on the
 * phone.
 */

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
const auth = vi.hoisted(() => ({
  user: { email: "other@example.com", name: "Other" } as { email?: string; name?: string } | null,
  logout: vi.fn(() => Promise.resolve()),
}));

vi.mock("@/lib/api", () => api);
vi.mock("@/lib/auth", () => ({ useAuth: () => auth }));
vi.mock("next/navigation", () => ({
  useParams: () => ({ planId: "plan-1" }),
  usePathname: () => "/dashboard/launch-plans/plan-1",
  useRouter: () => ({}),
}));

const approvedPlan = (agentListening?: boolean) => ({
  ok: true,
  ...(agentListening === undefined ? {} : { agent_listening: agentListening }),
  plan: {
    plan_id: "plan-1",
    status: "approved",
    approval_mode: "human",
    action_type: "create_instance",
    expires_at: "2099-12-06T18:00:00Z",
    version: 4,
    required_scopes: ["instances:operate"],
    estimate_micros: 13_300,
    canonical_spec: { name: "smoke-test", max_spend_micros: 13_300 },
    spend_cap: { max_spend_micros: 13_300, hourly_burn_micros: 79_800, runway_minutes: 10, stop_margin_seconds: 60 },
  },
});

const renderPage = () => render(<LocaleProvider><LaunchPlanApprovalPage /></LocaleProvider>);
const realAgent = navigator.userAgent;
const setAgent = (ua: string) => Object.defineProperty(navigator, "userAgent", { value: ua, configurable: true });

beforeEach(() => {
  api.fetchLaunchPlan.mockReset();
  auth.logout.mockClear();
  auth.user = { email: "other@example.com", name: "Other" };
});

afterEach(() => {
  setAgent(realAgent);
});

describe("an approval link opened in an account the plan isn't in", () => {
  it("says which account is signed in and switches to another, back to the same plan", async () => {
    api.fetchLaunchPlan.mockRejectedValueOnce(new api.ApiError(404, "plan not found"));
    renderPage();
    const notice = await screen.findByTestId("plan-other-account");
    expect(within(notice).getByRole("heading", { name: "This plan isn't in this account" })).toBeInTheDocument();
    expect(notice).toHaveTextContent("You're signed in as other@example.com.");
    expect(notice).toHaveTextContent("The link may be cut short");
    fireEvent.click(within(notice).getByRole("button", { name: "Switch account" }));
    expect(auth.logout).toHaveBeenCalledWith("/dashboard/launch-plans/plan-1");
  });

  it("treats a malformed link the same way, without the API's wording", async () => {
    api.fetchLaunchPlan.mockRejectedValueOnce(new api.ApiError(400, "A value in the request is not a valid identifier."));
    renderPage();
    expect(await screen.findByTestId("plan-other-account")).toBeInTheDocument();
    expect(screen.queryByText(/not a valid identifier/)).not.toBeInTheDocument();
  });

  it("still offers to switch when the account has no address to show", async () => {
    auth.user = null;
    api.fetchLaunchPlan.mockRejectedValueOnce(new api.ApiError(404, "plan not found"));
    renderPage();
    const notice = await screen.findByTestId("plan-other-account");
    expect(notice).not.toHaveTextContent("signed in as");
    expect(within(notice).getByRole("button", { name: "Switch account" })).toBeInTheDocument();
  });
});

describe("after approving, the page says whether the agent heard", () => {
  it("says the agent is starting it while the agent is still waiting", async () => {
    api.fetchLaunchPlan.mockResolvedValue(approvedPlan(true));
    renderPage();
    expect(await screen.findByTestId("plan-approved-next")).toHaveTextContent("Your agent saw it and is starting it now.");
  });

  it("says to tell the agent once it has stopped waiting", async () => {
    api.fetchLaunchPlan.mockResolvedValue(approvedPlan(false));
    renderPage();
    expect(await screen.findByTestId("plan-approved-next")).toHaveTextContent(
      "Your agent stopped waiting, so it doesn't know yet. Go back to your chat and tell it you approved.",
    );
  });

  it("keeps the plain line when the API doesn't say", async () => {
    api.fetchLaunchPlan.mockResolvedValue(approvedPlan());
    renderPage();
    expect(await screen.findByTestId("plan-approved-next")).toHaveTextContent("Go back to your chat. Your agent starts it from there.");
  });
});

describe("Back to your chat on a phone", () => {
  it("knows an iPhone, an iPad that calls itself a Mac, and an Android phone", () => {
    expect(phoneOf("Mozilla/5.0 (iPhone; CPU iPhone OS 18_7 like Mac OS X) Safari/604.1")).toBe("ios");
    expect(phoneOf("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) Safari/605.1.15", 5)).toBe("ios");
    expect(phoneOf("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) Safari/605.1.15", 0)).toBeNull();
    expect(phoneOf("Mozilla/5.0 (Linux; Android 15; Pixel 9) Chrome/131 Mobile")).toBe("android");
    expect(phoneOf("Mozilla/5.0 (X11; Linux x86_64) Chrome/131")).toBeNull();
  });

  it("says how to get back on an iPhone instead of a button that can't work", async () => {
    setAgent("Mozilla/5.0 (iPhone; CPU iPhone OS 18_7 like Mac OS X) Safari/604.1");
    render(<LocaleProvider><BackToChat /></LocaleProvider>);
    expect(await screen.findByTestId("back-to-chat-phone")).toHaveTextContent("tap Done or the back arrow at the top left");
    expect(screen.queryByTestId("back-to-chat")).toBeNull();
  });

  it("says to use Back on an Android phone", async () => {
    setAgent("Mozilla/5.0 (Linux; Android 15; Pixel 9) Chrome/131 Mobile");
    render(<LocaleProvider><BackToChat /></LocaleProvider>);
    expect(await screen.findByTestId("back-to-chat-phone")).toHaveTextContent("use your phone's Back");
  });

  it("keeps the button on a computer", () => {
    setAgent("Mozilla/5.0 (X11; Linux x86_64) Chrome/131");
    render(<LocaleProvider><BackToChat /></LocaleProvider>);
    expect(screen.getByRole("button", { name: "Back to your chat" })).toBeInTheDocument();
    expect(screen.queryByTestId("back-to-chat-phone")).toBeNull();
  });
});
