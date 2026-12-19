import { describe, expect, it, vi, beforeEach } from "vitest";
import { fireEvent, render, screen, within } from "@testing-library/react";

// The host panel (owner, 2026-12-19): every problem says what happened, why,
// how to fix it and how to start again; the seven checks are a shield with a
// red band on the failed layer; the panel replaces the setup steps after a
// machine's first check; Xcel AI's bubble can be closed per problem.

vi.mock("@/lib/locale", () => ({
  useLocale: () => ({
    t: (key: string, vars?: Record<string, string | number>) => (vars ? `${key} ${JSON.stringify(vars)}` : key),
    displayLocale: "en",
    locale: "en",
  }),
}));

import {
  alertKey,
  assistantAlertShown,
  dismissAlert,
  dotClass,
  isAlertDismissed,
  issueAnchor,
  issueClass,
  passedFirstCheck,
  pickHost,
  pruneDismissed,
  readPanelParams,
  shieldLayerState,
  shieldSummary,
  showPanel,
  BUBBLE_DISMISS_KEY,
  type HostIssue,
  type HostLayer,
  type HostSummary,
  type HostView,
} from "@/lib/host-panel";
import { setAiPrefill, takeAiPrefill } from "@/lib/ai-prefill";
import { HostShield } from "@/components/host-panel/host-shield";
import { IssueCard } from "@/components/host-panel/issue-card";
import { mergeEvents } from "@/components/host-panel/host-log";
import { actionFor, blockedReason } from "@/components/host-panel/machine-panel";
import { widgetHref, widgetLabel } from "@/components/host-panel/host-status-widget";

function issue(overrides: Partial<HostIssue> = {}): HostIssue {
  return {
    code: "network_quality",
    layer: "network_quality",
    who: "you",
    who_label: "You can fix this",
    fix_on: "machine",
    action: "check_again",
    action_label: "Check again now",
    severity: "blocking",
    title: "Your internet connection was too slow",
    short: "Internet too slow",
    plain: "The network test could not move data fast enough.",
    steps: ["Plug the machine into the router with a cable.", "Check again."],
    commands: [],
    facts: [
      { key: "measured", label: "Measured", value: "1.1 Mbps with 10% packet loss and 1 ms jitter" },
      { key: "required", label: "Needed", value: "at least 100 Mbps, at most 2% loss and 50 ms jitter" },
    ],
    docs_url: "https://xcelsior.ca/faq#issue-network-quality",
    support_email: "support@xcelsior.ca",
    ...overrides,
  };
}

const LAYER_CODES = [
  "gpu_identity",
  "cuda_readiness",
  "pcie_bandwidth",
  "thermal_stability",
  "network_quality",
  "allocatable_vram",
  "security_posture",
];

function layers(statuses: Record<string, string> = {}): HostLayer[] {
  return LAYER_CODES.map((code) => {
    const status = statuses[code] ?? "pass";
    return {
      code,
      name: `name:${code}`,
      purpose: `purpose:${code}`,
      status,
      measured: status === "none" ? "" : `measured:${code}`,
      required: status === "none" ? "" : `required:${code}`,
      checked_at: 1766170000,
      issue: status === "fail" ? issue({ code, layer: code }) : null,
    };
  });
}

function view(overrides: Partial<HostView> = {}): HostView {
  return {
    host_id: "host-a",
    name: "tower",
    gpu_model: "RTX 4090",
    status: "active",
    version: 3,
    online: true,
    last_seen_at: 1766170000,
    admitted: true,
    paused: false,
    readiness: { state: "ready", label: "Ready for rentals", ready: true, dot: "green" },
    issues: [],
    gpus: [],
    gpus_online: 1,
    gpus_renting: 0,
    network: null,
    agent: {
      version: "2.6.4",
      latest: "2.6.5",
      update_available: true,
      update_pending: false,
      last_update: null,
      update_command: "curl -fsSL https://xcelsior.ca/install.sh | bash -s -- --update",
      install_command: "curl -fsSL https://xcelsior.ca/install.sh | bash",
    },
    verification: {
      state: "verified",
      freshness: "fresh",
      score: 98,
      last_check_at: 1766170000,
      next_check_at: 1766256400,
      checking: false,
      hold: null,
      layers: layers(),
    },
    failures: [],
    actions: {
      check_again: { allowed: true, reason: "", label: "Check again now", confirms_fix: false, left_this_hour: 6 },
      update_agent: { allowed: true, reason: "", label: "Update the worker", command: "" },
      pause: { allowed: true, paused: false, label: "" },
    },
    ...overrides,
  };
}

const NO_PARAMS = { host: null, session: null, issue: null, setup: false };

describe("every problem falls into one of the classes the owner asked for", () => {
  it("try again, fix your internet, something is missing, fix it here, the renter, us", () => {
    expect(issueClass({ code: "checking", who: "wait", fix_on: "nowhere" })).toBe("retry");
    expect(issueClass({ code: "network_quality", who: "you", fix_on: "machine" })).toBe("internet");
    expect(issueClass({ code: "install_network", who: "you", fix_on: "machine" })).toBe("internet");
    expect(issueClass({ code: "install_docker", who: "you", fix_on: "machine" })).toBe("machine");
    expect(issueClass({ code: "paused", who: "you", fix_on: "site" })).toBe("here");
    expect(issueClass({ code: "rental_failed_renter", who: "renter", fix_on: "nowhere" })).toBe("renter");
    expect(issueClass({ code: "identity_hold", who: "us", fix_on: "nowhere" })).toBe("us");
  });

  it("colours a dot green, red, or amber for anything in between", () => {
    expect(dotClass("green")).toBe("bg-emerald");
    expect(dotClass("red")).toBe("bg-accent-red");
    expect(dotClass("amber")).toBe("bg-accent-gold");
    expect(dotClass(undefined)).toBe("bg-accent-gold");
  });

  it("anchors an issue the way the help page does", () => {
    expect(issueAnchor("network_quality")).toBe("issue-network-quality");
  });
});

describe("the shield", () => {
  it("draws a passed layer green, a failed one red, and one with no reading neutral", () => {
    expect(shieldLayerState("pass")).toBe("ok");
    expect(shieldLayerState("fail")).toBe("fail");
    expect(shieldLayerState("unknown")).toBe("none");
    expect(shieldLayerState("none")).toBe("none");
    const s = shieldSummary(layers({ network_quality: "fail", security_posture: "none" }));
    expect(s).toEqual({ ok: 5, failed: 1, none: 1, total: 7, firstFailed: 4 });
  });

  it("opens the failed layer's red alert with its plain words, figures and fix", () => {
    const onAction = vi.fn();
    render(<HostShield layers={layers({ network_quality: "fail" })} hostName="tower" checking={false} onAction={onAction} />);
    const shield = screen.getByTestId("host-shield");
    expect(shield).toHaveAttribute("data-state", "fail");
    const band = shield.querySelector('g[data-layer="network_quality"]');
    expect(band).toHaveAttribute("data-status", "fail");
    expect(band?.getAttribute("class")).toContain("fail");
    expect(shield.querySelectorAll('g[data-status="ok"]').length).toBe(6);
    const detail = screen.getByTestId("host-shield-detail");
    const alert = within(detail).getByRole("alert");
    expect(alert).toHaveTextContent("Your internet connection was too slow");
    expect(alert).toHaveTextContent("The network test could not move data fast enough.");
    expect(within(detail).getByTestId("issue-facts")).toHaveTextContent("1.1 Mbps with 10% packet loss");
    expect(alert).toHaveTextContent("Plug the machine into the router with a cable.");
    fireEvent.click(within(detail).getByRole("button", { name: /Check again now/ }));
    expect(onAction).toHaveBeenCalledWith(expect.objectContaining({ code: "network_quality" }));
    expect(screen.getByTestId("host-shield-count")).toHaveTextContent("6/7");
  });

  it("shows what a passed layer measured when the owner picks it", () => {
    render(<HostShield layers={layers()} hostName="tower" checking={false} />);
    expect(screen.queryByTestId("host-shield-detail")).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: /name:pcie_bandwidth/, expanded: false }));
    expect(screen.getByTestId("host-shield-detail")).toHaveTextContent("measured:pcie_bandwidth");
  });
});

describe("an issue card", () => {
  it("names the class, shows the figures, and presses its one button", () => {
    const onAction = vi.fn();
    render(<IssueCard issue={issue()} hostName="tower" onAction={onAction} />);
    expect(screen.getByText("dash.hostpanel.class_internet")).toBeInTheDocument();
    expect(screen.getByTestId("issue-facts")).toHaveTextContent("at least 100 Mbps");
    fireEvent.click(screen.getByRole("button", { name: "Check again now" }));
    expect(onAction).toHaveBeenCalledTimes(1);
  });

  it("says in words why its button cannot run now", () => {
    render(<IssueCard issue={issue()} onAction={() => {}} actionDisabledReason="A check is running now." />);
    expect(screen.getByRole("button", { name: "Check again now" })).toBeDisabled();
    expect(screen.getByText("A check is running now.")).toBeInTheDocument();
  });

  it("has no button for a problem nobody has to act on", () => {
    render(<IssueCard issue={issue({ code: "rental_failed_renter", who: "renter", action: "none", action_label: "", severity: "info" })} onAction={() => {}} />);
    expect(screen.queryByRole("button", { name: /Check again/ })).toBeNull();
    expect(screen.getByText("dash.hostpanel.class_renter")).toBeInTheDocument();
  });
});

describe("the buttons that start again", () => {
  const t = (key: string) => key;
  it("map each issue action to what the panel does", () => {
    expect(actionFor({ action: "check_again" })).toBe("check");
    expect(actionFor({ action: "confirm_fixed" })).toBe("check");
    expect(actionFor({ action: "update_agent" })).toBe("update");
    expect(actionFor({ action: "resume" })).toBe("resume");
    expect(actionFor({ action: "contact_support" })).toBe("report");
    expect(actionFor({ action: "rerun_install" })).toBe("setup");
    expect(actionFor({ action: "restart_agent" })).toBe("copy_restart");
    expect(actionFor({ action: "none" })).toBeNull();
  });

  it("explain a blocked check or update with the server's reason", () => {
    const v = view({
      actions: {
        check_again: { allowed: false, reason: "renting", label: "", confirms_fix: false, left_this_hour: 2 },
        update_agent: { allowed: false, reason: "current", label: "", command: "" },
        pause: { allowed: true, paused: false, label: "" },
      },
    });
    expect(blockedReason(v, "check", t)).toBe("dash.hostpanel.check_blocked_renting");
    expect(blockedReason(v, "update", t)).toBe("dash.hostpanel.update_blocked_current");
    expect(blockedReason(view(), "check", t)).toBeUndefined();
  });
});

describe("the panel or the setup steps", () => {
  it("keeps the steps until a machine has passed its first check", () => {
    expect(showPanel([], NO_PARAMS)).toBe(false);
    const fresh = view({ admitted: false, verification: { ...view().verification, state: "unverified", last_check_at: null } });
    expect(passedFirstCheck(fresh)).toBe(false);
    expect(showPanel([fresh], NO_PARAMS)).toBe(false);
    expect(showPanel([view()], NO_PARAMS)).toBe(true);
  });

  it("still shows the panel for a machine that lost its verification", () => {
    const lost = view({ verification: { ...view().verification, state: "deverified" } });
    expect(showPanel([lost], NO_PARAMS)).toBe(true);
  });

  it("opens the panel from a link, and the steps for another machine", () => {
    expect(showPanel([], { ...NO_PARAMS, session: "setup-1" })).toBe(true);
    expect(showPanel([], { ...NO_PARAMS, issue: "install_docker" })).toBe(true);
    expect(showPanel([view()], { ...NO_PARAMS, setup: true })).toBe(false);
  });

  it("reads only well-formed link values", () => {
    const params = readPanelParams(new URLSearchParams("host=host-a&session=setup-9f&issue=<script>&setup=another"));
    expect(params).toEqual({ host: "host-a", session: "setup-9f", issue: null, setup: true });
  });

  it("selects the linked machine, else the one with the linked issue, else one that needs attention", () => {
    const a = view({ host_id: "a" });
    const b = view({
      host_id: "b",
      readiness: { state: "attention", label: "", ready: false, dot: "red" },
      issues: [issue()],
    });
    expect(pickHost([a, b], { ...NO_PARAMS, host: "a" }, null)).toBe("a");
    expect(pickHost([a, b], { ...NO_PARAMS, issue: "network_quality" }, null)).toBe("b");
    expect(pickHost([a, b], NO_PARAMS, null)).toBe("b");
    expect(pickHost([a, b], NO_PARAMS, "a")).toBe("a");
  });
});

describe("Xcel AI's bubble", () => {
  function memoryStorage() {
    const map = new Map<string, string>();
    return {
      getItem: (k: string) => map.get(k) ?? null,
      setItem: (k: string, v: string) => void map.set(k, v),
    };
  }
  const summary = (code: string | null): Pick<HostSummary, "assistant" | "worst"> => ({
    worst: code ? { host_id: "a", name: "tower", code, title: "", short: "GPU offline", fix_on: "machine", who: "you" } : null,
    assistant: code
      ? { alert: true, code, host_id: "a", bubble: "GPU offline", prompt: "My machine tower shows: offline.", can_fix: false }
      : null,
  });

  it("shows for a problem until it is closed, per machine and issue", () => {
    const store = memoryStorage();
    expect(assistantAlertShown(summary("offline"), store)).toBe(true);
    dismissAlert(store, alertKey(summary("offline").worst));
    expect(isAlertDismissed(store, "a:offline")).toBe(true);
    expect(assistantAlertShown(summary("offline"), store)).toBe(false);
    // A different problem alerts again.
    expect(assistantAlertShown(summary("network_quality"), store)).toBe(true);
  });

  it("forgets a dismissal once the problem is gone, so it can alert again", () => {
    const store = memoryStorage();
    dismissAlert(store, "a:offline");
    pruneDismissed(store, null);
    expect(store.getItem(BUBBLE_DISMISS_KEY)).toBe("[]");
    expect(assistantAlertShown(summary("offline"), store)).toBe(true);
  });

  it("never alerts without a problem or when the server says not to", () => {
    const store = memoryStorage();
    expect(assistantAlertShown(summary(null), store)).toBe(false);
    expect(assistantAlertShown({ ...summary("offline"), assistant: { alert: false, code: "offline", host_id: "a", bubble: "", prompt: "", can_fix: false } }, store)).toBe(false);
  });

  it("hands the chat its question once, typed in and not sent", () => {
    setAiPrefill("  My machine   tower shows: offline. ");
    expect(takeAiPrefill()).toBe("My machine tower shows: offline.");
    expect(takeAiPrefill()).toBeNull();
  });
});

describe("the sidebar widget", () => {
  const base: HostSummary = {
    machines: 2,
    machines_ready: 1,
    machines_online: 2,
    gpus: 2,
    gpus_online: 2,
    gpus_ready: 1,
    gpus_renting: 0,
    problems: 1,
    dot: "red",
    worst: { host_id: "laptop", name: "laptop", code: "network_quality", title: "", short: "Internet too slow", fix_on: "machine", who: "you" },
    assistant: null,
  };
  it("names the problem in its tooltip and links to that machine", () => {
    const t = (key: string, vars?: Record<string, string | number>) => `${key}:${vars?.n}/${vars?.total}`;
    expect(widgetLabel(base, t)).toBe("dash.hostpanel.widget_online:2/2 · laptop: Internet too slow");
    expect(widgetHref(base)).toBe("/dashboard/hosting?host=laptop");
    expect(widgetHref({ ...base, worst: null, dot: "green" })).toBe("/dashboard/hosting");
  });
});

describe("the live log", () => {
  beforeEach(() => vi.useRealTimers());
  it("adds new lines in order without repeating one", () => {
    const line = (event_id: number) => ({
      event_id,
      host_id: "a",
      session_id: null,
      at: 1766170000 + event_id,
      source: "agent" as const,
      kind: "check.step",
      level: "info" as const,
      message: `line ${event_id}`,
      issue_code: null,
      data: {},
      issue: null,
    });
    const merged = mergeEvents([line(1), line(2)], [line(2), line(4), line(3)]);
    expect(merged.map((e) => e.event_id)).toEqual([1, 2, 3, 4]);
  });
});
