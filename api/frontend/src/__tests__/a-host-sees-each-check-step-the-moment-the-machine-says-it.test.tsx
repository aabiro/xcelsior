import { afterEach, describe, expect, it, vi, beforeEach } from "vitest";
import { act, fireEvent, render, screen } from "@testing-library/react";

// The host panel, live (owner, 2026-12-19): the page hears a machine's new log
// lines the moment they are saved, shows the check stage by stage, celebrates
// a machine's first time live once, and Xcel's chimes can be turned off.
// The lines below have the shapes worker 2.6.5 and the server write
// (workers/worker_agent.py run_verification_cycle, api/routes/verification.py).

vi.mock("@/lib/locale", () => ({
  useLocale: () => ({
    t: (key: string, vars?: Record<string, string | number>) => (vars ? `${key} ${JSON.stringify(vars)}` : key),
    displayLocale: "en",
    locale: "en",
  }),
}));

// The panel's log is a stub that hands the panel the lines a test gives it.
const logLines: { events: unknown[] } = { events: [] };
vi.mock("@/components/host-panel/host-log", async (importOriginal) => {
  const real = await importOriginal<typeof import("@/components/host-panel/host-log")>();
  const React = await import("react");
  return {
    ...real,
    HostLog: ({ onEvents }: { onEvents?: (events: unknown[]) => void }) => {
      React.useEffect(() => onEvents?.(logLines.events), [onEvents]);
      return null;
    },
  };
});

import {
  changesPanel,
  checkProgress,
  checkQueued,
  markCelebrated,
  readHostPush,
  showCheckProgress,
  stageFraction,
  wasCelebrated,
  CHECK_RESULT_SHOWN_SEC,
  type HostEvent,
} from "@/lib/host-panel";
import { pollDelay } from "@/components/host-panel/host-log";
import { throttle } from "@/components/host-panel/use-host-push";
import { CheckProgressCard } from "@/components/host-panel/check-progress";
import { AiHelpTopic } from "@/components/ai/ai-help-topic";
import { IssueCard } from "@/components/host-panel/issue-card";
import { MachinePanel } from "@/components/host-panel/machine-panel";
import type { HostIssue, HostLayer, HostView } from "@/lib/host-panel";
import { playXcelSound, previewXcelSound, resetXcelSoundsForTests, setSoundsEnabled, soundsEnabled, SOUNDS_KEY } from "@/lib/xcel-sound";

let nextId = 1;
function line(kind: string, at: number, data: Record<string, unknown> = {}, over: Partial<HostEvent> = {}): HostEvent {
  return {
    event_id: nextId++,
    host_id: "rig-1",
    session_id: null,
    at,
    source: kind.startsWith("verification") ? "server" : "agent",
    kind,
    level: "info",
    message: kind,
    issue_code: null,
    data,
    issue: null,
    ...over,
  };
}

const T0 = 1_766_000_000;

describe("the push", () => {
  it("reads only well-formed announcements, with no words in them", () => {
    expect(readHostPush({ host_id: "rig-1", event_id: 9, kinds: ["check.started", 3], level: "warn" })).toEqual({
      host_id: "rig-1",
      session_id: null,
      event_id: 9,
      kinds: ["check.started"],
      level: "warn",
      issue_code: null,
    });
    expect(readHostPush({ event_id: 9 })).toBeNull();
  });

  it("reads the panel again for a check, a refused key, a lost GPU and any warning", () => {
    for (const kind of ["check.started", "check.deferred", "credentials.refused", "agent.gpu_lost", "verification.result"]) {
      expect(changesPanel({ kinds: [kind] })).toBe(true);
    }
    expect(changesPanel({ kinds: ["check.step"], level: "info" })).toBe(false);
    expect(changesPanel({ kinds: ["check.step"], level: "warn" })).toBe(true);
  });

  it("reads the log slowly while the live connection carries the news", () => {
    expect(pollDelay(true, false)).toBe(3_000);
    expect(pollDelay(false, false)).toBe(15_000);
    expect(pollDelay(true, true)).toBe(20_000);
    expect(pollDelay(false, true)).toBe(60_000);
  });

  it("turns a burst of announcements into one read now and one at the end", () => {
    vi.useFakeTimers();
    try {
      const fn = vi.fn();
      const t = throttle(fn, 1_500);
      t.call();
      t.call();
      t.call();
      expect(fn).toHaveBeenCalledTimes(1);
      vi.advanceTimersByTime(1_500);
      expect(fn).toHaveBeenCalledTimes(2);
      t.call();
      t.cancel();
      vi.advanceTimersByTime(5_000);
      expect(fn).toHaveBeenCalledTimes(2);
    } finally {
      vi.useRealTimers();
    }
  });
});

describe("a check, stage by stage", () => {
  it("moves from the GPU to the internet to the result as the lines arrive", () => {
    const started = line("check.started", T0, { scope: "full", stage: "gpu", seconds: 60 });
    let p = checkProgress([started])!;
    expect(p.stages.map((s) => [s.key, s.state])).toEqual([
      ["gpu", "active"],
      ["network", "todo"],
      ["result", "todo"],
    ]);
    expect(stageFraction(p, T0 + 40)).toBeCloseTo(0.5, 2);

    const gpuDone = line("check.stage", T0 + 85, { stage: "network", gpus_tested: 1, gpus_failed: 0, gpus_waiting: 0 });
    p = checkProgress([started, gpuDone])!;
    expect(p.stages.map((s) => s.state)).toEqual(["done", "active", "todo"]);

    const result = line("verification.result", T0 + 120, { state: "verified", failed: [], score: 100 });
    p = checkProgress([started, gpuDone, result])!;
    expect(p.outcome).toBe("verified");
    expect(p.stages.map((s) => s.state)).toEqual(["done", "done", "done"]);
    expect(stageFraction(p, T0 + 121)).toBeNull();
  });

  it("counts down to the next measurement when the internet test fell short", () => {
    const events = [
      line("check.started", T0, { scope: "full", stage: "gpu", seconds: 60 }),
      line("check.stage", T0 + 85, { stage: "network", gpus_tested: 1, gpus_failed: 0 }),
      line("verification.retry", T0 + 110, { check: "network_quality", after_sec: 60, attempt: 1, of: 3 }),
      line("check.network_retry", T0 + 111, { attempt: 1, of: 3, after_sec: 60 }),
    ];
    const p = checkProgress(events)!;
    expect(p.retry).toEqual({ attempt: 1, of: 3, afterSec: 60, at: T0 + 111 });
    render(<CheckProgressCard progress={p} queued={false} />);
    expect(screen.getByTestId("check-progress").dataset.outcome).toBe("running");
    expect(screen.getByText(/progress_net_retry/)).toBeTruthy();
  });

  it("fails the internet stage when the server names it, and points at the fix", () => {
    const p = checkProgress([
      line("check.started", T0, { scope: "network", stage: "network" }),
      line("verification.result", T0 + 40, { state: "deverified", failed: ["network_ping_missing"] }, { issue_code: "network_ping_missing" }),
    ])!;
    expect(p.scope).toBe("network");
    expect(p.stages.map((s) => [s.key, s.state])).toEqual([
      ["network", "failed"],
      ["result", "failed"],
    ]);
    expect(p.issueCode).toBe("network_ping_missing");
  });

  it("stops when the worker says the GPUs are busy or the check waits for a rental", () => {
    const busy = checkProgress([
      line("check.started", T0, { scope: "full", stage: "gpu", seconds: 60 }),
      line("check.finished", T0 + 5, { state: "waiting" }, { issue_code: "gpus_busy", level: "warn" }),
    ])!;
    expect(busy.outcome).toBe("stopped");
    expect(busy.stages[0].state).toBe("failed");
    expect(busy.issueCode).toBe("gpus_busy");
  });

  it("is queued between the owner's request and the worker starting it", () => {
    const earlier = [line("check.started", T0, {}), line("verification.result", T0 + 90, { state: "verified" })];
    expect(checkQueued(earlier)).toBe(false);
    expect(checkQueued([...earlier, line("check.requested", T0 + 200, { by: "owner" })])).toBe(true);
    expect(checkQueued([...earlier, line("check.requested", T0 + 200), line("check.started", T0 + 230)])).toBe(false);
    expect(checkQueued([...earlier, line("check.requested", T0 + 200), line("check.deferred", T0 + 205)])).toBe(false);
  });

  it("stays on the panel while it runs and for a few minutes after it ends", () => {
    const p = checkProgress([line("check.started", T0, {}), line("verification.result", T0 + 90, { state: "verified" })])!;
    expect(showCheckProgress(p, false, T0 + 90 + CHECK_RESULT_SHOWN_SEC - 1)).toBe(true);
    expect(showCheckProgress(p, false, T0 + 90 + CHECK_RESULT_SHOWN_SEC + 1)).toBe(false);
    expect(showCheckProgress(null, true, T0)).toBe(true);
    expect(showCheckProgress(null, false, T0)).toBe(false);
    // A check that started an hour ago and never said more is not drawn as running.
    expect(showCheckProgress(checkProgress([line("check.started", T0, {})]), false, T0 + 3600)).toBe(false);
  });

  it("has nothing to show before any check started", () => {
    expect(checkProgress([line("agent.started", T0)])).toBeNull();
  });
});

describe("going live", () => {
  it("is celebrated once per machine on this device", () => {
    const store = new Map<string, string>();
    const storage = { getItem: (k: string) => store.get(k) ?? null, setItem: (k: string, v: string) => void store.set(k, v) };
    expect(wasCelebrated(storage, "rig-1")).toBe(false);
    markCelebrated(storage, "rig-1");
    markCelebrated(storage, "rig-1");
    expect(wasCelebrated(storage, "rig-1")).toBe(true);
    expect(wasCelebrated(storage, "rig-2")).toBe(false);
    expect(JSON.parse(store.get("xcelsior-host-live-celebrated")!)).toEqual(["rig-1"]);
    store.set("xcelsior-host-live-celebrated", "{not json");
    expect(wasCelebrated(storage, "rig-1")).toBe(false);
  });
});

describe("Xcel AI's help topic", () => {
  it("says what it was opened for, then shrinks to a pill once the question is sent", () => {
    const onDismiss = vi.fn();
    const { rerender } = render(<AiHelpTopic topic="GPU offline" sent={false} onDismiss={onDismiss} />);
    expect(screen.getByText(/^ai\.help_topic \{/).textContent).toContain("GPU offline");
    expect(screen.getByText("ai.help_topic_desc")).toBeTruthy();
    rerender(<AiHelpTopic topic="GPU offline" sent onDismiss={onDismiss} />);
    expect(screen.getByTestId("ai-help-topic").dataset.sent).toBe("true");
    expect(screen.queryByText("ai.help_topic_desc")).toBeNull();
    fireEvent.click(screen.getByLabelText("ai.help_topic_dismiss"));
    expect(onDismiss).toHaveBeenCalled();
  });
});

describe("Xcel's chimes", () => {
  class FakeParam {
    value = 0;
    setValueAtTime() {}
    exponentialRampToValueAtTime() {}
  }
  class FakeNode {
    connect() {}
    disconnect() {}
  }
  const started: number[] = [];
  class FakeAudioContext {
    state: AudioContextState = "suspended";
    currentTime = 0;
    destination = new FakeNode();
    resume() {
      this.state = "running";
      return Promise.resolve();
    }
    createGain() {
      return Object.assign(new FakeNode(), { gain: new FakeParam() });
    }
    createDelay() {
      return Object.assign(new FakeNode(), { delayTime: new FakeParam() });
    }
    createBiquadFilter() {
      return Object.assign(new FakeNode(), { type: "lowpass", frequency: new FakeParam() });
    }
    createOscillator() {
      return Object.assign(new FakeNode(), {
        type: "sine",
        frequency: new FakeParam(),
        start: (at: number) => started.push(at),
        stop() {},
      });
    }
  }

  beforeEach(() => {
    started.length = 0;
    resetXcelSoundsForTests();
    localStorage.removeItem(SOUNDS_KEY);
    (window as unknown as { AudioContext: unknown }).AudioContext = FakeAudioContext;
  });
  afterEach(() => {
    delete (window as unknown as { AudioContext?: unknown }).AudioContext;
  });

  it("stays silent until the page has been clicked, then plays", async () => {
    expect(playXcelSound("notify", { now: 0 })).toBe(false);
    await act(async () => {
      expect(await previewXcelSound("notify")).toBe(true);
    });
    // Two notes, three partials each.
    expect(started).toHaveLength(6);
    expect(playXcelSound("alert", { now: 1e12 })).toBe(true);
  });

  it("never plays two sounds on top of each other, nor the same one twice in a row", async () => {
    await previewXcelSound("notify");
    const t = 1e12;
    expect(playXcelSound("alert", { now: t })).toBe(true);
    expect(playXcelSound("success", { now: t + 1_000 })).toBe(false);
    expect(playXcelSound("success", { now: t + 3_000 })).toBe(true);
    expect(playXcelSound("success", { now: t + 6_000 })).toBe(false);
    expect(playXcelSound("success", { now: t + 12_000 })).toBe(true);
  });

  it("is off on this device once turned off, and says so to every open page", () => {
    const heard = vi.fn();
    window.addEventListener("xcelsior-sounds-change", heard);
    setSoundsEnabled(false);
    expect(soundsEnabled()).toBe(false);
    expect(playXcelSound("notify", { now: 1e9 })).toBe(false);
    setSoundsEnabled(true);
    expect(soundsEnabled()).toBe(true);
    expect(heard).toHaveBeenCalledTimes(2);
    window.removeEventListener("xcelsior-sounds-change", heard);
  });
});

describe("the machine's panel says each thing once, and truly", () => {
  const NOW = Math.floor(Date.now() / 1000);
  function issue(over: Partial<HostIssue> = {}): HostIssue {
    return {
      code: "network_quality",
      layer: "network_quality",
      who: "you",
      who_label: "You",
      fix_on: "machine",
      action: "check_again",
      action_label: "Check again now",
      severity: "blocking",
      title: "Your internet connection was too slow",
      short: "Internet too slow",
      plain: "The network test could not move data fast enough.",
      steps: ["Plug the machine into the router with a cable."],
      commands: [],
      facts: [{ key: "measured", label: "Measured", value: "1.2 Mbps with 10% packet loss and 14 ms jitter" }],
      docs_url: "https://xcelsior.ca/faq#issue-network-quality",
      support_email: "support@xcelsior.ca",
      ...over,
    };
  }
  const CODES = ["gpu_identity", "cuda_readiness", "pcie_bandwidth", "thermal_stability", "network_quality", "allocatable_vram", "security_posture"];
  function layers(failed: string | null): HostLayer[] {
    return CODES.map((code) => ({
      code,
      name: `name:${code}`,
      purpose: `purpose:${code}`,
      status: code === failed ? "fail" : "pass",
      measured: `measured:${code}`,
      required: "",
      checked_at: NOW,
      issue: code === failed ? issue() : null,
    }));
  }
  function view(over: Partial<HostView> = {}): HostView {
    return {
      host_id: "rig-1",
      name: "rig",
      gpu_model: "RTX 2060",
      status: "active",
      version: 3,
      online: true,
      last_seen_at: NOW,
      admitted: true,
      paused: false,
      readiness: { state: "attention", label: "Needs attention", ready: false, dot: "red" },
      issues: [issue()],
      gpus: [],
      gpus_online: 1,
      gpus_renting: 0,
      network: null,
      agent: { version: "2.6.4", latest: "2.6.5", update_available: false, update_pending: false, last_update: null, update_command: "", install_command: "" },
      verification: { state: "deverified", freshness: "fresh", score: 80, last_check_at: NOW - 60, next_check_at: NOW + 120, checking: false, hold: null, layers: layers("network_quality") },
      failures: [],
      actions: {
        check_again: { allowed: true, reason: "", label: "Check again now", confirms_fix: false, left_this_hour: 6 },
        update_agent: { allowed: true, reason: "", label: "Update the worker", command: "" },
        pause: { allowed: true, paused: false, label: "" },
      },
      ...over,
    } as HostView;
  }
  const show = (v: HostView) => render(<MachinePanel view={v} busy={null} onAction={() => {}} />);
  beforeEach(() => {
    logLines.events = [];
  });

  it("lists a check's problem short at the top and opens its full fix in the shield", () => {
    const onShowFix = vi.fn();
    render(<IssueCard issue={issue()} compact onShowFix={onShowFix} />);
    expect(screen.queryByText("The network test could not move data fast enough.")).toBeNull();
    fireEvent.click(screen.getByTestId("show-fix"));
    expect(onShowFix).toHaveBeenCalledTimes(1);

    document.body.innerHTML = "";
    show(view());
    // The owner looks at another layer, then asks for the fix again: the failed layer opens.
    fireEvent.click(document.querySelector('[data-row="gpu_identity"]')!);
    expect(document.querySelector('[data-row="network_quality"]')!.getAttribute("aria-expanded")).toBe("false");
    fireEvent.click(screen.getAllByTestId("show-fix")[0]);
    expect(document.querySelector('[data-row="network_quality"]')!.getAttribute("aria-expanded")).toBe("true");
    expect(document.getElementById("hpx-fix-rig-1")).toBeTruthy();
  });

  it("says the worker is up to date only when the machine runs the latest one", () => {
    show(view());
    expect(screen.queryByText("dash.hostpanel.up_to_date")).toBeNull();
    document.body.innerHTML = "";
    show(view({ agent: { ...view().agent, version: "2.6.5" } }));
    expect(screen.getByText("dash.hostpanel.up_to_date")).toBeTruthy();
  });

  it("says the next check is coming when its time has passed, not that it was a minute ago", () => {
    show(view({ verification: { ...view().verification, next_check_at: NOW - 60 } }));
    expect(screen.getByText(/dash\.hostpanel\.next_check_due/)).toBeTruthy();
    expect(screen.queryByText(/dash\.hostpanel\.next_check \{/)).toBeNull();
  });

  it("names an offline machine's cause without the plain offline card, and shows no check beside it", () => {
    logLines.events = [line("check.started", NOW - 100, { scope: "full", stage: "gpu" }), line("verification.result", NOW - 30, { state: "verified" })];
    const lost = issue({ code: "gpu_lost", layer: null, title: "The worker cannot see the GPU", action: "restart_agent", action_label: "Restart the worker" });
    const offline = issue({ code: "offline", layer: null, title: "Your machine is offline", action: "restart_agent", action_label: "Restart the worker" });
    show(view({ online: false, issues: [lost, offline], verification: { ...view().verification, layers: layers(null) } }));
    expect(document.querySelector('[data-issue="gpu_lost"]')).toBeTruthy();
    expect(document.querySelector('[data-issue="offline"]')).toBeNull();
    expect(screen.queryByTestId("check-progress")).toBeNull();
  });

  it("still shows the offline card when nothing said why", () => {
    const offline = issue({ code: "offline", layer: null, title: "Your machine is offline" });
    show(view({ online: false, issues: [offline], verification: { ...view().verification, layers: layers(null) } }));
    expect(document.querySelector('[data-issue="offline"]')).toBeTruthy();
  });
});
