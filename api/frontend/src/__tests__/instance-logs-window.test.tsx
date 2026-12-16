/**
 * The Logs window keeps what the web terminal showed after the console is
 * gone, and a stopped instance says why it stopped.
 */
import { fireEvent, render, screen } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { appendTranscript, flushTranscript, readTranscript, stripAnsi } from "@/lib/terminal-transcript";
import { stopReasonKey } from "@/lib/instance-stop-reason";
import { InstanceLogsDialog } from "@/components/instances/instance-logs-dialog";
import { LocaleProvider } from "@/lib/locale";
import en from "@/lib/i18n/en";

vi.mock("@/components/ui/log-viewer", () => ({ LogViewer: () => <div>instance log</div> }));
vi.mock("next/navigation", () => ({
  useParams: () => ({}),
  usePathname: () => "/dashboard/instances/job-9",
  useRouter: () => ({ push: vi.fn(), replace: vi.fn() }),
  useSearchParams: () => new URLSearchParams(),
}));

describe("terminal transcript", () => {
  beforeEach(() => localStorage.clear());

  it("keeps the session as plain text, per instance, across a disconnect", () => {
    appendTranscript("job-1", new TextEncoder().encode("\x1b[32mroot@box\x1b[0m:~# nvidia-smi -L\r\nGPU 0: RTX 2060\r\n"));
    appendTranscript("job-2", "other");
    flushTranscript("job-1");
    expect(readTranscript("job-1")).toBe("root@box:~# nvidia-smi -L\nGPU 0: RTX 2060\n");
    expect(localStorage.getItem("xcelsior-terminal-transcript:job-1")).toContain("GPU 0: RTX 2060");
    expect(readTranscript("job-1")).not.toContain("other");
  });

  it("removes title and cursor escapes", () => {
    expect(stripAnsi("\x1b]0;root@box\x07\x1b[2J\x1b[Hok")).toBe("ok");
  });
});

describe("stopReasonKey", () => {
  it.each([
    [{ status: "stopped", stop_reason: "spend_cap", stopped_at: Date.UTC(2026, 11, 8, 4, 58) / 1000 }, "dash.instances.stopped_because.spend_cap", "04:58 UTC"],
    [{ status: "failed", error_message: "image pull failed" }, "dash.instances.stopped_because.error", ""],
    [{ status: "failed", failure_reason: "Image pull failed (exit 1)" }, "dash.instances.stopped_because.error", ""],
    // An instance that never started said "ended without a recorded reason".
    [{ status: "failed" }, "dash.instances.stopped_because.failed", ""],
    [{ status: "stopped" }, "dash.instances.stopped_because.unknown", ""],
    [{ status: "stopped", stop_reason: "billing_suspended" }, "dash.instances.stopped_because.billing_suspended", ""],
    [{ status: "stopped", stop_reason: "host_lost" }, "dash.instances.stopped_because.host_lost", ""],
  ])("%o", (instance, key, time) => {
    expect(stopReasonKey(instance)).toMatchObject({ key, time });
  });

  it("names what ended the run, and never says a host or another customer took its GPU back", () => {
    const reasons = Object.entries(en as Record<string, string>).filter(([key]) => key.startsWith("dash.instances.stopped_because."));
    expect(reasons.map(([key]) => key)).toContain("dash.instances.stopped_because.host_lost");
    expect((en as Record<string, string>)["dash.instances.stopped_because.host_lost"]).toMatch(/host machine failed or went offline/);
    for (const [, text] of reasons) {
      expect(text).not.toMatch(/took it back|taken back|reclaimed|preempt|interruptible|spot/i);
    }
  });

  it("says nothing while it runs", () => {
    expect(stopReasonKey({ status: "running" })).toBeNull();
  });
});

describe("InstanceLogsDialog", () => {
  beforeEach(() => localStorage.clear());

  it("shows the kept terminal session, with copy and download", () => {
    appendTranscript("job-9", "root@box:~# echo hi\nhi\n");
    flushTranscript("job-9");
    render(<LocaleProvider><InstanceLogsDialog jobId="job-9" open onClose={() => {}} live={false} /></LocaleProvider>);
    expect(screen.getByText("instance log")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("tab", { name: "Terminal session" }));
    expect(screen.getByTestId("terminal-transcript")).toHaveTextContent("root@box:~# echo hi");
    expect(screen.getByRole("button", { name: /Copy/ })).toBeEnabled();
    expect(screen.getByRole("button", { name: /Download/ })).toBeEnabled();
  });

  it("says how to fill it when there is no session yet", () => {
    render(<LocaleProvider><InstanceLogsDialog jobId="job-empty" open onClose={() => {}} live={false} /></LocaleProvider>);
    fireEvent.click(screen.getByRole("tab", { name: "Terminal session" }));
    expect(screen.getByTestId("terminal-transcript")).toHaveTextContent("open the web terminal");
    expect(screen.getByRole("button", { name: /Copy/ })).toBeDisabled();
  });
});
