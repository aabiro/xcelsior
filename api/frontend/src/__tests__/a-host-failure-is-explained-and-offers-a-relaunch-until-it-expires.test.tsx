import React from "react";
import { describe, it, expect, vi, beforeEach } from "vitest";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import en from "@/lib/i18n/en";
import fr from "@/lib/i18n/fr";

const apiMocks = vi.hoisted(() => ({ relaunchInstance: vi.fn() }));
vi.mock("@/lib/api", () => apiMocks);
vi.mock("sonner", () => ({ toast: { success: vi.fn(), error: vi.fn() } }));

function interpolate(text: string, vars?: Record<string, string | number>) {
  return text.replace(/\{(\w+)\}/g, (_m, name) => String(vars?.[name] ?? `{${name}}`));
}
vi.mock("@/lib/locale", () => ({
  useLocale: () => ({
    t: (key: string, vars?: Record<string, string | number>) => interpolate((en as Record<string, string>)[key] ?? key, vars),
    locale: "en",
  }),
}));

import { HostFailureCard } from "@/components/instances/host-failure-card";
import type { Instance } from "@/lib/api";

function instance(relaunch: Record<string, unknown>, extra: Record<string, unknown> = {}): Instance {
  return {
    job_id: "job-failed",
    status: "failed",
    gpu_model: "RTX 4090",
    host_failure: {
      cause: "stopped_responding",
      credit_micros: 420_000,
      credit_withheld: null,
      credit_limit: 3,
      credit_window_days: 30,
      gpu_model: "RTX 4090",
      num_gpus: 1,
      relaunch: { state: "offered", automatic: false, expires_at: Date.now() / 1000 + 1800, job_id: null, ...relaunch },
      message: "",
      ...extra,
    },
  } as unknown as Instance;
}

describe("HostFailureCard", () => {
  beforeEach(() => vi.clearAllMocks());

  it("says why the run ended, that nothing after was billed, the credit, and relaunches on confirm", async () => {
    apiMocks.relaunchInstance.mockResolvedValue({ ok: true, job_id: "job-new", replayed: false });
    render(<HostFailureCard instance={instance({})} />);
    const card = screen.getByTestId("host-failure");
    expect(card).toHaveTextContent("stopped responding");
    expect(card).toHaveTextContent("You were not billed for any time after the machine stopped running it.");
    expect(card).toHaveTextContent("A credit of $0.42 was added to your balance for future usage.");
    expect(card).not.toHaveTextContent(/heartbeat/i);

    fireEvent.click(screen.getByRole("button", { name: "Relaunch on another RTX 4090" }));
    await waitFor(() => expect(apiMocks.relaunchInstance).toHaveBeenCalledWith("job-failed"));
    expect(await screen.findByRole("link", { name: /Open the new rental/ })).toHaveAttribute(
      "href",
      "/dashboard/instances/job-new",
    );
  });

  it("offers nothing once the hour has passed", () => {
    render(<HostFailureCard instance={instance({ expires_at: Date.now() / 1000 - 1 })} />);
    expect(screen.getByTestId("host-failure")).toHaveTextContent("has expired");
    expect(screen.queryByRole("button")).toBeNull();
  });

  it("links to the relaunch created at once for a renter who chose it at launch", () => {
    render(<HostFailureCard instance={instance({ state: "started", automatic: true, job_id: "job-auto" })} />);
    expect(screen.getByTestId("host-failure")).toHaveTextContent("As you chose at launch");
    expect(screen.getByRole("link", { name: /Open the new rental/ })).toHaveAttribute("href", "/dashboard/instances/job-auto");
  });

  it("says no credit was added when the account reached its limit", () => {
    render(<HostFailureCard instance={instance({}, { credit_micros: 0, credit_withheld: "limit_reached" })} />);
    expect(screen.getByTestId("host-failure")).toHaveTextContent("at most 3 failure credits in 30 days");
  });

  it("never says heartbeat in either language", () => {
    for (const messages of [en, fr] as Record<string, string>[]) {
      for (const [key, text] of Object.entries(messages)) {
        if (key.startsWith("dash.instances.host_failure") || key.startsWith("dash.launch.restart_elsewhere")) {
          expect(text).not.toMatch(/heartbeat|pulsation/i);
        }
      }
    }
  });
});
