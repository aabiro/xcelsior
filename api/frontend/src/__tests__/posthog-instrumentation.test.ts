import { afterEach, describe, expect, it, vi } from "vitest";

const { init } = vi.hoisted(() => ({ init: vi.fn() }));

vi.mock("posthog-js", () => ({
  default: { init },
}));

describe("PostHog browser instrumentation", () => {
  afterEach(() => {
    init.mockReset();
    vi.unstubAllEnvs();
    vi.resetModules();
  });

  it("captures initial and client-side pageviews plus pageleaves", async () => {
    vi.stubEnv("NEXT_PUBLIC_POSTHOG_PROJECT_TOKEN", "phc_test_project_token");
    vi.stubEnv("NODE_ENV", "production");

    await import("../../instrumentation-client");

    expect(init).toHaveBeenCalledWith(
      "phc_test_project_token",
      expect.objectContaining({
        api_host: "/ingest",
        defaults: "2026-05-30",
        capture_pageview: "history_change",
        capture_pageleave: true,
      }),
    );
  });

  it("stays cookieless until the visitor accepts cookies", async () => {
    vi.stubEnv("NEXT_PUBLIC_POSTHOG_PROJECT_TOKEN", "phc_test_project_token");

    await import("../../instrumentation-client");

    expect(init).toHaveBeenCalledWith(
      "phc_test_project_token",
      expect.objectContaining({ opt_out_capturing_by_default: true, cookieless_mode: "on_reject" }),
    );
  });

  it("masks page text and strips the query and fragment from every URL it sends", async () => {
    // Email verification, password reset and OAuth links carry credentials there.
    vi.stubEnv("NEXT_PUBLIC_POSTHOG_PROJECT_TOKEN", "phc_test_project_token");

    await import("../../instrumentation-client");

    const options = init.mock.calls[0][1];
    expect(options).toEqual(
      expect.objectContaining({
        mask_personal_data_properties: true,
        mask_all_text: true,
        mask_all_element_attributes: true,
      }),
    );
    const sent = options.before_send({
      event: "$pageview",
      properties: {
        $current_url: "https://xcelsior.ca/verify-email?token=secret#done",
        $referrer: "https://xcelsior.ca/reset-password#code=secret",
        plan: "standard",
      },
      $set: { $current_url: "https://xcelsior.ca/oauth/callback?code=secret" },
      $set_once: { $initial_current_url: "https://xcelsior.ca/?ref=x", $initial_referrer: "$direct" },
    });
    expect(sent.properties).toEqual({
      $current_url: "https://xcelsior.ca/verify-email",
      $referrer: "https://xcelsior.ca/reset-password",
      plan: "standard",
    });
    expect(sent.$set.$current_url).toBe("https://xcelsior.ca/oauth/callback");
    expect(sent.$set_once).toEqual({
      $initial_current_url: "https://xcelsior.ca/",
      $initial_referrer: "$direct",
    });
    expect(JSON.stringify(sent)).not.toContain("secret");
    expect(options.before_send(null)).toBeNull();
  });

  it("does not initialize without a project token", async () => {
    vi.stubEnv("NEXT_PUBLIC_POSTHOG_PROJECT_TOKEN", "");

    await import("../../instrumentation-client");

    expect(init).not.toHaveBeenCalled();
  });
});
