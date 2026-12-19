import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

// The browser's PostHog helpers: identification, the headers that let the API
// join a visitor's session, and the reset at sign-out all follow the cookie
// banner's choice, and the API is never told an account the browser did not
// identify.

const ph = vi.hoisted(() => ({
  __loaded: true,
  identify: vi.fn(),
  reset: vi.fn(),
  capture: vi.fn(),
  captureException: vi.fn(),
  get_explicit_consent_status: vi.fn((): "granted" | "denied" | "pending" => "granted"),
  get_property: vi.fn((_name: string): string | undefined => undefined),
  get_distinct_id: vi.fn(() => "usr_7f3a9c21"),
  get_session_id: vi.fn(() => "0193f0c4-5a1b-7c2d-8e3f-405162738495"),
  opt_in_capturing: vi.fn(),
  opt_out_capturing: vi.fn(),
}));

vi.mock("posthog-js", () => ({ default: ph }));

function clearCookies() {
  for (const part of document.cookie.split(";")) {
    const name = part.split("=")[0]?.trim();
    if (name) document.cookie = `${name}=; Max-Age=0; Path=/`;
  }
}

async function client() {
  vi.resetModules();
  vi.stubEnv("NEXT_PUBLIC_POSTHOG_PROJECT_TOKEN", "phc_test_project_token");
  const consent = await import("@/lib/cookie-consent");
  const helpers = await import("@/lib/posthog-client");
  return { ...consent, ...helpers };
}

describe("the PostHog helpers follow the cookie choice", () => {
  beforeEach(() => {
    clearCookies();
    window.localStorage.clear();
    ph.__loaded = true;
    ph.get_explicit_consent_status.mockReturnValue("granted");
    ph.get_property.mockReturnValue(undefined);
  });

  afterEach(() => {
    vi.clearAllMocks();
    vi.unstubAllEnvs();
  });

  it("sends the API the visitor's session only for the account it identified", async () => {
    const { phRequestHeaders, setMarketingConsent } = await client();
    setMarketingConsent(true);
    ph.get_property.mockReturnValue("usr_7f3a9c21");
    expect(phRequestHeaders()).toEqual({
      "X-POSTHOG-DISTINCT-ID": "usr_7f3a9c21",
      "X-POSTHOG-SESSION-ID": "0193f0c4-5a1b-7c2d-8e3f-405162738495",
    });

    // Not identified, or identified as someone the distinct id is not.
    ph.get_property.mockReturnValue(undefined);
    expect(phRequestHeaders()).toEqual({});
    ph.get_property.mockReturnValue("usr_someone_else");
    expect(phRequestHeaders()).toEqual({});
  });

  it("sends nothing without consent, or before PostHog has loaded", async () => {
    const { phRequestHeaders, setMarketingConsent } = await client();
    ph.get_property.mockReturnValue("usr_7f3a9c21");
    setMarketingConsent(false);
    expect(phRequestHeaders()).toEqual({});

    setMarketingConsent(true);
    ph.get_explicit_consent_status.mockReturnValue("pending");
    expect(phRequestHeaders()).toEqual({});

    ph.get_explicit_consent_status.mockReturnValue("granted");
    ph.__loaded = false;
    expect(phRequestHeaders()).toEqual({});
  });

  it("identifies only with consent, and resets first when another account was identified", async () => {
    const { phIdentify, setMarketingConsent } = await client();
    setMarketingConsent(false);
    phIdentify("usr_7f3a9c21", { role: "renter" });
    expect(ph.identify).not.toHaveBeenCalled();

    setMarketingConsent(true);
    ph.get_property.mockReturnValue("usr_someone_else");
    phIdentify("usr_7f3a9c21", { role: "renter" });
    expect(ph.reset).toHaveBeenCalledTimes(1);
    expect(ph.identify).toHaveBeenCalledWith("usr_7f3a9c21", { role: "renter" });

    ph.reset.mockClear();
    ph.get_property.mockReturnValue("usr_7f3a9c21");
    phIdentify("usr_7f3a9c21");
    expect(ph.reset).not.toHaveBeenCalled();
  });

  it("records a sign-out before the reset, and resets nothing never identified", async () => {
    const { phReset, setMarketingConsent } = await client();
    setMarketingConsent(true);
    phReset("logout");
    expect(ph.capture).not.toHaveBeenCalled();
    expect(ph.reset).not.toHaveBeenCalled();

    ph.get_property.mockReturnValue("usr_7f3a9c21");
    phReset("idle");
    expect(ph.capture).toHaveBeenCalledWith("user_logged_out", { reason: "idle" });
    expect(ph.reset).toHaveBeenCalledTimes(1);
    expect(ph.capture.mock.invocationCallOrder[0]).toBeLessThan(
      ph.reset.mock.invocationCallOrder[0],
    );

    // A reset with no reason (the session probe found nobody) records nothing.
    ph.capture.mockClear();
    phReset();
    expect(ph.capture).not.toHaveBeenCalled();
    expect(ph.reset).toHaveBeenCalledTimes(2);
  });

  it("forgets the identified account when the visitor withdraws consent", async () => {
    const { setMarketingConsent } = await client();
    const { applyAnalyticsConsent } = await import("@/components/analytics/AnalyticsConsent");
    ph.get_property.mockReturnValue("usr_7f3a9c21");
    setMarketingConsent(false);
    applyAnalyticsConsent();
    expect(ph.reset).toHaveBeenCalledTimes(1);
    expect(ph.opt_out_capturing).toHaveBeenCalledTimes(1);
    expect(ph.reset.mock.invocationCallOrder[0]).toBeLessThan(
      ph.opt_out_capturing.mock.invocationCallOrder[0],
    );
    // Withdrawn consent records no sign-out event about the visitor.
    expect(ph.capture).not.toHaveBeenCalled();
  });

  it("never lets a PostHog failure reach the page", async () => {
    const { phCapture, phCaptureException, phIdentify, setMarketingConsent } = await client();
    setMarketingConsent(true);
    const warn = vi.spyOn(console, "warn").mockImplementation(() => {});
    ph.capture.mockImplementationOnce(() => {
      throw new Error("blocked");
    });
    ph.captureException.mockImplementationOnce(() => {
      throw new Error("blocked");
    });
    ph.identify.mockImplementationOnce(() => {
      throw new Error("blocked");
    });
    expect(() => phCapture("pricing_page_viewed")).not.toThrow();
    expect(() => phCaptureException(new Error("page"))).not.toThrow();
    expect(() => phIdentify("usr_7f3a9c21")).not.toThrow();
    expect(warn).toHaveBeenCalledTimes(3);
    warn.mockRestore();
  });
});
