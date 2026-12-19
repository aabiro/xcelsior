import posthog from "posthog-js";
import { hasMarketingConsent } from "./cookie-consent";

/** True when the client bundle was built with a PostHog project token. */
export const posthogEnabled = Boolean(
  process.env.NEXT_PUBLIC_POSTHOG_PROJECT_TOKEN?.trim(),
);

function ready(): boolean {
  return posthogEnabled && typeof window !== "undefined" && posthog.__loaded;
}

export function phRequestHeaders(): Record<string, string> {
  if (!ready()) return {};
  try {
    if (!hasMarketingConsent() || posthog.get_explicit_consent_status() !== "granted") return {};
    const userId = posthog.get_property("$user_id");
    const sessionId = posthog.get_session_id();
    if (!userId || !sessionId || userId !== posthog.get_distinct_id()) return {};
    return {
      "X-POSTHOG-DISTINCT-ID": userId,
      "X-POSTHOG-SESSION-ID": sessionId,
    };
  } catch {
    return {};
  }
}

export function phIdentify(
  distinctId: string,
  properties?: Record<string, unknown>,
): void {
  if (!ready() || !distinctId) return;
  try {
    if (!hasMarketingConsent() || posthog.get_explicit_consent_status() !== "granted") return;
    const previous = posthog.get_property("$user_id");
    if (previous && previous !== distinctId) posthog.reset();
    posthog.identify(distinctId, properties);
  } catch {
    console.warn("PostHog could not identify the signed-in account");
  }
}

export function phReset(reason?: "logout" | "idle"): void {
  if (!ready()) return;
  try {
    if (!posthog.get_property("$user_id")) return;
    if (reason && hasMarketingConsent()) phCapture("user_logged_out", { reason });
    posthog.reset();
  } catch {
    console.warn("PostHog could not reset the signed-in account");
  }
}

export function phCapture(event: string, properties?: Record<string, unknown>): void {
  if (!ready()) return;
  try {
    posthog.capture(event, properties);
  } catch {
    console.warn("PostHog could not capture an event");
  }
}

export function phCaptureException(error: Error, properties?: Record<string, unknown>): void {
  if (!ready()) return;
  try {
    posthog.captureException(error, properties);
  } catch {
    console.warn("PostHog could not capture an exception");
  }
}
