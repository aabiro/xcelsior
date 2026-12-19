import { PostHog } from "posthog-node";

let posthogClient: PostHog | null = null;

let warned = false;

export function getPostHogClient(): PostHog | null {
  const token = process.env.NEXT_PUBLIC_POSTHOG_PROJECT_TOKEN?.trim();
  const host = process.env.NEXT_PUBLIC_POSTHOG_HOST?.trim();
  if (!token || !host) {
    if (!warned && process.env.NODE_ENV !== "production") {
      const key = !token ? "NEXT_PUBLIC_POSTHOG_PROJECT_TOKEN" : "NEXT_PUBLIC_POSTHOG_HOST";
      console.warn(
        `${key} variable required by PostHog is missing or un-configured, this causes events to be silently missed. This error stops appearing once ${key} is configured`,
      );
      warned = true;
    }
    return null;
  }
  if (!posthogClient) {
    posthogClient = new PostHog(token, {
      host,
      requestTimeout: 2000,
      fetchRetryCount: 0,
      enableExceptionAutocapture: process.env.NEXT_RUNTIME === "nodejs",
      flushAt: 1,
      flushInterval: 0,
    });
  }
  return posthogClient;
}
