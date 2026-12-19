import posthog from "posthog-js";

const posthogToken = process.env.NEXT_PUBLIC_POSTHOG_PROJECT_TOKEN?.trim();
if (posthogToken) {
  posthog.init(posthogToken, {
    api_host: "/ingest",
    ui_host: "https://us.posthog.com",
    defaults: "2026-05-30",
    capture_pageview: "history_change",
    capture_pageleave: true,
    capture_exceptions: true,
    // Email verification, password reset and OAuth links may carry credentials.
    mask_personal_data_properties: true,
    mask_all_text: true,
    mask_all_element_attributes: true,
    before_send(event) {
      if (!event) return null;
      for (const props of [event.properties, event.$set, event.$set_once]) {
        if (!props) continue;
        for (const key of ["$current_url", "$referrer", "$initial_current_url", "$initial_referrer"]) {
          const url = props[key];
          if (typeof url === "string") props[key] = url.split(/[?#]/, 1)[0];
        }
      }
      return event;
    },
    // Nothing that identifies a visitor is stored until they accept cookies;
    // until then (and after Decline) events are counted cookieless.
    opt_out_capturing_by_default: true,
    cookieless_mode: "on_reject",
    debug: process.env.NODE_ENV === "development",
  });
} else if (process.env.NODE_ENV === "development") {
  console.error(
    "NEXT_PUBLIC_POSTHOG_PROJECT_TOKEN variable required by PostHog is missing or un-configured, this causes events to be silently missed. This error stops appearing once NEXT_PUBLIC_POSTHOG_PROJECT_TOKEN is configured",
  );
}
