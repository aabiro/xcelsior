"use client";

import { useEffect, useState } from "react";
import { fetchOAuthProviders } from "@/lib/api";

export const OAUTH_PROVIDERS = ["github", "huggingface", "google", "facebook", "okta"] as const;
export type OAuthProvider = (typeof OAUTH_PROVIDERS)[number];

export type OAuthSignIn = {
  providers: readonly OAuthProvider[];
  ssoDomains: readonly string[];
};

/**
 * The sign-in providers the server has configured, in display order.
 *
 * Every known provider used to be shown, so one with no app behind it
 * (Facebook) answered each click with "OAuth provider is not configured".
 * Until the list loads, and if it cannot be loaded, all are shown, so the
 * sign-in options never disappear because of a network hiccup.
 */
export function useOAuthSignIn(): OAuthSignIn {
  const [configured, setConfigured] = useState<string[] | null>(null);
  const [ssoDomains, setSsoDomains] = useState<string[]>([]);
  useEffect(() => {
    let cancelled = false;
    fetchOAuthProviders()
      .then((body) => {
        if (cancelled) return;
        if (Array.isArray(body.providers)) setConfigured(body.providers);
        if (Array.isArray(body.sso_domains)) {
          setSsoDomains(body.sso_domains.map((domain) => domain.trim().toLowerCase()).filter(Boolean));
        }
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, []);
  return {
    providers: configured ? OAUTH_PROVIDERS.filter((p) => configured.includes(p)) : OAUTH_PROVIDERS,
    ssoDomains,
  };
}

export function useOAuthProviders(): readonly OAuthProvider[] {
  return useOAuthSignIn().providers;
}

/** True when this email's domain is one the server sends to SSO. */
export function emailUsesSso(value: string, domains: readonly string[]): boolean {
  const text = value.trim().toLowerCase();
  const at = text.lastIndexOf("@");
  if (at < 0) return false;
  return domains.includes(text.slice(at + 1));
}
