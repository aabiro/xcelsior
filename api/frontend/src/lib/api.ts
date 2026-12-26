/** API client, all requests use httpOnly cookie auth (credentials: include). */

import { metaRequestHeaders, newMetaEventId, trackBrowserEvent } from "./meta-events";
import { phRequestHeaders } from "./posthog-client";
import { CURRENCY } from "@/lib/currency";
import type {
  ConfigHistoryEntry,
  ConfigPreviewResponse,
  ConfigSavedResponse,
  PriceBookGpuType,
  PricingConfigState,
  SettingValues,
} from "@/lib/pricing-settings";

let _refreshing: Promise<boolean> | null = null;
const _BROWSER_OAUTH_STATE_KEY = "xcelsior.browser_oauth";
const _BROWSER_OAUTH_CLIENT_ID = "xcelsior-web";
const _BROWSER_OAUTH_SCOPE = "profile email offline_access";
const _BROWSER_OAUTH_MAX_AGE_MS = 10 * 60 * 1000;
const _EVENT_STREAM_PROBE_TTL_MS = 30_000;
const _EVENT_STREAM_PROBE_TIMEOUT_MS = 4_000;
const _eventStreamAvailability = new Map<string, {
  expiresAt: number;
  promise: Promise<boolean>;
}>();

async function _tryRefresh(): Promise<boolean> {
  // Refresh tokens are single-use and rotated server-side; a concurrent tab
  // (or the keepalive timer) holding the rotation lock yields HTTP 409.
  // Treating that as failure logged users out with no warning, retry, and
  // if the lock never clears assume the other tab completed the rotation so
  // the caller can retry the original request with the refreshed cookie.
  for (let attempt = 0; attempt < 3; attempt++) {
    try {
      const res = await fetch("/api/auth/refresh", {
        method: "POST",
        credentials: "include",
        headers: { "Content-Type": "application/json" },
      });
      if (res.ok) return true;
      if (res.status !== 409) return false;
    } catch {
      // network hiccup, retry below
    }
    await new Promise((r) => setTimeout(r, 800 + attempt * 600));
  }
  return true;
}

function _redirectToLogin() {
  if (typeof window !== "undefined" && !window.location.pathname.startsWith("/login")) {
    const { pathname, search, hash } = window.location;
    if (/^\/(dashboard|onboarding)(\/|$)/.test(pathname)) {
      window.location.href = `/login?redirect=${encodeURIComponent(pathname + search + hash)}`;
    }
  }
}

export async function apiFetch<T = unknown>(
  path: string,
  opts: RequestInit = {},
): Promise<T> {
  const { headers: extraHeaders, ...rest } = opts;
  const headers: Record<string, string> = {
    "Content-Type": "application/json",
    ...metaRequestHeaders(),
    // Correlate only first-party calls. The API authenticates every account itself.
    ...(/^\/(?![\\/])/.test(path) ? phRequestHeaders() : {}),
    ...(extraHeaders as Record<string, string>),
  };
  const res = await fetch(path, { credentials: "include", headers, ...rest });
  if (res.status === 401) {
    // Credential submissions keep their own 401 errors. Account/profile and
    // session requests use the same cookie refresh as other protected APIs.
    const sessionAuthRequest = /^\/api\/auth\/(me|sessions)(\/|\?|$)/.test(path);
    if (path.startsWith("/api/auth/") && !sessionAuthRequest) {
      const body = await res.json().catch(() => ({}));
      throw new ApiError(
        401,
        body?.detail || body?.error?.message || body?.message || "Authentication failed",
        body,
      );
    }
    // Try refreshing the session once
    if (!_refreshing) _refreshing = _tryRefresh();
    const ok = await _refreshing;
    _refreshing = null;
    if (ok) {
      // Retry the original request
      const retry = await fetch(path, { credentials: "include", headers, ...rest });
      if (retry.ok) return retry.json();
      if (retry.status === 401) {
        _redirectToLogin();
        throw new ApiError(401, "Session expired");
      }
      const body = await retry.json().catch(() => ({}));
      throw new ApiError(
        retry.status,
        body?.detail || body?.error?.message || body?.message || retry.statusText || `Request failed (HTTP ${retry.status})`,
        body,
      );
    }
    _redirectToLogin();
    throw new ApiError(401, "Session expired");
  }
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new ApiError(
      res.status,
      // statusText is empty over HTTP/2, never surface a blank error message
      body?.detail || body?.error?.message || body?.message || res.statusText || `Request failed (HTTP ${res.status})`,
      body,
    );
  }
  return res.json();
}

export class ApiError extends Error {
  constructor(
    public status: number,
    message: string,
    public body?: unknown,
  ) {
    super(message);
    this.name = "ApiError";
  }
}

/**
 * The spending limit an instance launch plan carries.
 *
 * The limit is bound into `canonical_spec.max_spend_micros`, so the approval
 * signs it, and on a capped plan `estimate_micros` equals it: the figure the
 * person approves is the most the instance may spend, and the instance stops
 * itself before reaching it. `runway_minutes` is how long that lasts at the
 * quoted rate (null for a free rate).
 */
export interface LaunchPlanSpendCap {
  max_spend_micros: number;
  hourly_burn_micros: number;
  runway_minutes: number | null;
  stop_margin_seconds: number;
  /** A sweep's limit is per instance: how many it launches, and their total. */
  members?: number;
  total_max_spend_micros?: number;
}

export interface LaunchProtection {
  enabled: boolean;
  min_length: number;
  max_length: number;
}

export function fetchLaunchProtection(): Promise<LaunchProtection> {
  return apiFetch("/api/v1/launch-protection", { cache: "no-store" });
}

export function saveLaunchProtection(
  enabled: boolean, current: string, replacement: string,
): Promise<LaunchProtection> {
  return apiFetch("/api/v1/launch-protection", {
    method: "PUT",
    body: JSON.stringify({
      enabled,
      ...(current ? { current_passphrase: current } : {}),
      ...(enabled ? { new_passphrase: replacement } : {}),
    }),
  });
}

export interface LaunchPlanApprovalView {
  ok: boolean;
  plan: {
    plan_id: string;
    status: string;
    action_type: string;
    approval_mode: string;
    approval_method?: string | null;
    passphrase_required?: boolean;
    launch_revision?: string;
    sweep_result?: { launched_count?: number; requested_count?: number };
    estimate_micros: number;
    expires_at: string;
    version: number;
    required_scopes: string[];
    canonical_spec: Record<string, unknown>;
    inference_request?: { input: Record<string, unknown>; webhook_url: string | null };
    model_cache_storage?: {
      volume_size_gb: number;
      max_new_volumes: number;
      monthly_micros_per_volume: number;
    };
    /** `null` (or absent) on a plan with no spending limit. */
    spend_cap?: LaunchPlanSpendCap | null;
    job_id?: string | null;
  };
}

export function fetchLaunchPlan(planId: string, reviewInput = false): Promise<LaunchPlanApprovalView> {
  const review = reviewInput ? "?review_input=true" : "";
  return apiFetch(`/api/v1/launch-plans/${encodeURIComponent(planId)}${review}`, { cache: "no-store" });
}

/**
 * One row of the workspace's plans: what it launches or raises, its amount,
 * when it expires, and the page where a person decides it.
 *
 * `needs_person` is the server's own test (human approval, undecided, not
 * expired). `expired` is also true for a plan that ran out of time while its
 * stored `status` still reads `quoted` or `approved`.
 */
export interface LaunchPlanListRow {
  plan_id: string;
  action_type: string;
  status: string;
  approval_mode: string;
  estimate_micros: number;
  currency: string;
  /** A launch's spending limit (per instance for a sweep); null when it has none or is not a launch. */
  spend_cap: LaunchPlanSpendCap | null;
  display_name: string;
  job_id: string | null;
  needs_person: boolean;
  expired: boolean;
  created_at: string | null;
  expires_at: string | null;
  decided_at: string | null;
  approval_url: string;
}

export interface LaunchPlanList {
  ok: boolean;
  status: "pending" | "all";
  plans: LaunchPlanListRow[];
}

/** How many waiting plans the dashboard reads at once (the list and the MCP page's count). */
export const PENDING_PLANS_LIMIT = 50;

/** The workspace's plans, newest first. `pending` keeps the ones waiting for a person. */
export function fetchLaunchPlans(
  status: "pending" | "all" = "all",
  limit = 20,
): Promise<LaunchPlanList> {
  return apiFetch(`/api/v1/launch-plans?status=${status}&limit=${limit}`);
}

/**
 * One stage of an approved dependency graph, and what happened to it.
 *
 * `on_failure` is part of what the user approved — `docs/pipeline-plan.md` §3.2:
 * *"A user approving a graph is approving its failure behaviour too — deciding
 * it afterwards, at the moment something broke, is exactly when the decision is
 * worst."* So it is carried through to the view rather than left in the plan's
 * canonical args where only a JSON dump would show it.
 */
export interface PipelineStage {
  index: number;
  name: string;
  action_type: string;
  state: string;
  on_failure: "halt" | "continue" | "retry";
  attempt_count: number;
  max_attempts: number;
  failure_code?: string | null;
  result_ref?: string | null;
  spent_micros: number;
}

export interface PipelineView {
  ok: boolean;
  plan_id: string;
  approval_state: string;
  finished: boolean;
  failed: boolean;
  /** The ceiling the user agreed to. A promise, not an estimate. */
  approved_max_micros: number;
  spent_micros: number;
  currency: string;
  stages: PipelineStage[];
}

/**
 * Stage-by-stage state for an approved pipeline.
 *
 * A foreign plan answers 404 rather than 403 — a 403 would confirm the id
 * exists, which is a probe for other tenants' pipelines.
 */
export function fetchPipeline(planId: string): Promise<PipelineView> {
  return apiFetch(`/api/v1/pipelines/${encodeURIComponent(planId)}`);
}

export function approveLaunchPlan(
  planId: string,
  expectedVersion: number,
  unlock?: { passphrase: string; revision: string },
): Promise<LaunchPlanApprovalView> {
  return apiFetch(`/api/v1/launch-plans/${encodeURIComponent(planId)}/approve`, {
    method: "POST",
    headers: { "Idempotency-Key": crypto.randomUUID() },
    body: JSON.stringify({
      expected_version: expectedVersion,
      confirmation: unlock ? "unlock_and_start" : "approve",
      ...(unlock ? { launch_passphrase: unlock.passphrase, launch_revision: unlock.revision } : {}),
    }),
  });
}

/**
 * Decline a plan: it can no longer be approved or executed. Nothing ran, so
 * nothing is refunded. A plan already executed cannot be declined.
 */
export function revokeLaunchPlan(planId: string, reason: string): Promise<LaunchPlanApprovalView> {
  return apiFetch(`/api/v1/launch-plans/${encodeURIComponent(planId)}/revoke`, {
    method: "POST",
    body: JSON.stringify({ reason }),
  });
}

interface BrowserOAuthState {
  state: string;
  verifier: string;
  redirectUri: string;
  nextPath: string;
  createdAt: number;
}

function _base64UrlEncode(bytes: Uint8Array): string {
  let binary = "";
  bytes.forEach((byte) => {
    binary += String.fromCharCode(byte);
  });
  return btoa(binary).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
}

function _getBrowserCrypto(): Crypto {
  if (typeof window === "undefined" || !window.crypto?.subtle) {
    throw new Error("Browser OAuth requires Web Crypto support");
  }
  return window.crypto;
}

function _randomBase64Url(byteLength: number): string {
  const crypto = _getBrowserCrypto();
  const bytes = new Uint8Array(byteLength);
  crypto.getRandomValues(bytes);
  return _base64UrlEncode(bytes);
}

async function _pkceChallenge(verifier: string): Promise<string> {
  const crypto = _getBrowserCrypto();
  const digest = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(verifier));
  return _base64UrlEncode(new Uint8Array(digest));
}

function _oauthRedirectUri(): string {
  if (typeof window === "undefined") {
    throw new Error("Browser OAuth redirect URI is only available in the browser");
  }
  return `${window.location.origin}/oauth/callback`;
}

function _storeBrowserOAuthState(state: BrowserOAuthState): void {
  if (typeof window === "undefined") {
    throw new Error("Browser OAuth state is only available in the browser");
  }
  window.sessionStorage.setItem(_BROWSER_OAUTH_STATE_KEY, JSON.stringify(state));
}

function _consumeBrowserOAuthState(expectedState: string): BrowserOAuthState {
  if (typeof window === "undefined") {
    throw new Error("Browser OAuth state is only available in the browser");
  }
  const raw = window.sessionStorage.getItem(_BROWSER_OAUTH_STATE_KEY);
  window.sessionStorage.removeItem(_BROWSER_OAUTH_STATE_KEY);
  if (!raw) {
    throw new Error("OAuth login session is missing or expired");
  }
  let parsed: BrowserOAuthState;
  try {
    parsed = JSON.parse(raw) as BrowserOAuthState;
  } catch {
    throw new Error("OAuth login session is invalid");
  }
  if (!parsed.state || !parsed.verifier || !parsed.redirectUri) {
    throw new Error("OAuth login session is incomplete");
  }
  if (parsed.state !== expectedState) {
    throw new Error("OAuth state mismatch");
  }
  if (Date.now() - Number(parsed.createdAt || 0) > _BROWSER_OAUTH_MAX_AGE_MS) {
    throw new Error("OAuth login session expired");
  }
  return parsed;
}

export function normalizeAuthRedirectPath(path: string | null | undefined, fallback = "/dashboard"): string {
  const value = String(path || "").trim();
  if (!value || !value.startsWith("/") || value.startsWith("//")) {
    return fallback;
  }
  try {
    const normalized = new URL(value, "https://xcelsior.local");
    if (normalized.origin !== "https://xcelsior.local") {
      return fallback;
    }
    return `${normalized.pathname}${normalized.search}${normalized.hash}`;
  } catch {
    return fallback;
  }
}

export async function buildBrowserOAuthAuthorizePath(nextPath?: string): Promise<string> {
  const redirectUri = _oauthRedirectUri();
  const verifier = _randomBase64Url(48);
  const state = _randomBase64Url(24);
  const challenge = await _pkceChallenge(verifier);
  const params = new URLSearchParams({
    response_type: "code",
    client_id: _BROWSER_OAUTH_CLIENT_ID,
    redirect_uri: redirectUri,
    scope: _BROWSER_OAUTH_SCOPE,
    code_challenge: challenge,
    code_challenge_method: "S256",
    state,
  });
  _storeBrowserOAuthState({
    state,
    verifier,
    redirectUri,
    nextPath: normalizeAuthRedirectPath(nextPath, "/dashboard"),
    createdAt: Date.now(),
  });
  return `/oauth/authorize?${params.toString()}`;
}

export async function beginBrowserOAuthLogin(nextPath?: string): Promise<void> {
  if (typeof window === "undefined") {
    throw new Error("Browser OAuth login can only run in the browser");
  }
  const authorizePath = await buildBrowserOAuthAuthorizePath(nextPath);
  window.location.assign(authorizePath);
}

export async function completeBrowserOAuthLogin(
  code: string,
  state: string,
): Promise<{ redirectPath: string }> {
  const oauthState = _consumeBrowserOAuthState(state);
  const res = await fetch("/oauth/token", {
    method: "POST",
    credentials: "include",
    headers: { "Content-Type": "application/x-www-form-urlencoded" },
    body: new URLSearchParams({
      grant_type: "authorization_code",
      client_id: _BROWSER_OAUTH_CLIENT_ID,
      code,
      redirect_uri: oauthState.redirectUri,
      code_verifier: oauthState.verifier,
    }).toString(),
  });
  const body = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new ApiError(
      res.status,
      (body as { error_description?: string; detail?: string; message?: string }).error_description
      || (body as { detail?: string; message?: string }).detail
      || (body as { message?: string }).message
      || res.statusText
      || "OAuth token exchange failed",
      body,
    );
  }
  return {
    redirectPath: normalizeAuthRedirectPath(oauthState.nextPath, "/dashboard"),
  };
}

// ── Launch Error Classification ──────────────────────────────────────

export interface LaunchErrorInfo {
  message: string;
  action?: { label: string; href: string };
  /** HTTP status when the error came from the API, else undefined. */
  status?: number;
  /** True when today's rate rose above the rate shown: reload it and ask the customer to launch again. */
  rateChanged?: boolean;
  /**
   * True when the error is a recognized user-state rejection (empty or
   * suspended wallet, concurrency limit, invalid config, missing template,
   * no hosts) that the UI already surfaces as a friendly, actionable message.
   * The launch modal skips error-tracking capture for these, so a normal
   * empty-wallet state does not open an error issue.
   */
  handled: boolean;
}

/**
 * Classify an instance-launch error into a user-friendly message and
 * optional call-to-action (like RunPod / Vast "add funds" prompts).
 */
export function classifyLaunchError(err: unknown): LaunchErrorInfo {
  if (err instanceof ApiError) {
    const detail =
      typeof err.body === "object" && err.body
        ? ((err.body as Record<string, string>).detail ?? err.message)
        : err.message;

    const code =
      typeof err.body === "object" && err.body
        ? (err.body as { error?: { code?: string } }).error?.code
        : undefined;
    if (err.status === 409 && code === "rate_above_max") {
      // Today's rate rose above the rate shown. The server's message names the
      // new rate; the caller reloads it so launching again confirms it.
      return { message: detail, status: err.status, handled: true, rateChanged: true };
    }

    if (err.status === 402) {
      if (/suspend/i.test(detail)) {
        return {
          message: "Your wallet has been suspended.",
          action: { label: "Manage Wallet", href: "/dashboard/billing" },
          status: err.status,
          handled: true,
        };
      }
      return {
        message: "Insufficient balance, add funds to launch instances.",
        action: { label: "Add Funds", href: "/dashboard/billing?topup=true" },
        status: err.status,
        handled: true,
      };
    }
    if (err.status === 503) {
      return {
        message: "No GPU hosts available right now. Try again shortly.",
        status: err.status,
        handled: true,
      };
    }
    if (err.status === 422) {
      return {
        message: "Invalid configuration, check your instance settings.",
        status: err.status,
        handled: true,
      };
    }
    if (err.status === 404 && /template image/i.test(detail)) {
      return {
        message: "That template image isn't ready yet, pick another image or wait for it to finish building.",
        action: { label: "Manage Templates", href: "/dashboard/templates" },
        status: err.status,
        handled: true,
      };
    }
    if (err.status === 429 && /concurrent instance limit/i.test(detail)) {
      return {
        message:
          "Concurrent instance limit reached for your team. Stop an existing instance or ask a team admin to upgrade the plan.",
        action: { label: "View Instances", href: "/dashboard/instances" },
        status: err.status,
        handled: true,
      };
    }
    if (err.status === 403) {
      if (/team viewers cannot/i.test(detail)) {
        return {
          message: "Viewer access is read-only, ask a team admin or member to make changes.",
          status: err.status,
          handled: true,
        };
      }
      if (/only team admins can manage team billing/i.test(detail)) {
        return {
          message: "Only team admins can add credits or change billing settings.",
          action: { label: "Team Settings", href: "/dashboard/settings#team" },
          status: err.status,
          handled: true,
        };
      }
    }
    return { message: detail || `Request failed (${err.status})`, status: err.status, handled: false };
  }
  return { message: err instanceof Error ? err.message : "Failed to launch instance", handled: false };
}

// ── Auth ──────────────────────────────────────────────────────────────

/** User profile returned by login, register, and /api/auth/me (includes team tenancy). */
export type AuthUser = {
  user_id: string;
  email: string;
  name?: string;
  role: string;
  is_admin?: boolean;
  country?: string;
  province?: string;
  address_line1?: string;
  address_line2?: string;
  city?: string;
  postal_code?: string;
  account_type?: string;
  onboarding_intent?: string;
  profile_complete?: boolean;
  missing_profile_fields?: string[];
  business_name?: string;
  gst_hst_number?: string;
  business_display_name?: string;
  business_website?: string;
  business_tagline?: string;
  business_logo_url?: string | null;
  business_logo_tile?: "none" | "light" | "dark";
  avatar_url?: string;
  customer_id?: string;
  provider_id?: string;
  team_id?: string | null;
  team_name?: string;
  team_role?: string;
  team_plan?: string;
  billing_customer_id?: string;
  team_can_manage_billing?: boolean;
  team_can_write_instances?: boolean;
  /** The public handle (`xcelsior.ca/@handle`), null until the account claims one. */
  username?: string | null;
  username_changed_at?: string | null;
  /** When the next rename is allowed; null when it is allowed now. */
  can_rename_at?: string | null;
  /** A prefill for an account with no handle (provider login or name); null otherwise. */
  username_suggestion?: string | null;
};

/** Why a handle cannot be used. The server decides; the client only translates. */
export type UsernameReason = "length" | "characters" | "reserved" | "taken" | "cooldown";

export interface UsernameCheck {
  available: boolean;
  canonical: string;
  reason: UsernameReason | null;
  /** Up to three handles nobody holds. */
  suggestions: string[];
}

/** Public and rate-limited. Signed in, the caller's own handle reads as available. */
export async function checkUsername(u: string, init: RequestInit = {}) {
  return apiFetch<UsernameCheck>(`/api/auth/username/check?u=${encodeURIComponent(u)}`, init);
}

/** Claim or change the signed-in account's handle. Refusals carry `error.reason`. */
export async function setUsername(username: string) {
  return apiFetch<{
    ok: boolean;
    username: string;
    previous: string | null;
    username_changed_at: string | null;
    can_rename_at: string | null;
  }>("/api/auth/me/username", { method: "PUT", body: JSON.stringify({ username }) });
}

/** The reason key on a refused claim or sign-up, when the server gave one. */
export function usernameRefusalReason(err: unknown): UsernameReason | null {
  if (!(err instanceof ApiError)) return null;
  const reason = (err.body as { error?: { reason?: unknown } } | undefined)?.error?.reason;
  return reason === "length" || reason === "characters" || reason === "reserved" || reason === "taken" || reason === "cooldown"
    ? reason
    : null;
}

export async function fetchPendingMfa() {
  return apiFetch<{
    ok: boolean;
    mfa_required: boolean;
    challenge_id: string;
    methods: string[];
  }>("/api/auth/mfa/pending");
}

/** Sign in with an email address or a username (`identifier`) and a password. */
export async function login(identifier: string, password: string) {
  return apiFetch<{
    ok: boolean;
    access_token?: string;
    token_type?: string;
    expires_in?: number;
    user?: AuthUser;
    mfa_required?: boolean;
    challenge_id?: string;
    methods?: string[];
  }>("/api/auth/login", {
    method: "POST",
    body: JSON.stringify({ identifier: identifier.trim(), password }),
  });
}

/** IP-gated: returns the standing demo-account credentials only when the caller's
 * network is whitelisted (see demo_account.py), otherwise null. Used to reveal
 * the one-click "Demo account" button on the login page. Never throws. */
export async function getDemoCredentials(): Promise<{ email: string; password: string } | null> {
  try {
    const res = await fetch("/api/auth/demo-credentials", { credentials: "include" });
    if (!res.ok) return null;
    const data = await res.json();
    if (data && typeof data.email === "string" && typeof data.password === "string") {
      return { email: data.email, password: data.password };
    }
    return null;
  } catch {
    return null;
  }
}

export async function register(email: string, password: string, name?: string, username?: string) {
  return apiFetch<{
    ok: boolean;
    access_token?: string;
    email_verification_required?: boolean;
    message?: string;
    user?: AuthUser;
  }>("/api/auth/register", {
    method: "POST",
    body: JSON.stringify({ email, password, name, username }),
  });
}

/** Sign-in providers configured on the server (the rest are hidden). */
export async function fetchOAuthProviders() {
  return apiFetch<{ ok: boolean; providers: string[]; sso_domains?: string[] }>("/api/auth/oauth/providers");
}

export async function oauthInitiate(provider: string, redirectPath?: string, loginHint?: string) {
  return apiFetch<{ ok: boolean; auth_url: string }>(`/api/auth/oauth/${provider}`, {
    method: "POST",
    body: JSON.stringify({
      redirect: normalizeAuthRedirectPath(redirectPath, "/dashboard"),
      login_hint: loginHint || "",
    }),
  });
}

export async function getMe() {
  return apiFetch<{ ok: boolean; user: AuthUser }>("/api/auth/me");
}

export async function uploadAvatar(file: File) {
  const form = new FormData();
  form.append("file", file);
  const res = await fetch("/api/auth/me/avatar", {
    method: "POST",
    credentials: "include",
    body: form,
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error((err as { detail?: string }).detail || "Avatar upload failed");
  }
  return res.json() as Promise<{ ok: boolean; avatar_url: string }>;
}

export async function deleteAvatar() {
  return apiFetch<{ ok: boolean }>("/api/auth/me/avatar", { method: "DELETE" });
}

/** Upload a business logo. The API re-encodes it to a 512 px square and picks
 *  the tile a transparent logo needs, so the result carries both. */
export async function uploadBusinessLogo(file: File) {
  const form = new FormData();
  form.append("file", file);
  const res = await fetch("/api/auth/me/business-logo", {
    method: "POST",
    credentials: "include",
    body: form,
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error((err as { detail?: string }).detail || "Logo upload failed");
  }
  return res.json() as Promise<{
    ok: boolean;
    business_logo_url: string;
    business_logo_tile: "none" | "light" | "dark";
  }>;
}

export async function deleteBusinessLogo() {
  return apiFetch<{ ok: boolean; removed: boolean }>("/api/auth/me/business-logo", {
    method: "DELETE",
  });
}

export async function refreshToken() {
  return apiFetch<{ ok: boolean; access_token: string; expires_in: number }>(
    "/api/auth/refresh",
    { method: "POST" },
  );
}

export async function logout() {
  return apiFetch<{ ok: boolean }>("/api/auth/logout", { method: "POST" });
}

// ── Hosts ─────────────────────────────────────────────────────────────
function normalizeHost(host: Host & Record<string, unknown>): Host {
  const vram = Number(host.vram_gb ?? host.total_vram_gb ?? 0);
  const rate = Number(host.cost_per_hour ?? host.price_per_hour ?? 0);
  return {
    ...host,
    hostname: host.hostname || String(host.host_id || "").replace(/[-_]/g, " ").trim() || undefined,
    gpu_model: host.gpu_model || "",
    vram_gb: vram > 0 ? vram : host.vram_gb,
    cost_per_hour: rate > 0 ? rate : host.cost_per_hour,
  };
}

export async function fetchHosts() {
  // No `ok` envelope on this legacy top-level route — it returns `hosts`
  // directly, and nothing gates on `ok`.
  const res = await apiFetch<{ hosts: Host[] }>("/hosts?active_only=false");
  return {
    ...res,
    hosts: (res.hosts || []).map((h) => normalizeHost(h as Host & Record<string, unknown>)),
  };
}

export async function updateHostAvailability(hostId: string, acceptingJobs: boolean, expectedVersion: number) {
  return apiFetch<{ ok: boolean; host: Host }>(`/api/hosts/${encodeURIComponent(hostId)}/availability`, {
    method: "PATCH", body: JSON.stringify({ accepting_jobs: acceptingJobs, expected_version: expectedVersion }),
  });
}

/** A host's private payout floor, as only its owner reads it (`GET /api/hosts/{id}/payout-floor`). */
export interface HostPayoutFloor {
  ok: boolean;
  host_id: string;
  /** The lowest payout per GPU-hour the host accepts, in micros; null for none. */
  payout_floor_micros: number | null;
  /** Today's payout per GPU-hour: the rate less the take rate, plus any top-up. */
  payout_micros_per_gpu_hour: number | null;
  /** Whether renters are offered the host today. */
  offered: boolean;
  /** When the next price book publishes, ISO 8601. */
  next_publish_at: string;
}

export async function fetchHostPayoutFloor(hostId: string) {
  return apiFetch<HostPayoutFloor>(`/api/hosts/${encodeURIComponent(hostId)}/payout-floor`);
}

export async function setHostPayoutFloor(hostId: string, payoutFloorMicros: number | null) {
  return apiFetch<HostPayoutFloor>(`/api/hosts/${encodeURIComponent(hostId)}/payout-floor`, {
    method: "PUT", body: JSON.stringify({ payout_floor_micros: payoutFloorMicros }),
  });
}

export async function registerHost(data: Record<string, unknown>) {
  return apiFetch("/host", { method: "PUT", body: JSON.stringify(data) });
}

export interface RegisterHostWebPayload {
  hostname: string;
  gpu_model: string;
  vram_gb: number;
  country?: string;
  province?: string;
  region?: string;
  notes?: string;
}

export async function registerHostWeb(data: RegisterHostWebPayload) {
  return apiFetch<{ ok: boolean; host: Host }>("/api/hosts/register", {
    method: "POST",
    body: JSON.stringify(data),
  });
}

// ── Instances ─────────────────────────────────────────────────────────

/** Normalize backend instance → frontend Instance (image→docker_image, pricing mode from the payload). */
function normalizeInstance(inst: Instance): Instance {
  if (!inst.docker_image && inst.image) inst.docker_image = inst.image;
  const payload = inst.payload;
  if (!inst.pricing_mode && typeof payload?.pricing_mode === "string") {
    inst.pricing_mode = payload.pricing_mode as Instance["pricing_mode"];
  }
  return inst;
}

export interface InstanceConcurrencyInfo {
  active: number;
  cap: number;
  shared: boolean;
}

export async function fetchInstances() {
  const res = await apiFetch<{
    ok?: boolean;
    instances: Instance[];
    concurrency?: InstanceConcurrencyInfo;
  }>("/instances");
  res.instances?.forEach(normalizeInstance);
  return res;
}

/** Unified instance launch payload, all launch flows use this. */
export interface LaunchInstanceParams {
  name: string;
  image?: string;
  vram_needed_gb?: number;
  num_gpus?: number;
  priority?: string | number;
  /** Rent every GPU on one machine; num_gpus must equal that machine's GPU count. */
  whole_machine?: boolean;
  /** The rate per GPU-hour shown, in micros (`unit_amount_micros` from fetchLaunchRate). A launch whose rate has since risen is refused with the new rate to confirm. */
  max_rate_micros?: number;
  host_id?: string;
  gpu_model?: string;
  pricing_mode?: "on_demand";
  nfs_path?: string;
  nfs_server?: string;
  nfs_mount_point?: string;
  interactive?: boolean;
  command?: string;
  ssh_port?: number;
  volume_ids?: string[];
  encrypted_workspace?: boolean;
  /** If the machine fails mid-run, start a new rental of the same GPU on another machine at once. */
  restart_elsewhere_on_host_failure?: boolean;
  template_image_id?: string;
  /** The quick-start template the form started from; the server checks it names `image`. */
  launch_template_id?: string;
}

/** Single entry-point for launching instances: the launch modal, the marketplace and a host's pod rack.
 *  All go through POST /instance. No drift. */
export async function launchInstance(params: LaunchInstanceParams) {
  // Strip undefined values so Pydantic doesn't choke on explicit nulls
  const body: Record<string, unknown> = {};
  for (const [k, v] of Object.entries(params)) {
    if (v !== undefined && v !== null) body[k] = v;
  }
  const res = await apiFetch<{ ok: boolean; instance: Instance }>(
    "/instance", { method: "POST", body: JSON.stringify(body) },
  );
  if (res.instance) normalizeInstance(res.instance);
  return res;
}

/** @deprecated Use launchInstance instead */
export async function submitInstance(data: Record<string, unknown>) {
  return apiFetch<{ ok: boolean; instance?: Record<string, unknown>; instance_id?: string; id?: string }>(
    "/instance", { method: "POST", body: JSON.stringify(data) },
  );
}

export interface ImageTemplate {
  id: string;
  label: string;
  image: string;
  default_vram_gb: number;
  icon: string;
  category: string;
  description: string;
}

export async function fetchImageTemplates() {
  return apiFetch<{ templates: ImageTemplate[] }>("/api/images/templates");
}

export async function cancelInstance(instanceId: string) {
  return apiFetch(`/instances/${encodeURIComponent(instanceId)}/cancel`, { method: "POST" });
}

export async function stopInstance(instanceId: string) {
  return apiFetch(`/instances/${encodeURIComponent(instanceId)}/stop`, { method: "POST" });
}

/** What starting a stopped instance costs per GPU-hour, before it starts.
 *  Within 7 days of its last run's end it keeps that run's rate (`locked`);
 *  after that it starts at today's rate, which the start must accept. */
export interface StartQuote {
  job_id: string;
  locked: boolean;
  lock_ends_at: string;
  rate_micros_per_gpu_hour: number;
  gpu_count: number;
  hourly_micros: number;
  book_version: number | null;
  requires_acceptance: boolean;
}

export async function fetchStartQuote(instanceId: string): Promise<StartQuote | null> {
  const res = await apiFetch<{ quote: StartQuote | null }>(
    `/instances/${encodeURIComponent(instanceId)}/start-quote`,
  );
  return res.quote;
}

/** The 409 a start gets when its rate lock ended and today's rate was not accepted. */
export function rateNotAccepted(err: unknown): StartQuote | null {
  if (!(err instanceof ApiError) || err.status !== 409) return null;
  const body = err.body as { error?: { code?: string; quote?: StartQuote } } | undefined;
  return body?.error?.code === "rate_not_accepted" ? body.error.quote ?? null : null;
}

function acceptance(acceptRateMicros?: number): RequestInit {
  return acceptRateMicros
    ? { body: JSON.stringify({ accept_rate_micros: acceptRateMicros }) }
    : {};
}

export async function startInstance(instanceId: string, acceptRateMicros?: number) {
  return apiFetch(`/instances/${encodeURIComponent(instanceId)}/start`, {
    method: "POST",
    ...acceptance(acceptRateMicros),
  });
}

export async function restartInstance(instanceId: string, acceptRateMicros?: number) {
  return apiFetch(`/instances/${encodeURIComponent(instanceId)}/restart`, {
    method: "POST",
    ...acceptance(acceptRateMicros),
  });
}

export async function terminateInstance(instanceId: string) {
  return apiFetch(`/instances/${encodeURIComponent(instanceId)}/terminate`, { method: "POST" });
}

export async function renameInstance(instanceId: string, name: string) {
  return apiFetch<{ ok: boolean; job_id: string; name: string }>(
    `/instance/${encodeURIComponent(instanceId)}/name`,
    { method: "PATCH", body: JSON.stringify({ name }) },
  );
}

// ── Lock / Unlock / Reset (Phase 2 RunPod-style lifecycle) ───────────
// Lock sets ``payload.locked = true`` so every mutating endpoint on the
// instance returns 423 until unlock. Reset restarts the container with a
// fresh /workspace while preserving named volumes.

export async function lockInstance(instanceId: string) {
  return apiFetch<{ ok: boolean; job_id: string; locked: boolean }>(
    `/instances/${encodeURIComponent(instanceId)}/lock`,
    { method: "POST" },
  );
}

export async function unlockInstance(instanceId: string) {
  return apiFetch<{ ok: boolean; job_id: string; locked: boolean }>(
    `/instances/${encodeURIComponent(instanceId)}/unlock`,
    { method: "POST" },
  );
}

export async function resetInstance(instanceId: string) {
  return apiFetch<{ ok: boolean; job_id: string; command_id: string }>(
    `/instances/${encodeURIComponent(instanceId)}/reset`,
    { method: "POST" },
  );
}

export async function createTerminalTicket(instanceId: string) {
  return apiFetch<{ ok: boolean; ticket: string; expires_in: number }>(
    "/api/terminal/ticket",
    {
      method: "POST",
      body: JSON.stringify({ instance_id: instanceId }),
    },
  );
}

export async function createInstanceStreamTicket(instanceId: string) {
  return apiFetch<{ ok: boolean; ticket: string; expires_in: number }>(
    `/api/instances/${encodeURIComponent(instanceId)}/stream-ticket`,
    { method: "POST" },
  );
}

// ── Billing ───────────────────────────────────────────────────────────
export async function fetchWallet(customerId: string) {
  return apiFetch<{ ok: boolean; wallet: Wallet }>(
    `/api/billing/wallet/${encodeURIComponent(customerId)}`,
  );
}

export async function depositWallet(customerId: string, amount: number, description?: string) {
  return apiFetch<{ ok: boolean; tx_id: string; balance_cad: number }>(
    `/api/billing/wallet/${encodeURIComponent(customerId)}/deposit`,
    { method: "POST", body: JSON.stringify({ amount_cad: amount, description: description || "Credit deposit" }) },
  );
}

/** Platform admins only: credit a wallet with no payment behind it. Recorded
 * as an admin credit (never a deposit) and audited with the reason. */
export async function adminCreditWallet(
  customerId: string,
  amountCad: number,
  reason: string,
  idempotencyKey: string,
) {
  return apiFetch<{ ok: boolean; tx_id: string; balance_cad: number; amount_cad: number; dedup?: boolean }>(
    `/api/billing/wallet/${encodeURIComponent(customerId)}/admin-credit`,
    {
      method: "POST",
      body: JSON.stringify({ amount_cad: amountCad, reason, idempotency_key: idempotencyKey }),
    },
  );
}

export async function claimFreeCredits(customerId: string) {
  return apiFetch<{ ok: boolean; amount_cad: number; balance_cad: number; already_claimed: boolean }>(
    `/api/billing/free-credits/${encodeURIComponent(customerId)}`,
    { method: "POST" },
  );
}

export async function checkFreeCreditsStatus(customerId: string) {
  return apiFetch<{ ok: boolean; claimed: boolean }>(
    `/api/billing/free-credits/${encodeURIComponent(customerId)}/status`,
  );
}

export type TaxBreakdownLine = {
  amount: number;
  percentage: number;
  tax_type?: string;
  state?: string;
  country?: string;
  taxability_reason?: string;
};

/** Create wallet top-up PI. Tax uses account country/province (settings), not a deposit form. */
export async function createPaymentIntent(
  customerId: string,
  amountCad: number,
  description?: string,
) {
  const eventId = newMetaEventId();
  trackBrowserEvent("InitiateCheckout", { value: amountCad, currency: CURRENCY }, eventId);
  return apiFetch<{
    ok: boolean;
    intent: {
      intent_id: string;
      customer_id?: string;
      amount_cents?: number;
      amount_cad?: number;
      credit_amount_cad?: number;
      tax_amount_cad?: number;
      charge_amount_cad?: number;
      tax_calculation_id?: string;
      tax_breakdown?: TaxBreakdownLine[];
      tax_enabled?: boolean;
      tax_location_source?: string;
      currency?: string;
      status?: string;
      stripe_intent_id: string;
      client_secret?: string;
    };
  }>("/api/billing/payment-intent", {
    method: "POST",
    headers: { "X-Event-ID": eventId },
    body: JSON.stringify({
      customer_id: customerId,
      amount_cad: amountCad,
      description,
    }),
  });
}

// ── PayPal ───────────────────────────────────────────────────────────

export async function checkPayPalEnabled() {
  return apiFetch<{ enabled: boolean; platform_mode?: boolean }>("/api/billing/paypal/enabled");
}

export async function createPayPalOrder(customerId: string, amountCad: number) {
  return apiFetch<{ ok: boolean; order_id: string }>("/api/billing/paypal/create-order", {
    method: "POST",
    body: JSON.stringify({ customer_id: customerId, amount_cad: amountCad }),
  });
}

export async function capturePayPalOrder(customerId: string, orderId: string) {
  return apiFetch<{ ok: boolean; balance_cad: number; amount_cad: number }>(
    "/api/billing/paypal/capture-order",
    {
      method: "POST",
      body: JSON.stringify({ customer_id: customerId, order_id: orderId }),
    },
  );
}

// ── Bitcoin Deposits ─────────────────────────────────────────────────

export async function checkCryptoEnabled(opts?: RequestInit) {
  return apiFetch<{
    ok: boolean;
    enabled: boolean;
    available?: boolean;
    reason?: string;
    wallet_name?: string;
    rpc_reachable?: boolean;
    wallet_ready?: boolean;
    network?: string;
    blocks?: number;
  }>("/api/billing/crypto/enabled", opts);
}

export async function createCryptoDeposit(customerId: string, amountCad: number) {
  return apiFetch<{
    ok: boolean;
    deposit_id: string;
    btc_address: string;
    amount_btc: number;
    amount_cad: number;
    btc_cad_rate: number;
    expires_at: number;
    qr_data: string;
  }>("/api/billing/crypto/deposit", {
    method: "POST",
    body: JSON.stringify({ customer_id: customerId, amount_cad: amountCad }),
  });
}

export async function checkCryptoDeposit(depositId: string) {
  return apiFetch<{
    ok: boolean;
    deposit_id: string;
    status: string;
    confirmations: number;
    amount_cad: number;
    amount_btc: number;
    balance_after_cad?: number;
  }>(`/api/billing/crypto/deposit/${encodeURIComponent(depositId)}`);
}

export async function getCryptoRate() {
  return apiFetch<{ ok: boolean; btc_cad: number; currency: string }>("/api/billing/crypto/rate");
}

export async function refreshCryptoDeposit(depositId: string) {
  return apiFetch<{
    ok: boolean;
    deposit_id: string;
    amount_btc: number;
    btc_cad_rate: number;
    expires_at: number;
    qr_data?: string;
  }>(`/api/billing/crypto/refresh/${encodeURIComponent(depositId)}`, {
    method: "POST",
  });
}

// ── Lightning Network Deposits ────────────────────────────────────────
export async function checkLightningEnabled(opts?: RequestInit) {
  return apiFetch<{
    ok: boolean;
    enabled: boolean;
    available?: boolean;
    reason?: string;
    node_alias?: string;
    node_id?: string;
    num_active_channels?: number;
    blockheight?: number;
    network?: string;
  }>("/api/billing/lightning/enabled", opts);
}

export async function createLightningDeposit(customerId: string, amountCad: number) {
  return apiFetch<{
    ok: boolean;
    deposit_id: string;
    bolt11: string;
    payment_hash: string;
    amount_sats: number;
    amount_btc: number;
    amount_cad: number;
    btc_cad_rate: number;
    expires_at: number;
  }>("/api/billing/lightning/deposit", {
    method: "POST",
    body: JSON.stringify({ customer_id: customerId, amount_cad: amountCad }),
  });
}

export async function checkLightningDeposit(depositId: string) {
  return apiFetch<{
    ok: boolean;
    deposit_id: string;
    status: string;
    amount_cad: number;
    amount_sats: number;
    amount_btc: number;
    payment_preimage?: string;
    paid_at?: number;
    credited_at?: number;
  }>(`/api/billing/lightning/deposit/${encodeURIComponent(depositId)}`);
}

export async function getLightningRate() {
  return apiFetch<{ ok: boolean; btc_cad: number; currency: string }>("/api/billing/lightning/rate");
}

/** A charge the bank stopped, waiting for the cardholder to verify it. */
export interface PendingVerification {
  stripe_intent_id: string;
  amount_cad: number;
  description: string;
  created_at: number;
  resume_url: string;
}

/**
 * Charges waiting on the cardholder — not failed, not complete.
 *
 * An off-session charge refused with `authentication_required` is stopped: no
 * retry completes it, because the bank is waiting for the person rather than
 * for us. Deliberately carries no `client_secret`; confirming needs one, and it
 * is fetched per intent by {@link resumePendingVerification}.
 */
export async function fetchPendingVerification(customerId: string) {
  return apiFetch<{
    ok: boolean;
    customer_id: string;
    pending: PendingVerification[];
    count: number;
    message: string;
  }>(`/api/v2/billing/pending-verification?customer_id=${encodeURIComponent(customerId)}`);
}

/**
 * The credential that lets this browser finish one challenge.
 *
 * POST because the response body contains a `client_secret`, which completes or
 * cancels a payment — not something to leave in a cacheable GET. The server
 * refuses anything that is not this customer's and not awaiting verification.
 */
export async function resumePendingVerification(stripeIntentId: string) {
  return apiFetch<{
    ok: boolean;
    resumable: boolean;
    client_secret: string;
    amount_cad: number;
    description: string;
    message: string;
  }>(
    `/api/v2/billing/pending-verification/${encodeURIComponent(stripeIntentId)}/resume`,
    { method: "POST" },
  );
}

export async function fetchWalletHistory(customerId: string, limit = 50) {
  return apiFetch<WalletHistoryPage>(
    `/api/billing/wallet/${encodeURIComponent(customerId)}/history?limit=${limit}`,
  );
}

/** One page of wallet history, newest first. */
export interface WalletHistoryPage {
  ok: boolean;
  customer_id: string;
  transactions: WalletTransaction[];
  /** Pass as `before` for the next, older page; null on the last page. */
  next_cursor: string | null;
  /** Every transaction on the wallet, for "21-40 of 134". */
  total: number;
}

export async function fetchWalletHistoryPage(
  customerId: string,
  { limit = 20, before }: { limit?: number; before?: string | null } = {},
) {
  const params = new URLSearchParams({ limit: String(limit) });
  if (before) params.set("before", before);
  return apiFetch<WalletHistoryPage>(
    `/api/billing/wallet/${encodeURIComponent(customerId)}/history?${params}`,
  );
}

export async function fetchUsageSummary(customerId: string) {
  return apiFetch<{
    ok: boolean; customer_id: string;
    job_count: number; total_gpu_hours: number; total_cost_cad: number;
    hosts_used: number; currency: string;
  }>(`/api/billing/usage/${encodeURIComponent(customerId)}`);
}

export async function fetchInvoices(customerId: string, limit = 12) {
  return apiFetch<{ ok: boolean; invoices: Invoice[]; count: number }>(
    `/api/billing/invoices/${encodeURIComponent(customerId)}?limit=${limit}`,
  );
}

export async function fetchUsageStatement(customerId: string, periodStart: number, periodEnd: number) {
  const params = new URLSearchParams({
    period_start: String(periodStart),
    period_end: String(periodEnd),
  });
  return apiFetch<{ ok: boolean; invoice: UsageStatement }>(
    `/api/billing/invoice/${encodeURIComponent(customerId)}?${params}`,
  );
}

export async function downloadInvoice(
  customerId: string,
  format: "csv" | "txt",
  periodStart: number,
  periodEnd: number,
  customerName = "",
) {
  const qs = new URLSearchParams({
    format,
    period_start: String(periodStart),
    period_end: String(periodEnd),
    customer_name: customerName,
  }).toString();
  const res = await fetch(
    `/api/billing/invoice/${encodeURIComponent(customerId)}/download?${qs}`,
    { credentials: "include" },
  );
  if (!res.ok) throw new ApiError(res.status, res.statusText);
  return res.blob();
}

export async function estimatePrice(data: {
  gpu_model: string; duration_hours: number;
}) {
  // Mirrors reputation.estimate_job_cost().
  return apiFetch<{
    ok: boolean; gpu_model: string; duration_hours: number;
    rate_cad_per_hour: number; gross_cost_cad: number; currency: string;
    host_tier: string;
    effective_cost_cad: number; savings_pct: number;
  }>("/api/pricing/estimate", { method: "POST", body: JSON.stringify(data) });
}

// ── Provider / Earnings ───────────────────────────────────────────────
export async function fetchProviderEarnings(providerId: string) {
  return apiFetch<{
    ok: boolean;
    earnings: {
      total_jobs: number;
      total_earned_cad: number;
      total_platform_cad: number;
      total_tax_cad: number;
      on_demand_earned_cad?: number;
    };
    recent_payouts: Payout[];
  }>(`/api/providers/${encodeURIComponent(providerId)}/earnings`);
}

export async function saveSellerProfile(data: {
  legal_name: string;
  address_line1: string;
  address_line2?: string;
  city: string;
  province: string;
  postal_code: string;
  country?: string;
  tax_id_kind: string;
  tax_id?: string;
  gst_hst_number?: string;
  accepted_terms: boolean;
}) {
  return apiFetch<{
    ok: boolean;
    provider_id: string;
    profile: ProviderAccount;
  }>("/api/providers/seller-profile", { method: "PUT", body: JSON.stringify(data) });
}

export async function registerProvider(data: {
  provider_id: string; email: string; provider_type?: string;
  corporation_name?: string; business_number?: string; province?: string; legal_name?: string;
  country?: string;
}) {
  return apiFetch<{
    ok: boolean; provider_id: string; stripe_account_id: string;
    onboarding_url: string; status: string;
  }>("/api/providers/register", { method: "POST", body: JSON.stringify(data) });
}

/** Stripe Connect AccountSession client_secret for embedded components (no charge). */
export async function createProviderAccountSession(providerId: string) {
  return apiFetch<{
    ok: boolean;
    client_secret: string;
    account_id: string;
    provider_id: string;
    expires_at?: number | null;
  }>(`/api/providers/${encodeURIComponent(providerId)}/account-session`, { method: "POST" });
}

/**
 * What Stripe currently requires before this provider can be paid.
 *
 * `GET /api/providers/{id}` has returned this since the "a provider deserves to
 * know why they are unpaid" fix, and `get_provider_account` hands the whole
 * object to the agent. The dashboard type dropped it, so the browser rendered
 * `status` alone — which the route's own comment calls out as insufficient:
 * *"`status` alone collapses 'we need your bank account' and 'we need a photo of
 * your ID' into `restricted`, which tells a provider nothing they can act on."*
 *
 * Entries in `currently_due` / `past_due` are Stripe's field **names** —
 * `external_account`, `individual.id_number`. Names, never values; no identity
 * document or bank number passes through here.
 */
export interface ProviderPayoutState {
  charges_enabled: boolean;
  payouts_enabled: boolean;
  currently_due: string[];
  past_due: string[];
  disabled_reason: string;
  /**
   * Whether Stripe was actually consulted. **Load-bearing.**
   *
   * When Stripe is unconfigured, the account has no id, or the retrieve failed,
   * every field above is its zero value — and an empty `currently_due` then
   * reads as "nothing outstanding, you are done" in exactly the case where
   * nothing was asked. Absent information must not present as good news on the
   * surface that tells someone why they are unpaid.
   */
  checked_live: boolean;
}

export interface ProviderAccount {
  stripe_connected?: boolean;
  provider_id: string;
  provider_type: string;
  status: string;
  corporation_name?: string;
  email: string;
  legal_name?: string;
  address_line1?: string;
  address_line2?: string;
  city?: string;
  postal_code?: string;
  country?: string;
  province?: string;
  tax_id_kind?: string;
  tax_id_last4?: string;
  gst_hst_number?: string;
  seller_profile_complete?: boolean;
  created_at: string;
  onboarded_at?: string;
  paypal?: { enabled: boolean; status: string; onboarded_at?: number };
  payouts?: ProviderPayoutState;
}

export async function fetchProvider(providerId: string) {
  return apiFetch<{ ok: boolean; provider: ProviderAccount }>(
    `/api/providers/${encodeURIComponent(providerId)}`,
  );
}

export async function fetchPayPalProvider(providerId: string) {
  return apiFetch<{
    ok: boolean;
    paypal_enabled: boolean;
    paypal: {
      provider_id: string;
      tracking_id?: string;
      status: string;
      onboarded_at?: number;
    };
  }>(`/api/providers/${encodeURIComponent(providerId)}/paypal`);
}

export async function startPayPalProviderOnboard(providerId: string) {
  return apiFetch<{
    ok: boolean;
    provider_id: string;
    onboarding_url: string;
    tracking_id: string;
    status: string;
  }>(`/api/providers/${encodeURIComponent(providerId)}/paypal/onboard`, { method: "POST" });
}

export async function refreshPayPalProvider(providerId: string) {
  return apiFetch<{
    ok: boolean;
    paypal: {
      provider_id: string;
      merchant_id?: string;
      status: string;
      payments_receivable?: boolean;
      onboarded_at?: number;
    };
  }>(`/api/providers/${encodeURIComponent(providerId)}/paypal/refresh`, { method: "POST" });
}

export async function disconnectStripeProvider(providerId: string) {
  return apiFetch<{ ok: boolean; provider_id: string; status: string }>(
    `/api/providers/${encodeURIComponent(providerId)}/stripe/disconnect`,
    { method: "POST" },
  );
}

export async function disconnectPayPalProvider(providerId: string) {
  return apiFetch<{ ok: boolean; paypal: { provider_id: string; status: string } }>(
    `/api/providers/${encodeURIComponent(providerId)}/paypal/disconnect`,
    { method: "POST" },
  );
}

/** A provider's Wise destination, as `wise_payouts.get_recipient_status` returns it. */
export interface ProviderWiseRecipient {
  target_currency: string;
  recipient_type: string;
  display_hint: string;
  status: string;
  payouts_enabled_after: string | null;
  updated_at: string | null;
  /** False while the cool-off after a destination change still holds payouts. */
  payable: boolean;
}

export interface ProviderWiseStatus {
  /** The platform's Wise kill switch: off means nothing is sent, earnings stay queued. */
  enabled: boolean;
  /** Providers may set a Wise email destination themselves; otherwise support links one. */
  self_service: boolean;
  /** Providers may enter their bank details themselves, in a form Wise defines. */
  bank_details?: boolean;
  recipient: ProviderWiseRecipient | null;
  queued_micros: number;
  queued_cad: number;
  queued_jobs: number;
  minimum_payout_cad: number;
  currencies: string[];
  latest_payout: {
    id: number;
    amount_micros: number;
    target_currency: string;
    status: string;
    created_at: string;
    sent_at: string | null;
  } | null;
}

// ── Provider balance and withdrawals (billing/provider_payouts.py) ──

export type PayoutMethod = "stripe" | "wise";

export interface ProviderWithdrawal {
  id: number;
  provider_id: string;
  rail: PayoutMethod;
  currency: string;
  amount_micros: number;
  amount_cad: number;
  earnings_micros: number;
  adjustments_micros: number;
  split_count: number;
  /** held: first-withdrawal wait; review: an admin checks it; processing: money moving. */
  status: "held" | "review" | "processing" | "paid" | "cancelled";
  hold_until: string | null;
  review_reason: string;
  requested_by: string;
  approved_by: string;
  approved_at: string | null;
  stripe_transfer_id: string | null;
  error: string;
  created_at: string;
  updated_at: string;
  paid_at: string | null;
}

export interface BalanceEarning {
  job_id: string;
  earned_at: string;
  charged_micros: number;
  platform_fee_micros: number;
  earnings_micros: number;
  held: boolean;
  held_reason: string;
}

export interface ProviderBalance {
  currency: string;
  available_micros: number;
  available_cad: number;
  earnings_micros: number;
  deductions_micros: number;
  jobs: number;
  held_micros: number;
  held_cad: number;
  held_jobs: number;
  lifetime_micros: number;
  paid_micros: number;
  minimum_micros: number;
  minimum_cad: number;
  can_withdraw: boolean;
  auto_withdraw: boolean;
  payout_method: "" | PayoutMethod;
  methods: Record<PayoutMethod, { ready: boolean; note: string }>;
  open_withdrawal: ProviderWithdrawal | null;
  withdrawals: ProviderWithdrawal[];
  earnings?: BalanceEarning[];
}

export interface WithdrawalStatement {
  withdrawal: ProviderWithdrawal;
  provider: {
    provider_id: string;
    legal_name: string;
    email: string;
    province: string;
    gst_hst_number: string;
  };
  jobs: {
    job_id: string;
    job_name: string;
    host_id: string | null;
    earned_at: string;
    charged_micros: number;
    platform_fee_micros: number;
    platform_fee_pct: number;
    earnings_micros: number;
  }[];
  deductions: {
    amount_micros: number;
    reason: string;
    job_id: string | null;
    note: string;
    created_at: string;
  }[];
  totals: {
    charged_micros: number;
    platform_fee_micros: number;
    earnings_micros: number;
    deductions_micros: number;
    paid_micros: number;
  };
  method: PayoutMethod;
  reference: string;
}

export async function fetchProviderBalance(providerId: string) {
  return apiFetch<{ ok: boolean; balance: ProviderBalance }>(
    `/api/providers/${encodeURIComponent(providerId)}/balance`,
  );
}

export async function updatePayoutSettings(
  providerId: string,
  body: { auto_withdraw?: boolean; payout_method?: "" | PayoutMethod },
) {
  return apiFetch<{ ok: boolean; balance: ProviderBalance }>(
    `/api/providers/${encodeURIComponent(providerId)}/payout-settings`,
    { method: "PATCH", body: JSON.stringify(body) },
  );
}

export async function requestWithdrawal(providerId: string, method: PayoutMethod) {
  return apiFetch<{ ok: boolean; withdrawal: ProviderWithdrawal }>(
    `/api/providers/${encodeURIComponent(providerId)}/withdrawals`,
    { method: "POST", body: JSON.stringify({ method }) },
  );
}

export async function cancelWithdrawal(providerId: string, withdrawalId: number) {
  return apiFetch<{ ok: boolean; withdrawal: ProviderWithdrawal }>(
    `/api/providers/${encodeURIComponent(providerId)}/withdrawals/${withdrawalId}/cancel`,
    { method: "POST" },
  );
}

export async function fetchWithdrawalStatement(providerId: string, withdrawalId: number) {
  return apiFetch<{ ok: boolean; statement: WithdrawalStatement }>(
    `/api/providers/${encodeURIComponent(providerId)}/withdrawals/${withdrawalId}/statement`,
  );
}

export interface HeldEarning {
  job_id: string;
  provider_id: string;
  customer_id: string;
  earnings_micros: number;
  charged_micros: number;
  /** Whose fault the job's failure was, as far as the platform could tell. */
  fault: "host" | "unknown" | string;
  created_at: string;
}

export async function fetchAdminWithdrawals(status?: ProviderWithdrawal["status"]) {
  const query = status ? `?status=${encodeURIComponent(status)}` : "";
  return apiFetch<{ ok: boolean; withdrawals: ProviderWithdrawal[] }>(`/api/admin/withdrawals${query}`);
}

export async function approveWithdrawal(withdrawalId: number) {
  return apiFetch<{ ok: boolean; withdrawal: ProviderWithdrawal }>(
    `/api/admin/withdrawals/${withdrawalId}/approve`,
    { method: "POST" },
  );
}

export async function rejectWithdrawal(withdrawalId: number, reason: string) {
  return apiFetch<{ ok: boolean; withdrawal: ProviderWithdrawal }>(
    `/api/admin/withdrawals/${withdrawalId}/reject`,
    { method: "POST", body: JSON.stringify({ reason }) },
  );
}

export async function fetchAdminHeldEarnings() {
  return apiFetch<{ ok: boolean; held: HeldEarning[] }>("/api/admin/held-earnings");
}

export async function resolveHeldEarning(jobId: string, decision: "pay" | "forfeit") {
  return apiFetch<{ ok: boolean; rows: number }>(
    `/api/admin/held-earnings/${encodeURIComponent(jobId)}/${decision}`,
    { method: "POST" },
  );
}

export async function setProviderPayoutMinimum(providerId: string, minimumCad: string | null) {
  return apiFetch<{ ok: boolean; balance: ProviderBalance }>(
    `/api/admin/providers/${encodeURIComponent(providerId)}/payout-minimum`,
    { method: "PUT", body: JSON.stringify({ minimum_cad: minimumCad }) },
  );
}

export async function fetchWiseProvider(providerId: string) {
  return apiFetch<{ ok: boolean; wise: ProviderWiseStatus }>(
    `/api/providers/${encodeURIComponent(providerId)}/wise`,
  );
}

export async function setWiseEmailRecipient(
  providerId: string,
  body: { email: string; currency: string; account_holder_name: string },
) {
  return apiFetch<{ ok: boolean; recipient: ProviderWiseRecipient; changed: boolean }>(
    `/api/providers/${encodeURIComponent(providerId)}/wise/recipient`,
    { method: "POST", body: JSON.stringify(body) },
  );
}

export async function disconnectWiseProvider(providerId: string) {
  return apiFetch<{ ok: boolean }>(
    `/api/providers/${encodeURIComponent(providerId)}/wise/disconnect`,
    { method: "POST" },
  );
}

/** One input in Wise's account-requirements form (`wise_payouts._clean_requirements`). */
export interface WiseRequirementField {
  key: string;
  name: string;
  /** "text", "select", "radio", "date"; anything else is shown as text. */
  type: string;
  required: boolean;
  /** Changing this field can change the form: ask Wise for the fields again. */
  refreshRequirementsOnChange: boolean;
  displayFormat: string | null;
  example: string | null;
  minLength: number | null;
  maxLength: number | null;
  validationRegexp: string | null;
  valuesAllowed: { key: string; name: string }[] | null;
}

export interface WiseRequirementType {
  /** How the account is identified at Wise, e.g. "iban", "sort_code", "aba". */
  type: string;
  title: string;
  usageInfo: string | null;
  fields: { name: string; group: WiseRequirementField[] }[];
}

export interface WiseBankRequirements {
  currency: string;
  types: WiseRequirementType[];
}

/** A field Wise refused, keyed by Wise's `path`. */
export interface WiseFieldError {
  path: string;
  code: string;
  message: string;
}

/** `lang` asks Wise for its field names in that language ("en" or "fr"); Wise answers in English otherwise. */
export async function fetchWiseBankRequirements(providerId: string, currency: string, lang?: string) {
  const query = new URLSearchParams({ currency });
  if (lang) query.set("lang", lang);
  return apiFetch<{ ok: boolean } & WiseBankRequirements>(
    `/api/providers/${encodeURIComponent(providerId)}/wise/bank-requirements?${query.toString()}`,
  );
}

export async function refreshWiseBankRequirements(
  providerId: string,
  body: { currency: string; type: string; account_holder_name?: string; details: Record<string, string>; lang?: string },
) {
  return apiFetch<{ ok: boolean } & WiseBankRequirements>(
    `/api/providers/${encodeURIComponent(providerId)}/wise/bank-requirements`,
    { method: "POST", body: JSON.stringify(body) },
  );
}

export async function setWiseBankRecipient(
  providerId: string,
  body: { currency: string; type: string; account_holder_name: string; details: Record<string, string>; lang?: string },
) {
  return apiFetch<{ ok: boolean; recipient: ProviderWiseRecipient; changed: boolean }>(
    `/api/providers/${encodeURIComponent(providerId)}/wise/bank-recipient`,
    { method: "POST", body: JSON.stringify(body) },
  );
}

// ── Wise payouts, platform admin (api/routes/wise.py) ──

export interface WiseRailStatus {
  configured: boolean;
  enabled: boolean;
  environment: string;
  auto_fund: boolean;
  min_payout_cad: number;
  max_payout_cad: number;
  daily_cap_cad: number;
  cooloff_hours: number;
  email_recipients: boolean;
  bank_details?: boolean;
  target_currencies: string[];
  payouts: Record<string, { count: number; cad: number }>;
  balance_cad?: number;
  committed_cad?: number;
  top_up_needed_cad?: number;
  top_up_needed_if_all_approved_cad?: number;
  balance_error?: string;
}

export interface WisePayout {
  id: number;
  provider_id: string;
  source_currency: string;
  amount_micros: number;
  amount_cad: number;
  split_count: number;
  target_currency: string;
  wise_transfer_id: number | null;
  status: string;
  wise_state: string | null;
  fee_micros: number | null;
  target_amount: string | null;
  approved_by: string | null;
  approved_at: string | null;
  attempt_count: number;
  error: string | null;
  created_at: string;
  updated_at: string;
  sent_at: string | null;
}

export async function fetchAdminWiseStatus() {
  return apiFetch<{ ok: boolean; wise: WiseRailStatus }>("/api/admin/wise/status");
}

export async function fetchAdminWisePayouts(status?: string) {
  const query = status ? `?status=${encodeURIComponent(status)}` : "";
  return apiFetch<{ ok: boolean; payouts: WisePayout[] }>(`/api/admin/wise/payouts${query}`);
}

export async function batchAdminWisePayouts() {
  return apiFetch<{ ok: boolean; created: number[]; skipped?: Record<string, string> }>(
    "/api/admin/wise/payouts/batch",
    { method: "POST" },
  );
}

export async function approveAdminWisePayout(payoutId: number) {
  return apiFetch<{ ok: boolean; payout: WisePayout }>(
    `/api/admin/wise/payouts/${payoutId}/approve`,
    { method: "POST" },
  );
}

export async function rejectAdminWisePayout(payoutId: number, reason: string) {
  return apiFetch<{ ok: boolean; payout: WisePayout }>(
    `/api/admin/wise/payouts/${payoutId}/reject`,
    { method: "POST", body: JSON.stringify({ reason }) },
  );
}

export async function releaseAdminWisePayout(payoutId: number, confirmNoTransfer = false) {
  return apiFetch<{ ok: boolean; payout: WisePayout }>(
    `/api/admin/wise/payouts/${payoutId}/release`,
    { method: "POST", body: JSON.stringify({ confirm_no_transfer: confirmNoTransfer }) },
  );
}

export async function syncAdminWisePayout(payoutId: number) {
  return apiFetch<{ ok: boolean; payout: WisePayout }>(
    `/api/admin/wise/payouts/${payoutId}/sync`,
    { method: "POST" },
  );
}

export async function linkAdminWiseRecipient(providerId: string, recipientId: number) {
  return apiFetch<{ ok: boolean; recipient: ProviderWiseRecipient; changed: boolean }>(
    `/api/admin/wise/providers/${encodeURIComponent(providerId)}/recipient`,
    { method: "POST", body: JSON.stringify({ recipient_id: recipientId }) },
  );
}

export async function resumeOnboarding(providerId: string) {
  return apiFetch<{
    ok: boolean; provider_id: string; onboarding_url?: string; status: string; message?: string;
  }>(`/api/providers/${encodeURIComponent(providerId)}/resume-onboarding`, { method: "POST" });
}

export async function abandonOnboarding(providerId: string) {
  return apiFetch<{
    ok: boolean; provider_id: string; status: string;
  }>(`/api/providers/${encodeURIComponent(providerId)}/abandon-onboarding`, { method: "POST" });
}

export async function createPayPalMarketplaceOrder(
  customerId: string,
  providerId: string,
  jobId: string,
  amountCad: number,
) {
  return apiFetch<{
    ok: boolean;
    order_id: string;
    provider_id: string;
    job_id: string;
    amount_cad: number;
    platform_share_cad: number;
    provider_share_cad: number;
  }>("/api/billing/paypal/marketplace/create-order", {
    method: "POST",
    body: JSON.stringify({
      customer_id: customerId,
      provider_id: providerId,
      job_id: jobId,
      amount_cad: amountCad,
    }),
  });
}

export async function capturePayPalMarketplaceOrder(
  customerId: string,
  providerId: string,
  orderId: string,
) {
  return apiFetch<{
    ok: boolean;
    order_id: string;
    job_id: string;
    provider_id: string;
    capture_id: string;
    amount_cad: number;
    platform_share_cad: number;
    provider_share_cad: number;
    gst_hst_cad: number;
  }>("/api/billing/paypal/marketplace/capture-order", {
    method: "POST",
    body: JSON.stringify({
      customer_id: customerId,
      provider_id: providerId,
      order_id: orderId,
    }),
  });
}

export async function fetchGstThreshold(providerId: string) {
  return apiFetch<{
    ok: boolean; provider_id: string; total_revenue_cad: number;
    threshold_cad: number; must_register: boolean; period_months: number;
  }>(`/api/billing/gst-threshold/${encodeURIComponent(providerId)}`);
}

// ── Marketplace ───────────────────────────────────────────────────────
export async function fetchMarketplace() {
  // No `ok` envelope: this legacy top-level route returns its payload
  // directly. Declaring one made `res.ok` `undefined` — harmless only
  // because nothing gates on it, which is not a reason to keep it wrong.
  return apiFetch<{ listings: MarketplaceListing[] }>("/marketplace");
}

export async function searchMarketplace(params: Record<string, string>) {
  const qs = new URLSearchParams(params).toString();
  return apiFetch<{ ok: boolean; listings: MarketplaceListing[] }>(
    `/marketplace/search?${qs}`,
  );
}

// ── Telemetry ─────────────────────────────────────────────────────────
export async function fetchTelemetry() {
  return apiFetch<{ ok: boolean; hosts: Record<string, TelemetrySnapshot>; count: number }>(
    "/api/telemetry/all",
  );
}

// ── Pricing ───────────────────────────────────────────────────────────
export async function fetchPricingReference() {
  const res = await apiFetch<{
    ok: boolean;
    reference?: PricingReference[];
    pricing?: Record<string, {
      base_rate_cad?: number;
      cad_per_hour?: number;
    }>;
  }>("/api/pricing/reference");

  if (Array.isArray(res.reference)) {
    return { ok: res.ok, reference: res.reference };
  }

  const reference = Object.entries(res.pricing || {}).map(([gpuModel, pricing]) => ({
    gpu_model: gpuModel,
    on_demand_cad:
      typeof pricing?.base_rate_cad === "number"
        ? pricing.base_rate_cad
        : Number(pricing?.cad_per_hour ?? 0),
  }));

  return { ok: res.ok, reference };
}

// ── Reputation ────────────────────────────────────────────────────────
export async function fetchLeaderboard() {
  return apiFetch<{ ok: boolean; leaderboard: ReputationEntry[] }>(
    "/api/reputation/leaderboard?limit=20",
  );
}

export async function fetchReputation(entityId: string) {
  return apiFetch<{ ok: boolean; reputation: ReputationEntry }>(
    `/api/reputation/${encodeURIComponent(entityId)}`,
  );
}

export async function fetchReputationBreakdown(entityId: string) {
  return apiFetch<{
    ok: boolean;
    total_score: number;
    breakdown: { jobs_completed: number; uptime_bonus: number; penalties: number; decay: number };
  }>(`/api/reputation/${encodeURIComponent(entityId)}/breakdown`);
}

export async function fetchReputationHistory(entityId: string) {
  return apiFetch<{ ok: boolean; events: { event_type: string; delta: number; timestamp: string; description?: string }[] }>(
    `/api/reputation/${encodeURIComponent(entityId)}/history?limit=50`,
  );
}

export interface ReputationMilestone {
  id: string;
  title: string;
  description: string;
  icon: string;
  points: number;
  current: number;
  target: number;
  unlocks: string;
  cta?: string | null;
  status: "locked" | "claimable" | "claimed";
}

export interface ReputationJourney {
  ok: boolean;
  milestones: ReputationMilestone[];
  claimable_count: number;
  completed_count: number;
  total_count: number;
}

/**
 * The caller's own reputation score and tier.
 *
 * Was a raw `fetch("/api/reputation/me")` on the reputation page. That skips
 * `apiFetch`'s **401 refresh-and-retry**, so an expired access token made the
 * promise reject, `myRep` stay null, and `finalScore = myRep?.final_score ?? 0`
 * render **"0 points"** — while the leaderboard and history on the same page,
 * which do go through `apiFetch`, refreshed and showed correct data.
 *
 * A user with a stale token saw a working page telling them they had no
 * reputation.
 */
export interface MyReputation {
  ok: boolean;
  entity_id?: string;
  entity_type?: string;
  tier?: string;
  final_score?: number;
  score?: number;
  activity_points?: number;
  days_active?: number;
  jobs_completed?: number;
  jobs_failed_host?: number;
  jobs_failed_user?: number;
  uptime_pct?: number;
  last_activity_at?: number;
}

export function fetchMyReputation() {
  return apiFetch<MyReputation>("/api/reputation/me");
}

export async function fetchReputationJourney() {
  return apiFetch<ReputationJourney>("/api/reputation/me/journey");
}

export async function claimReputationMilestones() {
  return apiFetch<{
    ok: boolean;
    newly_granted: { id: string; title: string; points: number }[];
    milestones: ReputationMilestone[];
    claimable_count: number;
    completed_count: number;
    total_count: number;
    final_score?: number;
    tier?: string;
  }>("/api/reputation/me/claim", { method: "POST" });
}

/**
 * One rung of the trust ladder, as `GET /api/trust-tiers` actually sends it.
 *
 * The previous declaration was a `Record<string, {min_score, requirements}>`.
 * The route returns a **list**, and has never sent either of those fields — it
 * sends `threshold` and `unlock_requirements`. The dashboard's
 * `Object.entries()` therefore walked an array, rendered the **index** as each
 * tier's name, and printed "Min Score: 0" with no requirements on every card.
 * `?? 0` and `|| []` kept it silent.
 *
 * `unlock_requirements` is a **string**, not a list — renaming the dead
 * `requirements` field without noticing that would have turned a quiet blank
 * into a `.map is not a function` crash.
 *
 * Pinned by `tests/test_trust_tiers_shape_matches_the_browser.py`.
 */
export interface TrustTier {
  tier: string;
  threshold: number;
  search_boost: number;
  /** Fraction, not percent: 0.20 is a 20% commission, the same at every tier. */
  platform_commission: number;
  description: string;
  unlock_requirements: string;
}

export async function fetchTrustTiers() {
  return apiFetch<{ ok: boolean; tiers: TrustTier[] }>("/api/trust-tiers");
}

// ── Analytics ─────────────────────────────────────────────────────────
export async function fetchAnalytics(params?: Record<string, string>) {
  const qs = params ? `?${new URLSearchParams(params).toString()}` : "";
  return apiFetch(`/api/analytics/usage${qs}`);
}

export interface EnhancedAnalytics {
  ok: boolean;
  days: number;
  role: "admin" | "provider" | "customer";
  customer_id: string;
  provider_id: string;
  cost_per_hour_trend: { date: string; cost_per_hour: number; gpu_hours: number; spend: number }[];
  cumulative_spend: { date: string; total: number }[];
  duration_histogram: { bucket: string; count: number; total_cost: number }[];
  daily_gpu_hours: { date: string; hours: number }[];
  hourly_heatmap: { dow: number; hour: number; count: number }[];
  top_entities: { entity: string; job_count: number; total_cost: number; gpu_hours: number }[];
  gpu_performance: {
    gpu_model: string; jobs: number; avg_util: number; avg_duration_min: number;
    total_cost: number; gpu_hours: number; avg_cost_per_hour: number;
  }[];
  provider_daily?: { date: string; jobs_served: number; total_revenue: number; avg_util: number }[];
  provider_summary?: {
    total_jobs_served: number; total_revenue: number;
    total_gpu_hours: number; avg_util: number;
  };
  wallet_activity: { date: string; tx_type: string; total_amount: number; tx_count: number }[];
  peak_days: { date: string; jobs: number; gpu_hours: number; spend: number; avg_util: number }[];
}

export async function fetchEnhancedAnalytics(days = 30) {
  return apiFetch<EnhancedAnalytics>(`/api/analytics/enhanced?days=${days}`);
}

// ── Instance Detail ───────────────────────────────────────────────────
export async function fetchInstance(instanceId: string) {
  const res = await apiFetch<{ ok: boolean; instance: Instance }>(`/instance/${encodeURIComponent(instanceId)}`);
  if (res.instance) normalizeInstance(res.instance);
  return res;
}

export async function fetchInstanceLogs(instanceId: string, limit = 100) {
  return apiFetch<{ ok: boolean; instance_id: string; logs: InstanceLog[]; total: number }>(
    `/instances/${encodeURIComponent(instanceId)}/logs?limit=${limit}`,
  );
}

export function createInstanceLogStream(instanceId: string): EventSource {
  return new EventSource(`/instances/${encodeURIComponent(instanceId)}/logs/stream`, { withCredentials: true });
}

/** Take the front of the line after a host failure: a new rental on another machine. */
export async function relaunchInstance(instanceId: string) {
  return apiFetch<{ ok: boolean; job_id: string; replayed: boolean }>(
    `/instances/${encodeURIComponent(instanceId)}/relaunch`,
    { method: "POST" },
  );
}

export async function requeueInstance(instanceId: string) {
  return apiFetch<{ ok: boolean; instance: Instance }>(`/instance/${encodeURIComponent(instanceId)}/requeue`, {
    method: "POST",
  });
}

// ── Host Detail ───────────────────────────────────────────────────────
export async function fetchHost(hostId: string) {
  return apiFetch<{ ok: boolean; host: Host; evidence: HostEvidence | null }>(
    `/api/hosts/${encodeURIComponent(hostId)}`,
  );
}

export async function fetchHostEvidence(hostId: string) {
  return apiFetch<{ ok: boolean } & HostEvidence>(
    `/api/v2/hosts/${encodeURIComponent(hostId)}/evidence`,
  );
}

export async function deleteHost(hostId: string) {
  return apiFetch<{ ok: boolean; removed: string }>(`/api/hosts/${encodeURIComponent(hostId)}`, {
    method: "DELETE",
  });
}

export async function fetchComputeScore(hostId: string) {
  return apiFetch<{ ok: boolean; host_id: string; score: number }>(
    `/compute-score/${encodeURIComponent(hostId)}`,
  );
}

export async function fetchSlaStatus(hostId: string) {
  return apiFetch<{ ok: boolean; uptime_30d_pct: number; monthly_record: Record<string, unknown> }>(
    `/api/sla/${encodeURIComponent(hostId)}`,
  );
}

// `status` is always present now. It used not to be: the route returned
// `status` only when the host had *no* verification record, and `verification`
// (with no `status`) when it did — so the badge on the host page read
// `undefined` for exactly the hosts that were verified. This type described the
// empty branch, which is why TypeScript enforced the broken shape instead of
// catching it.
export async function fetchVerificationStatus(hostId: string) {
  return apiFetch<{
    ok: boolean;
    host_id: string;
    status: string;
    overall_score?: number;
    verified_at?: number | null;
    last_check_at?: number | null;
    next_check_at?: number | null;
  }>(`/api/verify/${encodeURIComponent(hostId)}/status`);
}

// ── Verification Admin ────────────────────────────────────────────────
export async function fetchVerifiedHosts() {
  return apiFetch<{
    ok: boolean;
    count: number;
    hosts: VerifiedHost[];
  }>("/api/verified-hosts");
}

export async function approveHost(hostId: string, notes?: string) {
  const qs = notes ? `?notes=${encodeURIComponent(notes)}` : "";
  return apiFetch<{ ok: boolean; status: string }>(`/api/verify/${encodeURIComponent(hostId)}/approve${qs}`, {
    method: "POST",
  });
}

export async function rejectHost(hostId: string, reason?: string) {
  const qs = reason ? `?reason=${encodeURIComponent(reason)}` : "";
  return apiFetch<{ ok: boolean; status: string }>(`/api/verify/${encodeURIComponent(hostId)}/reject${qs}`, {
    method: "POST",
  });
}

// ── Transparency ──────────────────────────────────────────────────────
export async function fetchTransparencyReport(months = 12) {
  return apiFetch<{
    ok: boolean;
    period_months: number;
    summary: {
      requests_received: number;
      complied: number;
      challenged: number;
      pending: number;
      by_type: Record<string, number>;
      by_requesting_country: Record<string, number>;
    };
  }>(`/api/transparency/report?months=${months}`);
}

// ── Launch rate ───────────────────────────────────────────────────────
/** One GPU type's rate today in the live price book, and the machines it can be rented as a whole (`GET /api/pricing/launch-rate`). */
export interface LaunchRate {
  ok: boolean;
  currency: string;
  gpu_model: string;
  mode: string;
  vram_gb: number;
  form_factor: string;
  high_frequency: boolean;
  gpu_type_id: number;
  tier: string;
  price_book_version: number;
  unit_amount_micros: number;
  rate_per_gpu_cad: number;
  whole_machines: { host_id: string; num_gpus: number; region: string; available: boolean }[];
}

export async function fetchLaunchRate(gpu_model: string, mode = "on_demand", vram_gb?: number) {
  const qs = new URLSearchParams({ gpu_model, mode });
  if (vram_gb) qs.set("vram_gb", String(vram_gb));
  return apiFetch<LaunchRate>(`/api/pricing/launch-rate?${qs}`);
}

export async function fetchPricingRates(params: {
  gpu_model: string;
  vram_gb?: number;
  mode?: string;
  num_gpus?: number;
  max_rate_micros?: number;
  whole_machine?: boolean;
}) {
  const qs = new URLSearchParams({
    gpu_model: params.gpu_model,
    mode: params.mode || "on_demand",
    num_gpus: String(params.num_gpus || 1),
  });
  if (params.vram_gb) qs.set("vram_gb", String(params.vram_gb));
  if (params.max_rate_micros) qs.set("max_rate_micros", String(params.max_rate_micros));
  if (params.whole_machine) qs.set("whole_machine", "true");
  return apiFetch<{
    ok: boolean;
    currency: string;
    gpu_model: string;
    vram_gb: number;
    pricing_mode: string;
    num_gpus: number;
    whole_machine: boolean;
    base_rate_cad: number;
    effective_rate_per_gpu: number;
    total_per_hour: number;
    price_book_version: number;
    tax_collection: "credit_deposit";
    tax_rate: null;
    tax_description: string;
    tax_amount: null;
    total_with_tax: null;
  }>(`/api/pricing/rates?${qs.toString()}`);
}

// ── Password Reset ────────────────────────────────────────────────────
/** Email address or username. The answer is the same whether or not an account matched. */
export async function requestPasswordReset(identifier: string) {
  return apiFetch<{ ok: boolean; message: string }>("/api/auth/password-reset", {
    method: "POST",
    body: JSON.stringify({ identifier: identifier.trim() }),
  });
}

export async function confirmPasswordReset(token: string, newPassword: string) {
  return apiFetch<{ ok: boolean; message: string }>("/api/auth/password-reset/confirm", {
    method: "POST",
    body: JSON.stringify({ token, new_password: newPassword }),
  });
}

// ── Change Password ───────────────────────────────────────────────────
export async function changePassword(currentPassword: string, newPassword: string) {
  return apiFetch<{ ok: boolean; message: string }>("/api/auth/change-password", {
    method: "POST",
    body: JSON.stringify({ current_password: currentPassword, new_password: newPassword }),
  });
}

// ── Account Deletion ──────────────────────────────────────────────────
export type PrivacyDeletionStatus = {
  request_id: string;
  state: string;
  deadline_at: string;
  created_at: string;
  updated_at: string;
  completed_at?: string | null;
  last_error?: string | null;
  sinks: Array<{
    sink: string;
    status: string;
    attempt_count: number;
    deadline_at: string;
    last_error?: string | null;
    evidence: Record<string, unknown>;
    updated_at: string;
    completed_at?: string | null;
  }>;
};

export async function deleteAccount(idempotencyKey: string) {
  return apiFetch<{
    ok: boolean;
    request_id: string;
    state: string;
    deadline_at: string;
    status_token: string;
    already_existed: boolean;
    message: string;
  }>("/api/auth/me", {
    method: "DELETE",
    headers: { "Idempotency-Key": idempotencyKey },
  });
}

export async function fetchAccountDeletionStatus(
  requestId: string,
  statusToken: string,
) {
  return apiFetch<{ ok: boolean; deletion: PrivacyDeletionStatus }>(
    `/api/v2/privacy/erase/${encodeURIComponent(requestId)}`,
    { headers: { "X-Deletion-Status-Token": statusToken } },
  );
}

// ── MFA / Two-Factor Authentication ───────────────────────────────────

export interface MfaMethod {
  id: number;
  type: string;
  enabled: boolean;
  device_name?: string;
  phone_number?: string;
  created_at: number;
}

export interface MfaStatusResponse {
  ok: boolean;
  mfa_enabled: boolean;
  /** False when Twilio is not configured server-side, hide/disable the SMS option. */
  sms_available?: boolean;
  methods: MfaMethod[];
  backup_codes_remaining: number;
}

export async function fetchMfaMethods() {
  return apiFetch<MfaStatusResponse>("/api/auth/mfa/methods");
}

// TOTP
export async function setupTotp() {
  return apiFetch<{ ok: boolean; secret: string; provisioning_uri: string; method_id: number }>(
    "/api/auth/mfa/totp/setup", { method: "POST" },
  );
}

export async function verifyTotp(code: string, methodId?: number) {
  return apiFetch<{ ok: boolean; message: string; backup_codes?: string[] }>(
    "/api/auth/mfa/totp/verify",
    { method: "POST", body: JSON.stringify({ code, method_id: methodId }) },
  );
}

export async function disableTotp() {
  return apiFetch<{ ok: boolean }>("/api/auth/mfa/totp", { method: "DELETE" });
}

// SMS
export async function setupSms(phoneNumber: string) {
  return apiFetch<{ ok: boolean; message: string }>(
    "/api/auth/mfa/sms/setup",
    { method: "POST", body: JSON.stringify({ phone_number: phoneNumber }) },
  );
}

export async function verifySms(code: string) {
  return apiFetch<{ ok: boolean; message: string; backup_codes?: string[] }>(
    "/api/auth/mfa/sms/verify",
    { method: "POST", body: JSON.stringify({ code }) },
  );
}

export async function disableSms() {
  return apiFetch<{ ok: boolean }>("/api/auth/mfa/sms", { method: "DELETE" });
}

// Passkeys (WebAuthn)
export async function passkeyRegisterOptions(deviceName: string) {
  return apiFetch<{ ok: boolean; options: Record<string, unknown>; state_id: string }>(
    "/api/auth/mfa/passkey/register-options",
    { method: "POST", body: JSON.stringify({ device_name: deviceName }) },
  );
}

export async function passkeyRegisterComplete(stateId: string, credential: Record<string, unknown>) {
  return apiFetch<{ ok: boolean; message: string; method_id: number; device_name: string; backup_codes?: string[] }>(
    "/api/auth/mfa/passkey/register-complete",
    { method: "POST", body: JSON.stringify({ state_id: stateId, credential }) },
  );
}

export async function deletePasskey(methodId: number) {
  return apiFetch<{ ok: boolean; message: string }>(
    "/api/auth/mfa/passkey/delete",
    { method: "POST", body: JSON.stringify({ method_id: methodId }) },
  );
}

export async function passkeyAuthenticateOptions(challengeId: string) {
  return apiFetch<{ ok: boolean; options: Record<string, unknown>; state_id: string }>(
    "/api/auth/mfa/passkey/authenticate-options",
    { method: "POST", body: JSON.stringify({ challenge_id: challengeId }) },
  );
}

export async function passkeyAuthenticateComplete(stateId: string, credential: Record<string, unknown>) {
  return apiFetch<{
    ok: boolean;
    access_token?: string;
    token_type?: string;
    expires_in?: number;
    user?: { user_id: string; email: string; name: string; role: string; is_admin?: boolean; customer_id: string; provider_id?: string };
  }>("/api/auth/mfa/passkey/authenticate-complete", {
    method: "POST",
    body: JSON.stringify({ state_id: stateId, credential }),
  });
}

// MFA Login verification
export async function verifyMfaLogin(challengeId: string, method: string, code: string) {
  return apiFetch<{
    ok: boolean;
    access_token?: string;
    token_type?: string;
    expires_in?: number;
    user?: { user_id: string; email: string; name: string; role: string; is_admin?: boolean; customer_id: string; provider_id?: string };
  }>("/api/auth/mfa/verify", {
    method: "POST",
    body: JSON.stringify({ challenge_id: challengeId, method, code }),
  });
}

export async function sendMfaSms(challengeId: string) {
  return apiFetch<{ ok: boolean; message: string }>(
    "/api/auth/mfa/sms/send",
    { method: "POST", body: JSON.stringify({ challenge_id: challengeId }) },
  );
}

// Backup codes
export async function regenerateBackupCodes() {
  return apiFetch<{ ok: boolean; backup_codes: string[] }>(
    "/api/auth/mfa/backup-codes/regenerate",
    { method: "POST" },
  );
}

export async function disableAllMfa() {
  return apiFetch<{ ok: boolean }>("/api/auth/mfa/all", { method: "DELETE" });
}

// ── OAuth Clients ─────────────────────────────────────────────────────
export async function createOAuthClient(
  clientName: string,
  scopes: string[],
  grantTypes: string[] = ["client_credentials"],
) {
  return apiFetch<{
    ok: boolean;
    client: OAuthClientInfo & { client_secret?: string };
    client_secret?: string;
  }>(
    "/api/oauth/clients",
    {
      method: "POST",
      body: JSON.stringify({
        client_name: clientName,
        client_type: "confidential",
        redirect_uris: [],
        grant_types: grantTypes,
        scopes,
      }),
    },
  );
}

export interface McpQuickConnect {
  ok: boolean;
  client_id: string;
  /** Only present when the key was just minted. Keys are stored as a hash, so
   * an existing key can never be shown again — null means "already in use". */
  access_token: string | null;
  key_id: string | null;
  /** Masked form, e.g. `xcel_ai_…HfQ8`, safe to display at any time. */
  key_prefix: string | null;
  /** True once the key has authenticated a real request, i.e. it is live in
   * someone's agent config and replacing it would break that setup. */
  in_use: boolean;
  /** ISO 8601, or null when the key has never authenticated a request. */
  last_used_at: string | null;
  /** Always null: agent keys do not expire, they are revoked. */
  expires_in: number | null;
  scopes: string[];
  /** The choice in force for this key; "write" when nobody has chosen. */
  permission_preset?: McpPermissionPreset;
  /** What Read and Write stand for. `write` is everything Custom may tick. */
  permission_presets?: { read: string[]; write: string[] };
  /** Permissions this key holds that no tab offers: each was granted on the
   * approval page. They can be removed here, never added. */
  approved_extras?: string[];
  mcp_url: string;
  api_url: string;
}

export type McpPermissionPreset = "read" | "write" | "custom";

/** One request an agent made for permissions its key lacks. */
export interface McpPermissionRequest {
  code: string;
  status: "pending" | "approved" | "declined" | "expired";
  surface: "mcp" | "cli";
  /** Masked form of the key that asked, e.g. `xcel_ai_…HfQ8`. */
  key_prefix: string | null;
  /** The agent's own words. Untrusted: show it as a quotation. */
  reason: string;
  requested: { scope: string; description: string; spends_money: boolean }[];
  created_at: string;
  expires_at: string;
}

/** Powers /dashboard/mcp/approve. 404 for a code that is not the caller's. */
export async function getMcpPermissionRequest(code: string) {
  return apiFetch<{ ok: boolean; request: McpPermissionRequest }>(
    `/api/mcp/permission-requests/${encodeURIComponent(code)}`,
    { cache: "no-store" },
  );
}

export async function decideMcpPermissionRequest(code: string, approve: boolean) {
  return apiFetch<{ ok: boolean; request: McpPermissionRequest }>(
    `/api/mcp/permission-requests/${encodeURIComponent(code)}/decision`,
    { method: "POST", body: JSON.stringify({ approve }) },
  );
}

export interface McpPermissionsResult {
  ok: boolean;
  client_id: string;
  permission_preset: McpPermissionPreset;
  scopes: string[];
  permission_presets: { read: string[]; write: string[] };
  approved_extras?: string[];
  keys_updated: number;
}

/** Change what a Quick Connect key may do, in place: the key itself is kept.
 * `scopes` is read only for "custom"; Read and Write are decided by the server. */
export async function setMcpQuickConnectPermissions(
  surface: "mcp" | "cli",
  preset: McpPermissionPreset,
  scopes: string[] = [],
) {
  return apiFetch<McpPermissionsResult>("/api/mcp/quick-connect/permissions", {
    method: "PUT",
    body: JSON.stringify({ surface, preset, scopes: preset === "custom" ? scopes : [] }),
  });
}

/** Powers the /dashboard/mcp page. Returns the full key only when one is
 * minted — which happens when there is no key, or the existing key has never
 * been used, or `regenerate` forces a rotation. */
export async function getMcpQuickConnect(regenerate = false, surface: "mcp" | "cli" = "mcp") {
  const q = `?surface=${surface}${regenerate ? "&regenerate=true" : ""}`;
  return apiFetch<McpQuickConnect>(`/api/mcp/quick-connect${q}`, { cache: "no-store" });
}

export interface AgentKey {
  key_id: string;
  name: string;
  key_prefix: string;
  client_id: string;
  scopes: string[];
  /** ISO 8601. */
  created_at: string;
  /** ISO 8601, or null when the key has never authenticated a request. */
  last_used_at: string | null;
  in_use: boolean;
}

export async function fetchAgentKeys() {
  return apiFetch<{ ok: boolean; keys: AgentKey[] }>("/api/agent-keys", { cache: "no-store" });
}

export async function revokeAgentKey(keyId: string) {
  return apiFetch<{ ok: boolean; revoked: string }>(
    `/api/agent-keys/${encodeURIComponent(keyId)}`,
    { method: "DELETE" },
  );
}

export async function renameAgentKey(keyId: string, name: string) {
  return apiFetch<{ ok: boolean; key_id: string; name: string }>(
    `/api/agent-keys/${encodeURIComponent(keyId)}`,
    { method: "PATCH", body: JSON.stringify({ name }) },
  );
}

export async function fetchOAuthClients() {
  return apiFetch<{ ok: boolean; clients: OAuthClientInfo[] }>("/api/oauth/clients");
}

export async function updateOAuthClient(
  clientId: string,
  updates: {
    client_name?: string;
    redirect_uris?: string[];
    grant_types?: string[];
    scopes?: string[];
    status?: "active" | "disabled";
  },
) {
  return apiFetch<{ ok: boolean }>(`/api/oauth/clients/${encodeURIComponent(clientId)}`, {
    method: "PATCH",
    body: JSON.stringify(updates),
  });
}

export async function rotateOAuthClientSecret(clientId: string) {
  return apiFetch<{ ok: boolean; client_id: string; client_secret: string; client_secret_preview?: string }>(
    `/api/oauth/clients/${encodeURIComponent(clientId)}/rotate-secret`,
    { method: "POST" },
  );
}

export async function deleteOAuthClient(clientId: string) {
  return apiFetch<{ ok: boolean }>(`/api/oauth/clients/${encodeURIComponent(clientId)}`, { method: "DELETE" });
}

// ── SSH Keys ──────────────────────────────────────────────────────────
export async function generateSshKey() {
  return apiFetch<{ ok: boolean; key_path: string; public_key: string }>("/ssh/keygen", { method: "POST" });
}

export async function fetchSshPubKey() {
  return apiFetch<{ public_key: string }>("/api/ssh/pubkey");
}

export interface UserSshKey {
  id: string;
  name: string;
  fingerprint: string;
  public_key: string;
  created_at: number;
}

export async function uploadSshKey(name: string, publicKey: string) {
  return apiFetch<{ ok: boolean; id: string; name: string; fingerprint: string }>("/api/ssh/keys", {
    method: "POST",
    body: JSON.stringify({ name, public_key: publicKey }),
  });
}

export async function listSshKeys() {
  return apiFetch<{ ok: boolean; keys: UserSshKey[] }>("/api/ssh/keys");
}

export async function deleteSshKey(keyId: string) {
  return apiFetch<{ ok: boolean }>(`/api/ssh/keys/${encodeURIComponent(keyId)}`, { method: "DELETE" });
}

// ── Privacy / Consent ─────────────────────────────────────────────────
export async function fetchConsent(entityId: string) {
  return apiFetch<{ ok: boolean; consents: ConsentRecord[] }>(
    `/api/privacy/consent/${encodeURIComponent(entityId)}`,
  );
}

export async function recordConsent(entityId: string, consentType: string, details?: Record<string, unknown>) {
  return apiFetch<{ ok: boolean; consent_id: string }>("/api/privacy/consent", {
    method: "POST",
    body: JSON.stringify({ entity_id: entityId, consent_type: consentType, details }),
  });
}

export async function revokeConsent(entityId: string, consentType: string) {
  return apiFetch<{ ok: boolean }>(
    `/api/privacy/consent/${encodeURIComponent(entityId)}/${encodeURIComponent(consentType)}`,
    { method: "DELETE" },
  );
}

export async function fetchRetentionPolicies() {
  return apiFetch<{ ok: boolean; policies: Record<string, { retention_days: number; description: string }> }>(
    "/api/privacy/retention-policies",
  );
}

// ── Compliance ────────────────────────────────────────────────────────
export async function fetchTaxRates() {
  return apiFetch<{ ok: boolean; rates: Record<string, { rate: number; description: string; gst: number; pst: number; hst: number }> }>("/api/compliance/tax-rates");
}


/** One SLA tier's targets, as `sla.SLATarget` defines them. */
export interface SlaTargets {
  tier: string;
  availability_pct: number;
  latency_ttft_ms: number;
  throughput_floor_pct: number;
  response_time_hours: number;
  heartbeat_grace_sec: number;
  max_thermal_c: number;
}

/**
 * `/api/sla/targets` answers `{ok, targets}` — keyed by tier name.
 *
 * This declared `tiers`, so `d.tiers` was `undefined` and the compliance page's
 * `|| {}` rendered "No SLA tier data available" permanently. The inner fields
 * were wrong too: it expected `uptime_pct` and `credit_pct_10/25/100`, none of
 * which any endpoint has ever sent. Credit is computed from *measured* uptime
 * by `sla.compute_credit_pct`, not carried as a per-tier constant, so
 * `penalty_rate` had no source at all.
 *
 * Pinned by `tests/test_sla_targets_reach_the_compliance_page.py`.
 */
export async function fetchSlaTargets() {
  return apiFetch<{ ok: boolean; targets: Record<string, SlaTargets> }>("/api/sla/targets");
}

export async function fetchSlaHostsSummary() {
  return apiFetch<{ ok: boolean; hosts: { host_id: string; sla_tier: string; uptime_30d_pct: number; violation_count: number }[] }>(
    "/api/sla/hosts-summary",
  );
}

// ── Teams ─────────────────────────────────────────────────────────────
export interface TeamInfo {
  team_id: string;
  name: string;
  owner_email: string;
  plan: string;
  max_members: number;
  created_at: number;
}

export interface TeamMember {
  email: string;
  role: string;
  joined_at?: number;
}

export async function fetchMyTeams() {
  return apiFetch<{ ok: boolean; teams: TeamInfo[]; active_team_id?: string | null }>(
    "/api/teams/me",
  );
}

export async function switchActiveTeam(teamId: string | null) {
  return apiFetch<{
    ok: boolean;
    active_team_id: string | null;
    team_name?: string;
    message?: string;
  }>("/api/teams/active", {
    method: "PATCH",
    body: JSON.stringify({ team_id: teamId }),
  });
}

export async function createTeam(data: { name: string; plan?: string }) {
  return apiFetch<{ ok: boolean; team_id: string; name: string; plan: string }>(
    "/api/teams", { method: "POST", body: JSON.stringify(data) },
  );
}

export async function fetchTeam(teamId: string) {
  return apiFetch<{ ok: boolean; team: TeamInfo; members: TeamMember[] }>(
    `/api/teams/${encodeURIComponent(teamId)}`,
  );
}

export async function addTeamMember(teamId: string, data: { email: string; role?: string }) {
  return apiFetch<{ ok: boolean; message: string }>(
    `/api/teams/${encodeURIComponent(teamId)}/members`,
    { method: "POST", body: JSON.stringify(data) },
  );
}

export async function removeTeamMember(teamId: string, email: string) {
  return apiFetch<{ ok: boolean }>(
    `/api/teams/${encodeURIComponent(teamId)}/members/${encodeURIComponent(email)}`,
    { method: "DELETE" },
  );
}

export async function deleteTeam(teamId: string) {
  return apiFetch<{ ok: boolean; message: string }>(
    `/api/teams/${encodeURIComponent(teamId)}`,
    { method: "DELETE" },
  );
}

export async function updateMemberRole(teamId: string, email: string, role: string) {
  return apiFetch<{ ok: boolean; message: string }>(
    `/api/teams/${encodeURIComponent(teamId)}/members/${encodeURIComponent(email)}`,
    { method: "PATCH", body: JSON.stringify({ role }) },
  );
}

// ── Artifacts ─────────────────────────────────────────────────────────
export interface ArtifactUploadTicket {
  ok: boolean;
  url?: string;
  upload_url?: string;
  method?: string;
  headers?: Record<string, string>;
  artifact_id: string;
  upload_session_id?: string;
  filename?: string;
  max_upload_bytes?: number;
}

export async function uploadArtifact(data: {
  job_id: string;
  filename: string;
  artifact_type: string;
  storage_policy?: string;
  retain_days?: number;
}) {
  return apiFetch<ArtifactUploadTicket>(
    "/api/artifacts/upload", { method: "POST", body: JSON.stringify(data) },
  );
}

/** Same-origin byte write. apiFetch forces JSON, so this uses fetch directly. */
export async function uploadArtifactBytes(sessionId: string, file: Blob, contentType?: string) {
  const res = await fetch(`/api/artifacts/sessions/${encodeURIComponent(sessionId)}/content`, {
    method: "PUT",
    credentials: "include",
    headers: { "Content-Type": contentType || "application/octet-stream" },
    body: file,
  });
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new ApiError(
      res.status,
      body?.detail || body?.error?.message || body?.message || `Upload failed (HTTP ${res.status})`,
      body,
    );
  }
  return res.json() as Promise<{ ok: boolean; size_bytes?: number }>;
}

export async function finalizeArtifact(uploadSessionId: string) {
  return apiFetch<{ ok: boolean; state?: string; artifact_id?: string }>(
    "/api/artifacts/finalize",
    { method: "POST", body: JSON.stringify({ upload_session_id: uploadSessionId }) },
  );
}

export async function downloadArtifact(data: {
  job_id?: string;
  filename?: string;
  artifact_type?: string;
  artifact_id?: string;
}) {
  return apiFetch<{ ok: boolean; url?: string; download_url?: string }>(
    "/api/artifacts/download", { method: "POST", body: JSON.stringify(data) },
  );
}

export async function fetchArtifacts(jobId?: string) {
  const path = jobId ? `/api/artifacts/${encodeURIComponent(jobId)}` : "/api/artifacts";
  return apiFetch<{ ok: boolean; job_id?: string; artifacts: ArtifactEntry[] }>(path);
}

export interface ArtifactExpiryEntry {
  artifact_id: string;
  artifact_type: string;
  created_at: number;
  ttl_days: number;
  expires_at: number;
  days_remaining: number;
}

/** The retention clock for one job's outputs.
 *
 * P3's frontend clause: a completed instance must say "this output expires in N
 * days". The tool surface has had `get_artifact_expiry` for a while; the human
 * looking at the same instance could not see it, which the plan names as how
 * work gets lost.
 */
export async function fetchArtifactExpiry(jobId: string) {
  return apiFetch<{ ok: boolean; job_id: string; artifacts: ArtifactExpiryEntry[] }>(
    `/api/artifacts/${encodeURIComponent(jobId)}/expiry`,
  );
}

/**
 * Why the scheduler placed — or did not place — an instance.
 *
 * `build_explanation` stores this on the attempt and
 * `/api/v1/instances/{job_id}/placement-explanation` serves it. The MCP tool
 * `explain_instance_placement` has consumed it since it shipped; the browser
 * never called it, so an agent could say *why* an instance was queued and the
 * person looking at the same instance could not. B6.5.
 *
 * **Aggregates only on this type.** The stored payload also carries a
 * per-host `rejections` map whose messages are infrastructure state — "host is
 * drained", "heartbeat is stale", with host ids for hosts this job was *not*
 * placed on. §20.3 says customers see redacted infrastructure detail, so the
 * customer surface reads `rejection_summary` (counts by constraint code) and
 * never the per-host detail.
 */
export interface PlacementExplanationPayload {
  explain_version: string;
  /** The constraints as the scheduler understood them. */
  request: {
    gpu_model?: string;
    num_gpus?: number;
    vram_needed_gb?: number;
    region?: string;
    max_price_per_hour?: number;
    tier?: string;
  };
  hosts_considered: number;
  hosts_eligible: number;
  hosts_rejected: number;
  rejection_summary: {
    policy_version: string;
    hosts_evaluated: number;
    /** Constraint code -> how many hosts failed it. */
    failed_constraints: Record<string, number>;
  };
  /** Present when a host was chosen; absent when the job is still queued. */
  selected_host_id?: string;
  /** Present only when nothing was selected. */
  queue_reason_code?: string;
}

export interface PlacementExplanation {
  ok: boolean;
  job_id: string;
  attempt_id: string | null;
  placement_score: number | null;
  explanation: PlacementExplanationPayload | null;
  /**
   * `false` when the scheduler stored nothing for this attempt — an older job,
   * or one that never reached placement. A real state, not a loading state: the
   * UI must say "no explanation recorded" rather than rendering an empty one.
   */
  explained: boolean;
}

/**
 * One scheduling attempt: reserve → command → lease → start → end.
 *
 * `placement_explanation` is deliberately **not** on this type. The route
 * includes it per attempt, and it carries the per-host rejections map — other
 * tenants' fleet state. `PlacementExplanation` renders the redacted aggregate
 * from the dedicated endpoint instead; typing it here would invite a timeline
 * row to dump the blob and quietly undo that.
 */
export interface InstanceAttempt {
  attempt_id: string;
  attempt_number: number;
  status: string;
  host_id: string | null;
  placement_score: number | null;
  failure_code: string | null;
  reserved_at: string | null;
  command_created_at: string | null;
  lease_claimed_at: string | null;
  started_at: string | null;
  ended_at: string | null;
  trace_id: string | null;
}

export function fetchInstanceTimeline(jobId: string) {
  return apiFetch<{ ok: boolean; job_id: string; attempts: InstanceAttempt[] }>(
    `/api/v1/instances/${encodeURIComponent(jobId)}/timeline`,
  );
}

/** What the host's verification read when a run was placed (or, for older runs, the last check before it started). */
export interface ReceiptVerification {
  state: string;
  freshness: string | null;
  verification_id: string | null;
  checked_at: number | null;
  source: "placement" | "history";
}

export interface ReceiptAttempt {
  attempt_id: string | null;
  attempt_number: number | null;
  status: string | null;
  host_id: string | null;
  started_at: number | null;
  ended_at: number | null;
  finished: boolean;
  billed_seconds: number;
  rate_micros_per_hour: number | null;
  total_micros: number;
  hourly_rounded_micros: number | null;
  rounding: "exact" | "legacy_4dp";
  host_verification_at_start: ReceiptVerification | null;
}

/**
 * A finished run's receipt, read from the ledger that billed it. Money is
 * integer micros (1/1,000,000 of a dollar); `reconciled` means the amount
 * owed, the charged billing cycles and the wallet debits agree to the micro.
 */
export interface RunReceipt {
  receipt_version: number;
  job_id: string;
  name: string | null;
  status: string;
  final: boolean;
  currency: string;
  gpu_model: string | null;
  gpu_count: number;
  pricing_mode: string | null;
  image: string | null;
  launch_template_id: string | null;
  saved_image_id: string | null;
  started_at: number | null;
  ended_at: number | null;
  billed_seconds: number;
  rate_micros_per_hour: number | null;
  total_micros: number;
  cycles_charged_micros: number;
  wallet_debit_micros: number;
  wallet_debit_count: number;
  outstanding_micros: number;
  credits_micros: number;
  reconciled: boolean;
  hourly_rounded_micros: number | null;
  hourly_rounded_label: string;
  rounding: "exact" | "legacy_4dp";
  host_verification_at_start: ReceiptVerification | null;
  attempts: ReceiptAttempt[];
}

/** 404 for someone else's instance, 409 until a run has finished. */
export function fetchInstanceReceipt(jobId: string) {
  return apiFetch<{ ok: boolean; receipt: RunReceipt }>(
    `/api/instances/${encodeURIComponent(jobId)}/receipt`,
  );
}

export function fetchRunReceipts(params: { limit?: number; cursor?: string } = {}) {
  const q = new URLSearchParams();
  if (params.limit) q.set("limit", String(params.limit));
  if (params.cursor) q.set("cursor", params.cursor);
  const qs = q.toString();
  return apiFetch<{ ok: boolean; receipts: RunReceipt[]; next_cursor: string | null }>(
    `/api/billing/receipts${qs ? `?${qs}` : ""}`,
  );
}

/**
 * One of this instance's GPUs, newest reading. The measurement fields are
 * exactly the server's `gpu_telemetry.RENTER_GPU_FIELDS` (a backend test reads
 * this interface and holds the two equal). Any of them can be null when the
 * host's driver does not report it.
 */
export interface InstanceGpuSample {
  index: number | null;
  gpu_model: string;
  utilization: number | null;
  memory_util: number | null;
  memory_used_gb: number | null;
  memory_total_gb: number | null;
  temp: number | null;
  power_draw_w: number | null;
  power_limit_w: number | null;
  /** Epoch seconds; null when this GPU has not reported yet. */
  received_at: number | null;
  /** True when the newest reading is more than 30 s old. */
  stale: boolean;
}

export interface InstanceTelemetryResponse {
  ok: boolean;
  job_id: string;
  host_id: string | null;
  stale: boolean;
  /** Null until the instance has a GPU and that GPU's host has reported. */
  telemetry: { gpus: InstanceGpuSample[] } | null;
  /** Why `telemetry` is null: no GPU allocated yet, or none of its GPUs has reported. */
  reason?: "no_gpu" | "no_readings";
  message?: string;
}

export interface InstanceGpuHistoryPoint {
  /** Epoch seconds. */
  t: number;
  utilization: number | null;
  memory_used_gb: number | null;
  temp: number | null;
  power_draw_w: number | null;
}

export interface InstanceGpuHistory {
  interval_seconds: number;
  fields: string[];
  gpus: { index: number | null; gpu_model: string; points: InstanceGpuHistoryPoint[] }[];
}

/**
 * Why a finished run cannot count on a public workload page. `not_finished`
 * and `not_reconciled` clear on their own; the rest are permanent for the run.
 */
export type ReceiptShareBlocker =
  | "not_finished"
  | "not_reconciled"
  | "ended_abnormally"
  | "no_template"
  | "no_gpu"
  | "too_short";

export interface ReceiptShareState {
  ok: boolean;
  job_id: string;
  shared: boolean;
  eligible: boolean;
  blocker: ReceiptShareBlocker | null;
  template_label: string | null;
  gpu_model: string | null;
  page: {
    slug: string;
    live: boolean;
    /** Shared runs that count toward the page now, the owner's included. */
    runs: number | null;
    min_runs: number;
    gpu_has_supply: boolean;
  } | null;
}

/** Owner only (404 otherwise); 409 before the instance has a finished run. */
export function fetchReceiptShare(jobId: string) {
  return apiFetch<ReceiptShareState>(`/api/instances/${encodeURIComponent(jobId)}/receipt/share`);
}

export function setReceiptShare(jobId: string, shared: boolean) {
  return apiFetch<ReceiptShareState>(`/api/instances/${encodeURIComponent(jobId)}/receipt/share`, {
    method: "PUT",
    body: JSON.stringify({ shared }),
  });
}

/**
 * A public workload page: one quick-start template on one GPU model, from
 * three or more real, shared runs. Exactly the server's
 * `receipt_pages.PAGE_FIELDS` (a backend test holds the two equal). Money is
 * integer micros.
 */
export interface ReceiptPage {
  slug: string;
  template_id: string;
  template_label: string;
  template_description: string;
  category: string;
  gpu_model: string;
  runs: number;
  customer_runs: number;
  operator_runs: number;
  median_billed_seconds: number;
  min_billed_seconds: number;
  max_billed_seconds: number;
  median_total_micros: number;
  min_total_micros: number;
  max_total_micros: number;
  median_rate_micros_per_hour: number | null;
  pricing_modes: Record<string, number>;
  median_gpu_utilization: number | null;
  utilization_runs: number;
  /** YYYY-MM of the newest run. */
  latest_month: string | null;
}

/** Owner only: 404 for anyone else's instance. */
export function fetchInstanceTelemetry(jobId: string) {
  return apiFetch<InstanceTelemetryResponse>(
    `/api/instances/${encodeURIComponent(jobId)}/telemetry`,
  );
}

/** One point per GPU every 30 s, oldest first; `since` (epoch seconds) for newer points only. */
export function fetchInstanceTelemetryHistory(
  jobId: string,
  params: { since?: number; limit?: number } = {},
) {
  const q = new URLSearchParams();
  if (params.since !== undefined) q.set("since", String(params.since));
  if (params.limit) q.set("limit", String(params.limit));
  const qs = q.toString();
  return apiFetch<{ ok: boolean; job_id: string; history: InstanceGpuHistory | null }>(
    `/api/instances/${encodeURIComponent(jobId)}/telemetry/history${qs ? `?${qs}` : ""}`,
  );
}

/**
 * Current lease health. The route already redacts: `host_alias` is a SHA-derived
 * stand-in and no credential is included, so this is safe to render as-is.
 */
export interface ActiveLease {
  lease_id: string;
  attempt_id: string;
  status: string;
  host_alias: string;
  offered_at: string | null;
  claim_deadline: string | null;
  claimed_at: string | null;
  last_renewed_at: string | null;
  expires_at: string | null;
}

export function fetchActiveLease(jobId: string) {
  return apiFetch<{ ok: boolean; job_id: string; lease: ActiveLease | null }>(
    `/api/v1/instances/${encodeURIComponent(jobId)}/active-lease`,
  );
}

/** Tenant-scoped: a foreign job answers 404, never 403. */
export function fetchPlacementExplanation(jobId: string): Promise<PlacementExplanation> {
  return apiFetch(`/api/v1/instances/${encodeURIComponent(jobId)}/placement-explanation`);
}

/**
 * An instance's spending limit and how much of it is used.
 *
 * `cap_micros` is the launch limit plus every approved extension. The money
 * fields are null when the instance has no limit (`capped: false`); such an
 * instance runs until it is stopped or the wallet runs out. The instance is
 * stopped `stop_margin_seconds` of burn before the limit, so the bill stays
 * within it.
 */
export interface InstanceSpendCap {
  ok: boolean;
  job_id: string;
  capped: boolean;
  launch_cap_micros: number | null;
  extensions_micros: number | null;
  cap_micros: number | null;
  spent_micros: number | null;
  remaining_micros: number | null;
  hourly_burn_micros: number | null;
  remaining_seconds: number | null;
  stop_margin_seconds: number | null;
  running: boolean;
  stopped_at_cap: boolean;
}

/** Exactly one of the two: an amount, or minutes at the instance's rate. */
export type SpendCapExtension = { add_micros: number } | { add_minutes: number };

export interface SpendCapExtensionResult {
  ok: boolean;
  /** True for a signed-in person: the limit is raised now, no approval step. */
  applied: boolean;
  plan_id: string;
  spend_cap: InstanceSpendCap;
}

export function fetchInstanceSpendCap(jobId: string): Promise<InstanceSpendCap> {
  return apiFetch(`/api/v1/instances/${encodeURIComponent(jobId)}/spend-cap`);
}

/**
 * Raise an instance's spending limit.
 *
 * Answers 409 (`instance_not_capped`) for an instance with no limit and 402
 * when the wallet cannot cover the added amount.
 */
export function extendInstanceSpendCap(
  jobId: string,
  extension: SpendCapExtension,
): Promise<SpendCapExtensionResult> {
  return apiFetch(`/api/v1/instances/${encodeURIComponent(jobId)}/spend-cap/extend`, {
    method: "POST",
    headers: { "Idempotency-Key": crypto.randomUUID() },
    body: JSON.stringify(extension),
  });
}

/** Copy a job's artifacts onto a durable volume, so they stop expiring. */
export async function promoteArtifactsToVolume(volumeId: string, jobId: string) {
  return apiFetch<{ ok: boolean; promotion_id?: string; status?: string }>(
    `/api/v2/volumes/${encodeURIComponent(volumeId)}/promotions`,
    { method: "POST", body: JSON.stringify({ job_id: jobId }) },
  );
}

export interface PlacementPreferenceInput {
  min_uptime_pct?: number | null;
  min_tier?: string | null;
  require_verified?: boolean;
}

/** Either the host a preference would pick, or the number that made it refuse. */
export interface PlacementDecision {
  refused: boolean;
  code?: string;
  detail?: string;
  asked?: unknown;
  best_available?: unknown;
  host_id?: string;
  /** The chosen host's published rate, in cents per GPU-hour. */
  chosen_price?: number;
}

/** What a stated preference would place on, or why it refuses — read-only.
 *
 * P5's frontend clause asks for the price/reliability trade-off *before*
 * launch, and its gate is explicit that an unsatisfiable preference must refuse
 * clearly rather than fall back to the cheapest host. **A refusal is a 200
 * here**: the caller asked what would happen and is being told, with the number
 * that failed attached so the trade-off can be rendered rather than guessed.
 */
export async function evaluatePlacement(
  spec: Record<string, unknown>,
  preference: PlacementPreferenceInput,
) {
  return apiFetch<{
    ok: boolean;
    spec_hash: string;
    availability: Record<string, unknown>;
    preference: PlacementDecision;
    decision_id?: string;
  }>("/api/v1/placements/evaluate", {
    method: "POST",
    body: JSON.stringify({ spec, preference }),
  });
}

// ── Admin ─────────────────────────────────────────────────────────────
export type AdminSeriesStatus = "ok" | "empty" | "unavailable";

export type AdminMoneySeries = {
  status: AdminSeriesStatus | string;
  note?: string;
  definition?: string;
  micros?: number;
  cad?: number;
  billed_jobs?: number;
  previous?: {
    status: string;
    note?: string;
    micros?: number;
    cad?: number;
    billed_jobs?: number;
    change_pct?: number | null;
  };
};

export type AdminCountSeries = {
  status: AdminSeriesStatus | string;
  note?: string;
  definition?: string;
  count?: number;
  accounts?: string[];
  daily?: { date: string; signups: number }[];
};

export type AdminAdoptionSurface = {
  status: AdminSeriesStatus | string;
  id?: string;
  accounts?: number;
  definition?: string;
  history?: string;
  note?: string;
};

export async function fetchAdminStats() {
  return apiFetch<{
    ok: boolean;
    population: string;
    active_hosts: number;
    running_jobs: number;
    total_users?: number;
    customers?: { status: string; note: string };
    revenue_mtd: AdminMoneySeries;
  }>("/api/admin/stats");
}

export async function fetchAdminUsers(days = 30) {
  return apiFetch<{
    ok: boolean;
    population: string;
    days: number;
    users: {
      email: string; customer_id: string; role: string; is_admin?: boolean;
      is_active: boolean | null;
      is_suspended?: boolean;
      is_test?: boolean;
      test_kind?: "synthetic" | "demo" | null;
      created_at: string;
      wallet_balance_cad: number | null;
      total_jobs: number | null;
      jobs_status?: string;
      province: string; country: string;
      country_name?: string; region_name?: string;
      team_id?: string | null;
    }[];
    headline: { real_customers: number; test_accounts: number };
    geography: {
      status: string;
      note?: string;
      places?: { country: string; region: string; label: string; customers: number; accounts: string[] }[];
    };
    segments: {
      status: string;
      note?: string;
      role?: { id: string; label: string; definition: string; customers: number; accounts: string[] }[];
      paying?: { id: string; label: string; definition: string; customers: number; accounts: string[] }[];
      product?: { id: string; label: string; definition: string; customers: number; accounts: string[] }[];
    };
    enrichment_failed?: boolean;
  }>(`/api/admin/users?days=${days}`);
}

export async function fetchAdminOnline() {
  return apiFetch<{
    ok: boolean;
    status: "ok" | "unavailable";
    online: number | null;
    window_seconds: number;
  }>("/api/admin/online");
}

export async function fetchAdminOverview(days = 30) {
  return apiFetch<{
    ok: boolean;
    population: string;
    days: number;
    definition: string;
    kpis: {
      total_users: number | null;
      active_hosts: number;
      running_jobs: number;
      job_failure_rate: number | null;
      signups_window?: number;
      charged_usage_cad?: number;
      jobs_window?: number;
      paying_customers?: number;
      arpu?: number;
      revenue_mtd?: number;
    };
    trends?: {
      users_pct: number | null;
      hosts_pct: number | null;
      jobs_pct: number | null;
      revenue_pct: number | null;
      note?: string;
    };
    charged_usage: AdminMoneySeries;
    series: {
      charged_usage: AdminMoneySeries;
      signups: AdminCountSeries;
      deposits: AdminMoneySeries;
      credits: AdminMoneySeries;
      arpu: AdminMoneySeries & {
        denominator?: string;
        denominator_count?: number;
      };
      adoption: {
        status?: string;
        note?: string;
        history?: string;
        worker?: AdminAdoptionSurface;
        cli?: AdminAdoptionSurface;
        api?: AdminAdoptionSurface;
        mcp?: AdminAdoptionSurface;
      };
      revenue_mtd: AdminMoneySeries;
    };
    daily_revenue: { date: string; revenue: number; jobs?: number; micros?: number }[] | null;
    daily_signups: { date: string; signups: number }[] | null;
    daily_jobs: { date: string; jobs: number }[] | null;
    daily_deposits: { date: string; deposits: number; micros?: number }[] | null;
    product_mix: { product: string; label: string; micros: number; revenue: number; jobs: number }[] | null;
  }>(`/api/admin/overview?days=${days}`);
}

export async function sendAdminWebPushTestNotification() {
  return apiFetch<{
    ok: boolean;
    notification_id: string;
    smoke_id: string;
    title: string;
    body: string;
    action_url: string;
    user_email: string;
    active_subscription_count: number;
    web_push: {
      configured: number;
      active_subscriptions: number;
      revoked_subscriptions: number;
      stale_subscriptions: number;
      delivery_attempts_total: number;
      delivery_success_total: number;
      delivery_failure_total: number;
      delivery_revoked_total: number;
      deliveries_skipped_unconfigured_total: number;
      deliveries_skipped_no_subscriptions_total: number;
      last_delivery_attempt_at: number;
      last_delivery_success_at: number;
      last_delivery_failure_at: number;
      last_failure_status_code: number;
    };
  }>("/api/admin/web-push/test-notification", {
    method: "POST",
  });
}

export async function fetchAdminRevenue(days = 90) {
  return apiFetch<{
    ok: boolean;
    population: string;
    days: number;
    definition: string;
    charged_usage: AdminMoneySeries;
    product_mix: {
      status: string;
      definition?: string;
      note?: string;
      products?: { product: string; label: string; micros: number; revenue: number; jobs: number }[];
    };
    daily: { date: string; revenue: number; jobs: number; gpu_hours: number; micros?: number }[] | null;
    daily_deposits: { date: string; deposits: number; micros?: number }[] | null;
    deposits: AdminMoneySeries;
    credits: AdminMoneySeries;
    by_gpu: {
      status: string;
      note?: string;
      gpus?: { gpu_model: string; revenue: number; jobs: number; micros?: number }[];
    };
    by_host_location: {
      status: string;
      note?: string;
      places?: { country: string; region: string; label: string; revenue: number; jobs: number; micros?: number }[];
    };
    top_customers: {
      status: string;
      definition?: string;
      note?: string;
      customers?: {
        email: string; total_spend: number; billed_jobs: number; micros?: number;
        country?: string; region?: string; label?: string;
      }[];
    };
    top_providers: {
      status: string;
      definition?: string;
      note?: string;
      providers?: { provider_id: string; earnings: number; jobs: number; micros?: number }[];
    };
  }>(`/api/admin/revenue?days=${days}`);
}

/** The pricing config in force, one waiting for the next publish, and every setting with its rules. */
export async function fetchPricingConfig() {
  return apiFetch<PricingConfigState>("/api/admin/price-book/config");
}

/** Who saved each recent pricing config, when, why, and what it changed; newest first. */
export async function fetchPricingConfigHistory(limit = 20) {
  return apiFetch<{ ok: boolean; configs: ConfigHistoryEntry[] }>(
    `/api/admin/price-book/configs?limit=${encodeURIComponent(String(limit))}`,
  );
}

/** Every GPU type the price book can price, to name the rows a preview lists. */
export async function fetchPriceBookGpuTypes() {
  return apiFetch<{ ok: boolean; gpu_types: PriceBookGpuType[] }>("/api/admin/price-book");
}

/** What saving ``changes`` would do. Saves nothing; a refused change is an ApiError (422) in the rule's words. */
export async function previewPricingConfig(changes: SettingValues) {
  return apiFetch<ConfigPreviewResponse>("/api/admin/price-book/configs", {
    method: "POST",
    body: JSON.stringify({ changes, confirm: false }),
  });
}

/**
 * Save ``changes`` as a new config, previewed against config ``basedOn``. A
 * config saved since is an ApiError with status 409: preview the change again.
 */
export async function savePricingConfig(changes: SettingValues, basedOn: number, reason: string) {
  return apiFetch<ConfigSavedResponse>("/api/admin/price-book/configs", {
    method: "POST",
    body: JSON.stringify({ changes, based_on: basedOn, reason, confirm: true }),
  });
}

export async function fetchAdminUnitEconomics(days = 30) {
  return apiFetch<{
    ok: boolean;
    population: string;
    days: number;
    definition: string;
    charged_usage: AdminMoneySeries;
    marketplace: {
      status: string;
      definition?: string;
      note?: string;
      gross_cad?: number;
      provider_payout_cad?: number;
      platform_margin_cad?: number;
      margin_pct?: number | null;
      payouts?: number;
      gross_micros?: number;
    };
    serverless: {
      status: string;
      definition?: string;
      note?: string;
      revenue_cad?: number;
      token_revenue_cad?: number;
      gpu_seconds?: number;
      gpu_hours?: number;
      billed_cycles?: number;
    };
    serverless_by_model_size:
      | { band: string; gpu_revenue_cad: number; token_revenue_cad: number; gpu_seconds: number; billed_cycles: number }[]
      | { status: string; note?: string };
    journey: {
      status: string;
      note?: string;
      activation_pct?: number | null;
      paid_pct?: number | null;
      stages?: { id: string; label: string; definition: string; count: number; accounts: string[] }[];
    };
    liquidity: {
      status: string;
      definition?: string;
      note?: string;
      requested?: number;
      fulfilled?: number;
      liquidity_pct?: number | null;
    };
    weekly: {
      status: string;
      definition?: string;
      note?: string;
      weeks?: { week: string; revenue: number; gpu_hours: number; micros?: number; jobs?: number }[];
    };
  }>(`/api/admin/unit-economics?days=${days}`);
}

export async function fetchAdminInfrastructure() {
  return apiFetch<{
    ok: boolean; total_hosts: number;
    by_state: { state: string; count: number }[];
    by_gpu: { gpu_model: string; count: number }[];
    by_province: { province: string; count: number }[];
    verification: { state: string; count: number }[];
    reputation_tiers: { tier: string; count: number }[];
  }>("/api/admin/infrastructure");
}

export async function fetchAdminActivity(days = 7) {
  return apiFetch<{
    ok: boolean; days: number;
    events: {
      event_id: string; event_type: string; entity_type: string;
      entity_id: string; timestamp: string; actor: string; data: Record<string, unknown>;
    }[];
    by_type: { event_type: string; count: number }[];
    daily_jobs: { date: string; submitted: number; completed: number; failed: number }[];
  }>(`/api/admin/activity?days=${days}`);
}

export async function verifyAuditChain() {
  return apiFetch<{ ok: boolean; chain_integrity: { valid: boolean; break_point: string | null } }>(
    "/api/audit/verify-chain",
  );
}

export async function fetchAlertConfig() {
  return apiFetch<Record<string, unknown>>(
    "/api/alerts/config",
  );
}

export async function updateAlertConfig(config: Record<string, unknown>) {
  return apiFetch<{ ok: boolean }>("/api/alerts/config", {
    method: "PUT",
    body: JSON.stringify(config),
  });
}

export async function fetchAdminVerificationQueue() {
  return apiFetch<{
    ok: boolean;
    queue: {
      host_id: string; state: string; overall_score: number;
      last_check_at: string | null; gpu_model: string;
      province: string; cost_per_hour: number;
    }[];
  }>("/api/admin/verification-queue");
}

export async function adminSetUserRole(email: string, role: string) {
  return apiFetch<{ ok: boolean; email: string; role: string }>(
    `/api/admin/users/${encodeURIComponent(email)}/role?role=${encodeURIComponent(role)}`,
    { method: "POST" },
  );
}

export async function adminToggleAdmin(email: string) {
  return apiFetch<{ ok: boolean; email: string; is_admin: number }>(
    `/api/admin/users/${encodeURIComponent(email)}/toggle-admin`,
    { method: "POST" },
  );
}

/** Ban: blocks sign-in and spending and revokes sessions. Nothing is deleted. */
export async function adminSuspendUser(email: string, reason = "administrative_suspension") {
  return apiFetch<{ ok: boolean; email: string; is_suspended: boolean }>(
    `/api/admin/users/${encodeURIComponent(email)}/suspend`,
    { method: "POST", body: JSON.stringify({ reason }) },
  );
}

export async function adminUnsuspendUser(email: string) {
  return apiFetch<{ ok: boolean; email: string; is_suspended: boolean }>(
    `/api/admin/users/${encodeURIComponent(email)}/unsuspend`,
    { method: "POST" },
  );
}

/** Suspends the account, then starts the durable deletion workflow for it. */
export async function adminDeleteUser(email: string) {
  return apiFetch<{ ok: boolean; email: string; request_id: string; state: string; already_existed: boolean }>(
    `/api/admin/users/${encodeURIComponent(email)}/delete`,
    { method: "POST" },
  );
}

// ── Admin: Teams ─────────────────────────────────────────────────────
export interface AdminTeam {
  team_id: string;
  name: string;
  owner_email: string;
  plan: string;
  max_members: number;
  created_at: number;
  members: TeamMember[];
}

export async function fetchAdminTeams() {
  return apiFetch<{ ok: boolean; teams: AdminTeam[] }>("/api/admin/teams");
}

export async function adminRemoveTeamMember(teamId: string, email: string) {
  return apiFetch<{ ok: boolean; message: string }>(
    `/api/admin/teams/${encodeURIComponent(teamId)}/members/${encodeURIComponent(email)}`,
    { method: "DELETE" },
  );
}

// ── HPC / Slurm ──────────────────────────────────────────────────────
// Admin-only routes (api/routes/health.py). Shapes mirror the backend
// exactly; tests/test_slurm_ui.py::TestHpcDashboardContract pins them.

export interface SlurmProfileDetail {
  name: string;
  cluster_id: string;
  gpu_type: string | null;
  gpus_per_node: number | null;
  /** null: the cluster assigns partitions itself (Alliance clusters). */
  partition_gpu: string | null;
  partition_cpu: string | null;
  max_walltime: string | null;
  default_walltime: string | null;
  container_runtime: string | null;
  retired: boolean;
}

export async function fetchSlurmProfiles() {
  // No `ok` envelope: this legacy top-level route returns its payload
  // directly. `profiles` is {key: display name}; `details` has the specs.
  return apiFetch<{ profiles: Record<string, string>; details?: Record<string, SlurmProfileDetail> }>(
    "/api/slurm/profiles",
  );
}

export interface SlurmSubmitRequest {
  name: string;
  profile?: string;
  /** Integer priority. The page used to send "normal", which 422'd. */
  priority?: number;
  tier?: string;
  /** 0 = CPU-only. Give this or vram_needed_gb. */
  num_gpus?: number;
  vram_needed_gb?: number;
  walltime?: string;
  command?: string;
  image?: string;
  nodelist?: string;
  dry_run?: boolean;
}

export interface SlurmSubmitResponse {
  slurm_job_id?: string;
  xcelsior_job_id?: string;
  cluster_id?: string;
  script?: string;
  dry_run?: boolean;
  metadata?: Record<string, unknown>;
}

export async function submitSlurmInstance(data: SlurmSubmitRequest) {
  return apiFetch<SlurmSubmitResponse>("/api/slurm/submit", {
    method: "POST",
    body: JSON.stringify(data),
  });
}

/** A job's state as the Slurm reconciler last observed it (never a live poll). */
export interface SlurmJobStatus {
  slurm_job_id: string;
  cluster_id?: string | null;
  xcelsior_job_id?: string;
  slurm_state: string;
  /** pending | running | held | suspended | completed | failed | cancelled | preempted | unknown */
  xcelsior_state: string;
  observed_state?: string;
  reason?: string | null;
  exit_code?: string | null;
  /** Left the controller with a finished accounting record: final. */
  settled?: boolean;
  last_observed_at?: number | null;
  observed_age_seconds?: number | null;
  source?: "reconciler";
}

function clusterQuery(clusterId?: string | null) {
  return clusterId ? `?cluster_id=${encodeURIComponent(clusterId)}` : "";
}

/** Takes the Slurm job id, never the Xcelsior job id. */
export async function fetchSlurmJobStatus(slurmJobId: string, clusterId?: string | null) {
  return apiFetch<SlurmJobStatus>(
    `/api/slurm/status/${encodeURIComponent(slurmJobId)}${clusterQuery(clusterId)}`,
  );
}

/** Takes the Slurm job id, never the Xcelsior job id. */
export async function cancelSlurmJob(slurmJobId: string, clusterId?: string | null) {
  return apiFetch<{ cancelled: boolean; slurm_job_id: string }>(
    `/api/slurm/${encodeURIComponent(slurmJobId)}${clusterQuery(clusterId)}`,
    { method: "DELETE" },
  );
}

export interface SlurmMapping {
  job_id: string;
  slurm_job_id: string;
  cluster_id: string | null;
  /** pending | running | held | suspended | completed | failed | cancelled | preempted | unknown */
  observed_state: string | null;
  desired_state: string | null;
  submitted_at: number | null;
  last_observed_at: number | null;
  terminal_at: number | null;
  slurm_state: string | null;
  state_reason: string | null;
  exit_code: string | null;
}

export async function fetchSlurmInstances() {
  return apiFetch<{ ok: boolean; jobs: SlurmMapping[] }>("/api/slurm/instances");
}

// ── HPC read model (v1) ──────────────────────────────────────────────
// api/routes/control_plane_v1.py. These read the reconciler's copy and
// never contact a cluster, so the operator console can poll them freely.

export interface HpcClusterHealth {
  last_poll_at: string | null;
  transport_ok_at: string | null;
  controller_ok_at: string | null;
  accounting_ok_at: string | null;
  consecutive_failures: number;
  backing_off_until: string | null;
  last_error_code: string | null;
}

export interface HpcClusterTransport {
  /** `profile`: reached through the profile's own settings, nothing registered. */
  kind: "profile" | "registry";
  ssh_host?: string;
  ssh_port?: number;
  remote_user?: string | null;
  host_key_fingerprint?: string | null;
  /** The reference only (env:… or file:…), never the key. */
  credential_ref?: string | null;
}

export interface HpcCluster {
  cluster_id: string;
  display_name: string | null;
  profile: string;
  enabled: boolean;
  research_only: boolean;
  marketplace: boolean;
  agent_access: boolean;
  poll_interval_seconds: number;
  health: HpcClusterHealth;
  orphan_slurm_job_ids: string[];
  transport: HpcClusterTransport;
  config_facts: Record<string, unknown> | null;
  config_captured_at: string | null;
  /** What the cluster bills at. Empty until a rate card is set. */
  rate_card?: { gpu_hour_micros?: number; cpu_hour_micros?: number; gpu_model?: string };
  /** Whether a suspended job keeps its GPUs, so whether suspended time bills. */
  suspend_holds_gres?: boolean;
  /** Failures so far, keyed `stage:error_code`. */
  failure_counts?: Record<string, number>;
  /** Exact open-job counts, however many jobs are open. */
  open_jobs?: {
    total: number;
    running: number;
    pending: number;
    stale: number;
    awaiting_accounting: number;
  };
}

export interface HpcClusterRegistration {
  profile_key: string;
  cluster_id?: string;
  enabled?: boolean;
  ssh_host?: string;
  ssh_port?: number;
  remote_user?: string;
  /** A known_hosts or ssh-keyscan line, verified out of band. */
  known_hosts_line?: string;
  /** `env:XCELSIOR_SLURM_KEY_<NAME>` or `file:<name>`; never the key itself. */
  credential_ref?: string;
}

/** Audited, platform admin only. Registering again replaces the cluster's transport. */
export async function registerHpcCluster(data: HpcClusterRegistration) {
  return apiFetch<{
    ok: boolean;
    cluster: { cluster_id: string; profile_key: string; research_only: boolean; transport: string };
  }>("/api/v1/hpc/clusters", { method: "POST", body: JSON.stringify(data) });
}

export async function fetchHpcClusters() {
  return apiFetch<{ ok: boolean; clusters: HpcCluster[] }>("/api/v1/hpc/clusters");
}

export interface HpcConnectionCheck {
  ok: boolean;
  error_code?: string | null;
  error?: string;
  controller?: Record<string, unknown>;
  facts?: Record<string, unknown>;
  missing?: string[];
}

/** Audited: runs `scontrol ping` and `scontrol show config` on the cluster. */
export async function checkHpcClusterConnection(clusterId: string) {
  return apiFetch<{ ok: boolean; check: HpcConnectionCheck }>(
    `/api/v1/hpc/clusters/${encodeURIComponent(clusterId)}/connection-check`,
    { method: "POST" },
  );
}

export interface HpcReportedProgress {
  source: "job";
  valid: boolean;
  fraction?: number | null;
  message?: string | null;
  updated_at?: number;
  stale?: boolean;
  error?: string;
  fetched_at: number;
  refresh_pending: boolean;
}

/** One submission of a job, as the reconciler last observed it. */
export interface HpcJob {
  xcelsior_job_id: string;
  mapping_id: string;
  submission_name: string | null;
  attempt_id: string | null;
  cluster_id: string | null;
  slurm_job_id: string;
  /** pending | running | held | suspended | completed | failed | cancelled | preempted | unknown */
  observed_state: string | null;
  slurm_state: string | null;
  state_reason: string | null;
  exit_code: string | null;
  derived_exit_code: string | null;
  /** null until settled; then succeeded | failed | cancelled | unknown. */
  verdict: "succeeded" | "failed" | "cancelled" | "unknown" | null;
  desired_state: string | null;
  settled: boolean;
  scheduler_progress: {
    elapsed_seconds: number | null;
    time_limit_seconds: number | null;
    fraction: number | null;
  };
  awaiting_accounting_since: string | null;
  submitted_at: string | null;
  started_at: string | null;
  ended_at: string | null;
  settled_at: string | null;
  last_observed_at: string | null;
  last_changed_at: string | null;
  missing_since: string | null;
  observed_age_seconds: number | null;
  stale: boolean;
  /** Only on the single-job read. */
  reported_progress?: HpcReportedProgress | null;
}

export type HpcJobScope = "open" | "settled" | "all";

export async function fetchHpcJobs(
  opts: { state?: HpcJobScope; clusterId?: string; cursor?: string | null; limit?: number } = {},
) {
  const query = new URLSearchParams({ state: opts.state ?? "open" });
  if (opts.clusterId) query.set("cluster_id", opts.clusterId);
  if (opts.cursor) query.set("cursor", opts.cursor);
  if (opts.limit) query.set("limit", String(opts.limit));
  return apiFetch<{ ok: boolean; jobs: HpcJob[]; next_cursor: string | null }>(
    `/api/v1/hpc/jobs?${query.toString()}`,
  );
}

export async function fetchHpcJob(xcelsiorJobId: string) {
  return apiFetch<{ ok: boolean; job: HpcJob }>(
    `/api/v1/hpc/jobs/${encodeURIComponent(xcelsiorJobId)}`,
  );
}

export interface HpcJobOutput {
  xcelsior_job_id: string;
  cluster_id: string | null;
  slurm_job_id: string;
  stream: "out" | "err";
  content: string;
  truncated: boolean;
  /** The settled job's last copy: it will not change again. */
  final: boolean;
  settled: boolean;
  fetched_at: string | null;
  fetched_age_seconds: number | null;
  /** A fetch is queued for the reconciler's next pass; read again after the interval. */
  refresh_pending: boolean;
  poll_interval_seconds: number;
  fetch_error_code: string | null;
}

export async function fetchHpcJobOutput(xcelsiorJobId: string, stream: "out" | "err" = "out") {
  return apiFetch<{ ok: boolean; output: HpcJobOutput }>(
    `/api/v1/hpc/jobs/${encodeURIComponent(xcelsiorJobId)}/output?stream=${stream}`,
  );
}

/** One accounting record of a settled job: a requeued job has one per run. */
export interface HpcBillingSegment {
  segment_id: string;
  mapping_id: string;
  run_index: number;
  cluster_id: string;
  slurm_job_id: string;
  xcelsior_job_id: string;
  slurm_state: string;
  started_at: string | null;
  ended_at: string | null;
  elapsed_seconds: number;
  suspended_seconds: number;
  time_limit_seconds: number | null;
  gpu_count: number;
  cpu_count: number;
  node_count: number;
  billable_seconds: number;
  /** The written rule that decided `billable_seconds`, e.g. `ran_to_end`. */
  billing_rule: string;
  gpu_seconds: number;
  rate_micros_per_gpu_hour: number | null;
  /** What the rate card would charge; null when the cluster is not priced. */
  shadow_cost_micros: number | null;
  charged: boolean;
  meter_id: string | null;
}

/** One cluster's ledger against its own accounting for one day. */
export interface HpcBillingDriftDay {
  cluster_id: string;
  day: string;
  sacct_gpu_seconds: number;
  ledger_gpu_seconds: number;
  sacct_records: number;
  ledger_records: number;
  drift_pct: number | null;
  within_tolerance: boolean;
  unmatched: Record<string, unknown>;
  checked_at: string | null;
}

export interface HpcBilling {
  ok: boolean;
  days: number;
  tolerance_pct: number;
  /** The whole window, not the page of segments. */
  totals: {
    segments: number;
    jobs: number;
    gpu_seconds: number;
    billable_seconds: number;
    shadow_cost_micros: number;
    charged_micros: number;
    charged_segments: number;
    unpriced_segments: number;
  };
  drift: HpcBillingDriftDay[];
  segments: HpcBillingSegment[];
  next_cursor: string | null;
}

export async function fetchHpcBilling(
  opts: { clusterId?: string; days?: number; cursor?: string | null; limit?: number } = {},
) {
  const query = new URLSearchParams({ days: String(opts.days ?? 14) });
  if (opts.clusterId) query.set("cluster_id", opts.clusterId);
  if (opts.cursor) query.set("cursor", opts.cursor);
  if (opts.limit) query.set("limit", String(opts.limit));
  return apiFetch<HpcBilling>(`/api/v1/hpc/billing?${query.toString()}`);
}

export type HpcSubmissionState = "pending" | "submitting" | "submitted" | "unknown" | "rejected" | "lost";
export type HpcSubmissionScope = HpcSubmissionState | "open" | "all";

/** One submission intent, written before any `sbatch`. */
export interface HpcSubmission {
  submission_name: string;
  cluster_id: string;
  xcelsior_job_id: string;
  attempt_id: string;
  state: HpcSubmissionState;
  slurm_job_id: string | null;
  sbatch_calls: number;
  checks: number;
  error_code: string | null;
  error: string | null;
  created_at: string | null;
  submit_started_at: string | null;
  submitted_at: string | null;
  last_check_at: string | null;
  resolved_at: string | null;
}

export async function fetchHpcSubmissions(
  opts: { state?: HpcSubmissionScope; clusterId?: string; cursor?: string | null; limit?: number } = {},
) {
  const query = new URLSearchParams({ state: opts.state ?? "all" });
  if (opts.clusterId) query.set("cluster_id", opts.clusterId);
  if (opts.cursor) query.set("cursor", opts.cursor);
  if (opts.limit) query.set("limit", String(opts.limit));
  return apiFetch<{
    ok: boolean;
    counts: Record<HpcSubmissionState, number>;
    submissions: HpcSubmission[];
    next_cursor: string | null;
  }>(`/api/v1/hpc/submissions?${query.toString()}`);
}

// ── Events SSE ────────────────────────────────────────────────────────
export function createEventSource(url: string = "/api/stream"): EventSource {
  return new EventSource(url, { withCredentials: true });
}

async function _probeEventStream(url: string): Promise<boolean> {
  if (typeof window === "undefined") return false;

  const controller = new AbortController();
  const timeoutId = window.setTimeout(() => controller.abort(), _EVENT_STREAM_PROBE_TIMEOUT_MS);

  try {
    const response = await fetch(url, {
      method: "GET",
      headers: { Accept: "text/event-stream" },
      credentials: "include",
      cache: "no-store",
      signal: controller.signal,
    });
    const contentType = response.headers.get("content-type") ?? "";
    void response.body?.cancel?.().catch(() => undefined);
    return response.ok && contentType.includes("text/event-stream");
  } catch {
    return false;
  } finally {
    window.clearTimeout(timeoutId);
  }
}

export async function isEventStreamAvailable(
  url: string = "/api/stream",
  opts: { force?: boolean } = {},
): Promise<boolean> {
  if (typeof window === "undefined") return false;

  const cacheKey = new URL(url, window.location.origin).href;
  const cached = _eventStreamAvailability.get(cacheKey);
  if (!opts.force && cached && cached.expiresAt > Date.now()) {
    return cached.promise;
  }

  const promise = _probeEventStream(url);
  _eventStreamAvailability.set(cacheKey, {
    expiresAt: Date.now() + _EVENT_STREAM_PROBE_TTL_MS,
    promise,
  });
  return promise;
}

// ── Notifications ─────────────────────────────────────────────────────
export interface Notification {
  id: string;
  user_email: string;
  type: string;
  title: string;
  body: string;
  data: Record<string, unknown>;
  read: number;
  created_at: number;
  action_url?: string;
  entity_type?: string;
  entity_id?: string;
  priority?: number;
}

export interface WebPushSubscriptionPayload {
  endpoint: string;
  expirationTime?: number | null;
  keys: {
    p256dh: string;
    auth: string;
  };
}

export interface WebPushSubscriptionStatus {
  ok: boolean;
  configured: boolean;
  vapid_public_key: string;
  active_subscription_count: number;
}

export async function fetchNotifications(unread = false, limit = 50) {
  const qs = `?unread=${unread}&limit=${limit}`;
  return apiFetch<{ ok: boolean; notifications: Notification[]; unread_count: number }>(
    `/api/notifications${qs}`,
  );
}

export async function fetchUnreadCount() {
  return apiFetch<{ ok: boolean; unread_count: number }>("/api/notifications/unread-count");
}

export async function markNotificationRead(notificationId: string) {
  return apiFetch<{ ok: boolean }>(
    `/api/notifications/${encodeURIComponent(notificationId)}/read`,
    { method: "POST" },
  );
}

export async function markAllNotificationsRead() {
  return apiFetch<{ ok: boolean; marked: number }>("/api/notifications/read-all", {
    method: "POST",
  });
}

export async function deleteNotification(notificationId: string) {
  return apiFetch<{ ok: boolean }>(
    `/api/notifications/${encodeURIComponent(notificationId)}`,
    { method: "DELETE" },
  );
}

export async function fetchPushSubscriptionStatus() {
  try {
    return await apiFetch<WebPushSubscriptionStatus>("/api/notifications/push/subscription");
  } catch (err) {
    if (err instanceof ApiError && (err.status === 404 || err.status === 503)) {
      return {
        ok: false,
        configured: false,
        vapid_public_key: "",
        active_subscription_count: 0,
      };
    }
    throw err;
  }
}

export async function subscribePushNotifications(payload: WebPushSubscriptionPayload) {
  return apiFetch<{ ok: boolean; subscription_id: string }>("/api/notifications/push/subscription", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export async function unsubscribePushNotifications(endpoint: string) {
  return apiFetch<{ ok: boolean; revoked: boolean }>("/api/notifications/push/subscription", {
    method: "DELETE",
    body: JSON.stringify({ endpoint }),
  });
}

// ── Types ─────────────────────────────────────────────────────────────
export interface Host {
  host_id: string;
  owner?: string;
  owner_id?: string;
  provider_id?: string;
  version?: number;
  location_complete?: boolean;
  location_label?: string;
  id?: string;
  hostname?: string;
  ip: string;
  gpu_model: string;
  vram_gb: number;
  status: string;
  /** The published rate of this host's GPU model, the same on any host (renter_rate_per_hour). Absent when the model is unpriced. */
  cost_per_hour: number;
  price_per_hour?: number;
  /** What a renter is billed per GPU-hour on this host; null when the model is unpriced. */
  renter_rate_per_hour?: number | null;
  /** The renter rate less the platform cut settlement takes. */
  host_earns_per_hour?: number | null;
  platform_cut_pct?: number;
  country?: string;
  province?: string;
  region?: string;
  reputation_tier?: string;
  reputation_score?: number;
  verified?: boolean;
  compute_score?: number;
  admitted?: boolean;
  admission_details?: { rejection_reasons?: string[]; recommended_runtime?: string };
  gpu_count?: number;
}

/** A stopped instance's disk, as `GET /instance/{id}` shows it (`control_plane/disk_store.py`). */
export type StoredDisk =
  | { state: "storing" }
  | {
      state: "stored";
      size_bytes: number;
      /** What it is billed now: the stop's rate until `lock_until`, then the day's. */
      rate_micros_per_gb_month: number | null;
      monthly_micros: number | null;
      locked: boolean;
      lock_until: string;
      /** The last stop's disk could not be stored; it starts from the one before. */
      last_store_failed: boolean;
    };

export interface Instance {
  job_id: string;
  id?: string;
  name?: string;
  host_id?: string;
  status: string;
  gpu_model: string;
  gpu_type?: string;
  docker_image: string;
  image?: string;  // raw backend field, normalizeInstance maps this to docker_image
  duration_sec?: number;
  elapsed_sec?: number;
  wait_elapsed_sec?: number;
  /** Finished runs: what their closed meters billed. Running: billed + a live estimate. */
  cost_cad?: number;
  /** True while a run is in progress (the figure includes a live estimate). */
  cost_is_estimate?: boolean;
  rate_per_hour_cad?: number;
  rate_is_estimate?: boolean;
  gpu_display?: string;
  tier?: string;
  pricing_mode?: "on_demand";
  num_gpus?: number;
  submitted_at: number;
  created_at?: number;
  // Connection info (enriched by API when running/completed)
  host_ip?: string;
  host_gpu?: string;
  host_gpu_model?: string;
  host_vram_gb?: number;
  container_id?: string;
  container_name?: string;
  started_at?: string;
  completed_at?: string;
  // Interactive instance fields
  interactive?: boolean;
  ssh_port?: number;
  /**
   * SHA256 host-key fingerprint of the instance's sshd, as the API observed it.
   *
   * `null` is a real, permanent state, not a loading state — non-interactive
   * launches, proxy-terminated hosts whose container legitimately holds no
   * keys, instances predating the rollout, and agents that have not reported
   * yet all produce it. The UI must say "cannot be verified" for those rather
   * than hiding the row, which is what invites a user to accept a key blind.
   *
   * The API returns it **only when a port and a host resolved** — a fingerprint
   * beside the wrong port is a failed verification that reads to the user as an
   * attack. See `routes/instances.py` `_enrich_instance`.
   */
  host_key_fingerprint?: string | null;
  command?: string;
  // SSH setup state reported by the worker after _inject_ssh_keys.
  // Surfaced as a customer-facing notice on the instance detail page
  // when something didn't work (no sshd, daemon failed to start, no
  // keys uploaded, etc).
  ssh_status?: {
    ok: boolean;
    sshd_present: boolean;
    sshd_started: boolean;
    key_count: number;
    /** Auto-generated root password for this instance. Surfaced on the
     *  dashboard so users can connect without uploading an SSH key.
     *  Empty string when password auth isn't available (sshd didn't start). */
    root_password?: string;
    summary: string;
    level: "info" | "warning" | "error";
    elapsed_sec: number;
    ts: number;
  };
  // Volume attachment
  attached_volumes?: {
    volume_id: string;
    name: string;
    size_gb: number;
    mount_path: string;
    mode: string;
    storage_type: string;
    encrypted: boolean;
  }[];
  storage_cost_cad?: number;
  /** Automatic Resume: whether a restart of this machine would save and continue the job. */
  resume_protection?: {
    protected: boolean;
    reason: string;
    message: string;
    /** On a protected run: minutes the machine has to come back before the run ends as a host failure. */
    restart_window_minutes?: number;
  };
  /** Set when the machine running this rental failed mid-run (billing/host_failures.py). */
  host_failure?: HostFailure | null;
  /** Whether a stop stores the container's disk (the platform runs a disk registry). */
  stop_keeps_disk?: boolean;
  /** A stopped instance's disk: being stored, stored (with what it costs now), or none. */
  stored_disk?: StoredDisk | null;
  volume_ids?: string[];
  // Queue diagnostics
  queue_reason?: string;
  queue_reason_detail?: string;
  relaunch_count?: number;
  retries?: number;
  updated_at?: number;
  failure_reason?: string;
  // Provenance: launched from a saved template
  source_template_id?: string;
  // Raw payload from backend (some fields not promoted to top-level)
  payload?: {
    source_template_id?: string;
    [key: string]: unknown;
  };
}

/** What a host failure did to a rental: the credit, and the front of the line on another machine. */
export interface HostFailure {
  cause: "stopped_responding" | "restart_limit" | "restore_failed" | "host_fault" | "evicted";
  /** The failure credit added to the balance (platform credit, usage only), in micros. */
  credit_micros: number;
  /** "limit_reached" when the account had its most failure credits for the window. */
  credit_withheld?: "limit_reached" | null;
  credit_limit?: number;
  credit_window_days?: number;
  gpu_model?: string;
  num_gpus?: number;
  relaunch: {
    state: "offered" | "starting" | "started" | "expired";
    /** True when the renter chose at launch to start a new rental on another machine at once. */
    automatic: boolean;
    /** Epoch seconds the offer to relaunch ends. */
    expires_at: number;
    /** The new rental, once created. */
    job_id?: string | null;
    error?: string | null;
  };
  /** The same facts in one English paragraph, as the instance log states them. */
  message: string;
}

/** @deprecated Use Instance instead */
export type Job = Instance;

export interface Wallet {
  customer_id: string;
  balance_cad: number;
  balance?: number;
  currency: string;
  available_cad?: number;
  held_cad?: number;
  status?: string;
  low_balance?: boolean;
  low_balance_threshold_cad?: number;
  hard_stop?: boolean;
  /** At zero balance: when the hold began and when stopped disks and volumes are deleted (Unix seconds). */
  disk_hold?: { zero_since: number; deletes_at: number } | null;
}

/**
 * What a listing shows of its host's evidence (`hosts/host_evidence.py`,
 * `evidence_badge`): verification freshness, the latest benchmark, reputation
 * and the 30-day job success rate. Times are Unix seconds. Every field can be
 * null: a host with no rows reads `unverified` with no numbers.
 */
export interface HostEvidenceBadge {
  verification: "verified" | "overdue" | "deverified" | "unverified" | "pending" | string;
  last_check_at: number | null;
  next_check_at: number | null;
  benchmark: {
    ran_at: number | null;
    bench_version: string;
    verdict: "pass" | "fail" | "unknown" | "";
    fp16_tflops: number | null;
    memory_bandwidth_gbps: number | null;
    allocatable_vram_gb: number | null;
    temp_peak_c: number | null;
    thermal_throttle_share: number | null;
  } | null;
  reputation_tier: string | null;
  reputation_score: number | null;
  job_success_rate: number | null;
}

/** One xcelsior-bench run as the evidence model summarizes it. */
export interface HostBenchmark {
  ran_at: number | null;
  bench_version: string;
  verdict: "pass" | "fail" | "unknown" | "";
  faults: string[];
  gpu_model: string;
  fp16_tflops: number | null;
  bf16_tflops: number | null;
  memory_bandwidth_gbps: number | null;
  allocatable_vram_gb: number | null;
  pcie_h2d_gbps: number | null;
  pcie_d2h_gbps: number | null;
  sustained: {
    duration_s: number | null;
    sm_clock_p50_mhz: number | null;
    sm_clock_min_mhz: number | null;
    temp_peak_c: number | null;
    thermal_throttle_share: number | null;
    power_fault_share: number | null;
    power_cap_share: number | null;
  };
  driver_version: string;
  cuda_version: string;
}

/** A host's evidence in full (`GET /api/v2/hosts/{id}/evidence`, and the host page). */
export interface HostEvidence {
  host_id: string;
  verification: {
    state: string;
    freshness: string;
    overdue: boolean;
    last_verified_at: number | null;
    last_check_at: number | null;
    next_check_at: number | null;
  };
  benchmark: HostBenchmark | null;
  benchmark_history?: { ran_at: number | null; bench_version: string; verdict: string }[];
  reputation: { tier: string | null; score: number | null };
  jobs: {
    window_days: number;
    runs_ended: number;
    host_fault_failures: number;
    success_rate: number | null;
  };
  /** GPUs running compute processes outside Xcelsior (agent 2.4.0+); null when none. */
  outside_use?: { gpus: number; processes: number; vram_mb: number } | null;
}

export interface MarketplaceListing {
  id?: string;
  host_id: string;
  hostname?: string;
  gpu_model: string;
  vram_gb: number;
  /** The most VRAM one job can be granted: less than vram_gb when the host shares the card with its own work. */
  placeable_vram_gb?: number;
  /** The GPU model's published rate: what a launch on this listing is billed. */
  price_per_hour_cad: number;
  status: string;
  country?: string;
  province?: string;
  region?: string;
  // `reputation_score` / `reputation_tier` were typed here and never sent;
  // reputation comes with the rest of the host's evidence.
  evidence?: HostEvidenceBadge;
}

export interface TelemetrySnapshot {
  timestamp: number;
  received_at: number;
  stale: boolean;
  metrics: Record<string, unknown>;
}

export interface TelemetryData {
  utilization: number | null;
  temp: number | null;
  memory_used_gb: number | null;
  memory_total_gb: number | null;
  power_draw_w: number | null;
  active_jobs: number | null;
  net_rx_mbps: number | null;
  net_tx_mbps: number | null;
  disk_read_mb_s: number | null;
  disk_write_mb_s: number | null;
  stale: boolean;
}

export interface PricingReference {
  gpu_model: string;
  on_demand_cad: number;
}

export interface ReputationEntry {
  entity_id: string;
  user_id?: string;
  score: number;
  tier: string;
  rank: number;
  jobs_completed?: number;
  uptime?: number;
  gpu_model?: string;
  reliability_score?: number;
}

export interface InstanceLog {
  timestamp: number | string;
  level?: string;
  message: string;
  line?: string;
  stream?: string;
}

/** @deprecated Use InstanceLog instead */
export type JobLog = InstanceLog;

export interface VerifiedHost {
  host_id: string;
  gpu_model?: string;
  overall_score: number;
  /** Unix seconds. Typed as a string, it was passed to `new Date()` as
   *  milliseconds and every host read as last checked in January 1970. */
  last_check: number | null;
  next_check_at?: number | null;
  /** `verified` past its next check plus the grace reads `overdue`. */
  freshness?: string;
  gpu_fingerprint?: string;
  status: string;
  deverify_reason?: string;
  evidence?: HostEvidenceBadge;
}

/**
 * One row of `/api/billing/wallet/{id}/history`, as the API actually sends it.
 *
 * This type used to describe a row that did not exist — `type` (the API says
 * `tx_type`), `created_at` as a string (it is Unix seconds), `amount_cad` (the
 * API sent only integer micros). TypeScript enforced the fiction, so the
 * billing page crashed on `amount_cad.toFixed`, dated every transaction 1970,
 * and never showed refunds, all with the compiler satisfied.
 */
export interface WalletTransaction {
  tx_id: string;
  /** "deposit", "charge", "refund", … */
  tx_type: string;
  /** CAD, derived at the API boundary from `amount_micros`. */
  amount_cad: number;
  amount_micros?: number;
  balance_after_cad?: number;
  description?: string;
  job_id?: string;
  /** Unix seconds. */
  created_at: number;
}

/** A wallet transaction's time, from the API's Unix seconds. */
export function walletTxTime(tx: Pick<WalletTransaction, "created_at">): string {
  return tx.created_at ? new Date(tx.created_at * 1000).toLocaleString() : "-";
}

export interface Invoice {
  invoice_id: string;
  /** Half-open billing period in Unix seconds (UTC). */
  period_start: number;
  period_end: number;
  total_cad: number;
  subtotal_cad: number;
  tax_cad: number;
  tax_rate: number;
  line_items: number;
  status: string;
}

export interface UsageStatement {
  invoice_id: string;
  customer_id: string;
  period_start: number;
  period_end: number;
  currency: string;
  status: string;
  subtotal_cad: number;
  tax_amount_cad: number;
  total_cad: number;
  line_items: {
    description: string;
    category: string;
    quantity: number;
    unit: string;
    unit_price_cad: number;
    subtotal_cad: number;
    gpu_model: string;
    job_id: string;
  }[];
}

export interface Payout {
  job_id: string;
  provider_id: string;
  total_cad: number;
  provider_share_cad: number;
  platform_share_cad: number;
  gst_hst_cad: number;
  stripe_transfer_id?: string;
  paypal_capture_id?: string;
  payment_rail?: string;
  created_at: string;
}

export interface OAuthClientInfo {
  client_id: string;
  client_name: string;
  client_type: string;
  redirect_uris: string[];
  grant_types: string[];
  scopes: string[];
  is_first_party: boolean;
  created_by_email?: string | null;
  workspace_customer_id?: string | null;
  team_id?: string | null;
  workspace_label?: "personal" | "team";
  status?: string;
  created_at?: number;
  updated_at?: number;
  last_used?: number | null;
  client_secret_preview?: string | null;
}

export interface ConsentRecord {
  consent_id: string;
  entity_id: string;
  consent_type: string;
  granted_at: string;
  details?: Record<string, unknown>;
}

export interface ArtifactEntry {
  artifact_id: string;
  job_id: string;
  filename: string;
  artifact_type: string;
  size_bytes?: number;
  storage_policy?: string;
  created_at: string | number;
}

// ── v2 Types ──────────────────────────────────────────────────────────

export interface GPUOffer {
  offer_id: string;
  provider_id: string;
  host_id: string;
  gpu_model: string;
  gpu_count_total: number;
  gpu_count_available: number;
  vram_gb: number;
  /** The most VRAM one job can be granted: less than vram_gb when the host shares the card with its own work. */
  placeable_vram_gb?: number;
  /** What a launch on this offer is billed: its GPU model's published rate, the same on any host. Null when the model is unpriced. */
  rate_micros_per_hour: number | null;
  price_per_hour_cad: number | null;
  region: string;
  available: boolean;
  evidence: HostEvidenceBadge;
}

export interface ServerlessPricing {
  billing_model: string;
  rate_per_hour_cad: number;
  rate_per_second_cad_per_worker: number;
  rate_cents_per_second_per_worker: number;
  gpu_count: number;
  formula: string;
  token_billing?: boolean;
  input_price_cad_per_m?: number;
  output_price_cad_per_m?: number;
  cached_input_price_cad_per_m?: number;
  token_formula?: string;
}

export interface ServerlessEndpoint {
  endpoint_id: string;
  owner_id: string;
  name?: string;
  model_id: string;
  model_name?: string;
  model_ref?: string;
  model_revision?: string;
  gpu_type: string;
  gpu_tier?: string;
  gpu_count?: number;
  region: string;
  docker_image: string;
  image_ref?: string;
  mode: string;
  managed_engine?: string;
  vanity_slug?: string;
  invoke_path?: string;
  startup_command?: string;
  http_port?: number;
  health_endpoint?: string;
  health_check_path?: string;
  cuda_version?: string;
  scaling_policy_type?: string;
  scaling_policy_value?: number;
  execution_mode?: "sync" | "async";
  queue_timeout_sec?: number;
  status: string;
  min_workers: number;
  max_workers: number;
  max_concurrency?: number;
  idle_timeout_sec?: number;
  total_requests: number;
  total_gpu_seconds?: number;
  total_tokens_generated?: number;
  total_cost_cad: number;
  openai_base_url?: string;
  pricing?: ServerlessPricing;
  cost_per_hour_cad?: number;
  created_at: number;
  updated_at: number;
}

export interface ServerlessEndpointMetrics {
  endpoint_id: string;
  window_sec: number;
  total_requests: number;
  window_requests: number;
  jobs_completed: number;
  jobs_failed: number;
  jobs_cancelled: number;
  success_rate: number;
  error_rate: number;
  queue_depth: number;
  avg_queue_ms: number;
  avg_execution_ms: number;
  avg_gpu_seconds: number;
  total_gpu_seconds: number;
  tokens_per_sec: number;
  ttft_p95_ms?: number;
  kv_cache_hit_rate?: number;
  total_input_tokens?: number;
  total_cached_tokens?: number;
  total_output_tokens: number;
  total_cost_cad: number;
  active_workers: number;
  idle_workers: number;
  busy_workers: number;
  booting_workers?: number;
}

export interface ServerlessWorker {
  worker_id: string;
  endpoint_id: string;
  state: string;
  host_id?: string;
  gpu_count?: number;
  current_concurrency?: number;
  scheduler_job_id?: string;
  allocated_at?: number;
  ready_at?: number;
  released_at?: number;
  last_heartbeat_at?: number;
  error_message?: string;
  created_at?: number;
  updated_at?: number;
}

export interface ServerlessWarmStatus {
  endpoint_id: string;
  state: "scaled_down" | "starting" | "booting" | "ready" | "failed" | string;
  ready_count: number;
  booting_count: number;
  active_count: number;
  max_workers?: number;
  worker?: ServerlessWorker | null;
  workers: ServerlessWorker[];
}

export interface ServerlessWorkerTelemetry {
  gpu_util_pct: number;
  gpu_memory_pct: number;
  gpu_memory_used_gb: number;
  gpu_memory_total_gb: number;
  cpu_util_pct: number;
  system_memory_pct: number;
  stale: boolean;
  received_at: number;
}

export interface ServerlessWorkerLogLine {
  timestamp?: number;
  ts?: number;
  level?: string;
  line?: string;
  message?: string;
}

export interface ServerlessJob {
  job_id: string;
  endpoint_id: string;
  worker_id?: string;
  status: string;
  created_at?: number;
  queued_at?: number;
  started_at?: number;
  finished_at?: number;
  gpu_seconds?: number;
  cold_start_seconds?: number;
  cost_cad?: number;
  output_tokens?: number;
  error?: unknown;
  output?: unknown;
}

export interface ServerlessApiKey {
  key_id: string;
  name: string;
  key_prefix: string;
  scopes?: string;
  created_at?: number;
  last_used_at?: number;
}

export interface ServerlessApiKeyCreated extends ServerlessApiKey {
  api_key: string;
}

export interface ServerlessJobStatus {
  id: string;
  status: string;
  output?: unknown;
  error?: unknown;
  queued_at?: number;
  started_at?: number;
  finished_at?: number;
  gpu_seconds?: number;
  cold_start_seconds?: number;
  cost_cad?: number;
}

export interface GpuAvailability {
  gpu_model: string;
  vram_gb: number;
  /** The most VRAM one job can be granted: less than vram_gb when the host shares the card with its own work. */
  placeable_vram_gb?: number;
  region: string;
  province: string;
  count_available: number;
  price_per_hour_cad: number;
  /** The hosts this row aggregates, and how many of them are verified. */
  host_ids?: string[];
  evidence?: {
    hosts: number;
    verified: number;
    overdue: number;
    latest_benchmark_at: number | null;
  };
}

/** One admitted GPU model in one region, from `/api/v2/gpu/available`. */
export interface GpuInventoryRow {
  gpu_model: string;
  vram_gb: number;
  /** The most VRAM one job can be granted: less than vram_gb when the host shares the card with its own work. */
  placeable_vram_gb?: number;
  region: string;
  province: string;
  count_total: number;
  count_available: number;
  count_allocated: number;
  count_unavailable: number;
}

export interface Volume {
  volume_id: string;
  owner_id: string;
  name: string;
  storage_type: string;
  size_gb: number;
  region: string;
  encrypted: boolean;
  status: string;
  created_at: number;
  price_per_gb_month_cad?: number;
  monthly_cost_cad?: number;
  attached_to?: string | null;
}

// ── v2 Marketplace API ────────────────────────────────────────────────

export async function searchMarketplaceV2(params: {
  gpu_model?: string;
  min_vram_gb?: number;
  max_price_cents?: number;
  region?: string;
  min_reputation?: number;
  verified_only?: boolean;
  sort_by?: "price" | "reputation" | "region" | "vram";
  limit?: number;
}) {
  return apiFetch<{ ok: boolean; offers: GPUOffer[]; count: number }>(
    "/api/v2/marketplace/search",
    { method: "POST", body: JSON.stringify(params) },
  );
}

export async function fetchMarketplaceStatsV2() {
  // `avg_cad_per_hour`, not `avg_price` — the latter is not a key this route
  // has ever sent, so `Number(m.avg_price ?? 0)` on the analytics page was
  // always exactly 0.
  return apiFetch<{
    ok: boolean;
    total_offers: number;
    total_gpus: number;
    avg_cad_per_hour: number;
    cheapest_cad_per_hour: number;
    currency: string;
  }>(
    "/api/v2/marketplace/stats",
  );
}

// ── v2 Inference API ──────────────────────────────────────────────────

export async function fetchAvailableGPUs() {
  /**
   * `gpus`: the free GPUs, with price. `inventory`: every admitted GPU, free or
   * busy. verified_only: only currently verified hosts take jobs, so only their
   * GPUs are listed.
   */
  return apiFetch<{
    ok: boolean;
    gpus: GpuAvailability[];
    inventory?: GpuInventoryRow[];
    verified_only?: boolean;
  }>("/api/v2/gpu/available");
}

export type ServerlessEndpointCreatePayload = {
  name?: string;
  mode?: string;
  managed_engine?: string;
  model_name?: string;
  model_ref?: string;
  source_type?: string;
  source_ref?: string;
  source_ref_branch?: string;
  gpu_type?: string;
  gpu_tier?: string;
  gpu_count?: number;
  region?: string;
  docker_image?: string;
  image_ref?: string;
  min_workers?: number;
  max_workers?: number;
  max_concurrency?: number;
  idle_timeout_sec?: number;
  scaledown_window_sec?: number;
  scaling_policy_type?: string;
  scaling_policy_value?: number;
  execution_mode?: "sync" | "async";
  queue_timeout_sec?: number;
  health_endpoint?: string;
  health_check_path?: string;
  startup_command?: string;
  http_port?: number;
  cuda_version?: string;
  request_timeout_sec?: number;
  env?: Record<string, string>;
};

export async function getServerlessEnabled() {
  return apiFetch<{
    ok: boolean;
    enabled: boolean;
    global_enabled?: boolean;
    allowlist_active?: boolean;
  }>("/api/v2/serverless/enabled");
}

export async function createServerlessEndpoint(data: ServerlessEndpointCreatePayload) {
  return apiFetch<{ ok: boolean; endpoint: ServerlessEndpoint }>(
    "/api/v2/serverless/endpoints",
    { method: "POST", body: JSON.stringify(data) },
  );
}

export async function listServerlessEndpoints() {
  return apiFetch<{ ok: boolean; endpoints: ServerlessEndpoint[] }>(
    "/api/v2/serverless/endpoints",
  );
}

export async function getServerlessEndpoint(endpointId: string) {
  return apiFetch<{ ok: boolean; endpoint: ServerlessEndpoint }>(
    `/api/v2/serverless/endpoints/${encodeURIComponent(endpointId)}`,
  );
}

export async function patchServerlessEndpoint(
  endpointId: string,
  data: Partial<{
    name: string;
    min_workers: number;
    max_workers: number;
    max_concurrency: number;
    idle_timeout_sec: number;
    scaling_policy_type: string;
    scaling_policy_value: number;
    keep_warm: boolean;
    execution_mode: "sync" | "async";
    queue_timeout_sec: number;
  }>,
) {
  return apiFetch<{ ok: boolean; endpoint: ServerlessEndpoint }>(
    `/api/v2/serverless/endpoints/${encodeURIComponent(endpointId)}`,
    { method: "PATCH", body: JSON.stringify(data) },
  );
}

export async function getServerlessEndpointHealth(endpointId: string) {
  return apiFetch<{ ok: boolean; health: Record<string, unknown> }>(
    `/api/v2/serverless/endpoints/${encodeURIComponent(endpointId)}/health`,
  );
}

export async function getServerlessEndpointMetrics(endpointId: string, sinceHours = 24) {
  return apiFetch<{ ok: boolean; metrics: ServerlessEndpointMetrics }>(
    `/api/v2/serverless/endpoints/${encodeURIComponent(endpointId)}/metrics?since_hours=${sinceHours}`,
  );
}

export async function getServerlessEndpointUsage(endpointId: string) {
  return apiFetch<{ ok: boolean; usage: Record<string, unknown> }>(
    `/api/v2/serverless/endpoints/${encodeURIComponent(endpointId)}/usage`,
  );
}

export async function listServerlessWorkers(endpointId: string) {
  return apiFetch<{ ok: boolean; workers: ServerlessWorker[] }>(
    `/api/v2/serverless/endpoints/${encodeURIComponent(endpointId)}/workers`,
  );
}

export async function warmServerlessEndpoint(endpointId: string) {
  return apiFetch<{ ok: boolean; warm: ServerlessWarmStatus }>(
    `/api/v2/serverless/endpoints/${encodeURIComponent(endpointId)}/warm`,
    { method: "POST" },
  );
}

export async function getServerlessWorkerLogs(endpointId: string, workerId: string, limit = 100) {
  return apiFetch<{ ok: boolean; worker_id: string; job_id: string | null; logs: ServerlessWorkerLogLine[] }>(
    `/api/v2/serverless/endpoints/${encodeURIComponent(endpointId)}/workers/${encodeURIComponent(workerId)}/logs?limit=${limit}`,
  );
}

export async function getServerlessWorkerTelemetry(endpointId: string, workerId: string) {
  return apiFetch<{
    ok: boolean;
    worker_id: string;
    host_id: string | null;
    telemetry: ServerlessWorkerTelemetry | null;
    stale: boolean;
    state?: "waiting" | "ready" | "stale" | "unavailable" | string;
    reason?: string;
  }>(
    `/api/v2/serverless/endpoints/${encodeURIComponent(endpointId)}/workers/${encodeURIComponent(workerId)}/telemetry`,
  );
}

export function createServerlessWorkerLogStream(endpointId: string, workerId: string): EventSource {
  return new EventSource(
    `/api/v2/serverless/endpoints/${encodeURIComponent(endpointId)}/workers/${encodeURIComponent(workerId)}/logs/stream`,
    { withCredentials: true },
  );
}

export async function listServerlessJobs(endpointId: string) {
  return apiFetch<{ ok: boolean; jobs: ServerlessJob[] }>(
    `/api/v2/serverless/endpoints/${encodeURIComponent(endpointId)}/jobs`,
  );
}

export async function createServerlessKey(
  endpointId: string,
  data: { name?: string; scopes?: string; rate_limit_rpm?: number } = {},
) {
  return apiFetch<{ ok: boolean; key: ServerlessApiKeyCreated }>(
    `/api/v2/serverless/endpoints/${encodeURIComponent(endpointId)}/keys`,
    { method: "POST", body: JSON.stringify(data) },
  );
}

export async function listServerlessKeys(endpointId: string) {
  return apiFetch<{ ok: boolean; keys: ServerlessApiKey[] }>(
    `/api/v2/serverless/endpoints/${encodeURIComponent(endpointId)}/keys`,
  );
}

export async function revokeServerlessKey(endpointId: string, keyId: string) {
  return apiFetch<{ ok: boolean }>(
    `/api/v2/serverless/endpoints/${encodeURIComponent(endpointId)}/keys/${encodeURIComponent(keyId)}`,
    { method: "DELETE" },
  );
}

export async function runServerlessJob(
  endpointId: string,
  input: Record<string, unknown>,
  opts: { webhook?: string; idempotencyKey?: string } = {},
) {
  const headers: Record<string, string> = {};
  if (opts.idempotencyKey) headers["Idempotency-Key"] = opts.idempotencyKey;
  return apiFetch<{ id: string; status: string; warm?: ServerlessWarmStatus }>(
    `/v1/serverless/${encodeURIComponent(endpointId)}/run`,
    { method: "POST", body: JSON.stringify({ input, webhook: opts.webhook }), headers },
  );
}

export async function runServerlessJobSync(
  endpointId: string,
  input: Record<string, unknown>,
) {
  return apiFetch<ServerlessJobStatus>(
    `/v1/serverless/${encodeURIComponent(endpointId)}/runsync`,
    { method: "POST", body: JSON.stringify({ input }) },
  );
}

export async function runServerlessTestJob(
  endpointId: string,
  input: Record<string, unknown>,
) {
  return apiFetch<{ id: string; status: string; warm?: ServerlessWarmStatus; billing_exempt?: boolean }>(
    `/api/v2/serverless/endpoints/${encodeURIComponent(endpointId)}/test/run`,
    { method: "POST", body: JSON.stringify({ input }) },
  );
}

export async function runServerlessTestJobSync(
  endpointId: string,
  input: Record<string, unknown>,
) {
  return apiFetch<ServerlessJobStatus & { billing_exempt?: boolean }>(
    `/api/v2/serverless/endpoints/${encodeURIComponent(endpointId)}/test/runsync`,
    { method: "POST", body: JSON.stringify({ input }) },
  );
}

export async function getServerlessJobStatus(endpointId: string, jobId: string) {
  return apiFetch<ServerlessJobStatus>(
    `/v1/serverless/${encodeURIComponent(endpointId)}/status/${encodeURIComponent(jobId)}`,
  );
}

export async function cancelServerlessJob(endpointId: string, jobId: string) {
  return apiFetch<{ id: string; status: string }>(
    `/v1/serverless/${encodeURIComponent(endpointId)}/cancel/${encodeURIComponent(jobId)}`,
    { method: "POST" },
  );
}

export function createServerlessJobStream(
  endpointId: string,
  jobId: string,
  afterSeq = 0,
): EventSource {
  const qs = afterSeq > 0 ? `?after_seq=${afterSeq}` : "";
  return new EventSource(
    `/v1/serverless/${encodeURIComponent(endpointId)}/stream/${encodeURIComponent(jobId)}${qs}`,
    { withCredentials: true },
  );
}

export async function serverlessOpenAIChat(
  endpointId: string,
  body: {
    model: string;
    messages: Array<{ role: string; content: string }>;
    max_tokens?: number;
    temperature?: number;
    stream?: boolean;
  },
  onChunk?: (text: string) => void,
): Promise<string> {
  const res = await fetch(
    `/api/v2/serverless/endpoints/${encodeURIComponent(endpointId)}/test/openai/v1/chat/completions`,
    {
      method: "POST",
      credentials: "include",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    },
  );
  if (!res.ok) {
    const errBody = await res.json().catch(() => ({}));
    throw new ApiError(
      res.status,
      errBody?.detail || errBody?.error?.message || errBody?.message || res.statusText,
      errBody,
    );
  }
  if (!body.stream || !onChunk) {
    const data = await res.json();
    return data?.choices?.[0]?.message?.content ?? JSON.stringify(data);
  }
  const reader = res.body?.getReader();
  if (!reader) throw new Error("No response body");
  const decoder = new TextDecoder();
  let full = "";
  let buffer = "";
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const lines = buffer.split("\n");
    buffer = lines.pop() ?? "";
    for (const line of lines) {
      if (!line.startsWith("data: ")) continue;
      const payload = line.slice(6).trim();
      if (payload === "[DONE]") continue;
      try {
        const parsed = JSON.parse(payload);
        const delta = parsed?.choices?.[0]?.delta?.content;
        if (delta) {
          full += delta;
          onChunk(delta);
        }
      } catch {
        // skip malformed SSE lines
      }
    }
  }
  return full;
}

export async function deleteServerlessEndpoint(endpointId: string) {
  return apiFetch<{ ok: boolean }>(
    `/api/v2/serverless/endpoints/${encodeURIComponent(endpointId)}`,
    { method: "DELETE" },
  );
}

// ── v2 Volumes API ────────────────────────────────────────────────────

export async function createVolume(data: {
  name: string;
  size_gb?: number;
  region?: string;
  encrypted?: boolean;
}) {
  return apiFetch<{ ok: boolean; volume: Volume }>(
    "/api/v2/volumes",
    { method: "POST", body: JSON.stringify(data) },
  );
}

export async function listVolumes() {
  return apiFetch<{ ok: boolean; volumes: Volume[] }>("/api/v2/volumes");
}

export async function deleteVolume(volumeId: string) {
  return apiFetch<{ ok: boolean }>(
    `/api/v2/volumes/${encodeURIComponent(volumeId)}`,
    { method: "DELETE" },
  );
}

export async function attachVolume(volumeId: string, instanceId: string, mountPath = "/workspace") {
  return apiFetch<{ ok: boolean; attachment: Record<string, unknown>; region_warning?: string }>(
    `/api/v2/volumes/${encodeURIComponent(volumeId)}/attach`,
    { method: "POST", body: JSON.stringify({ instance_id: instanceId, mount_path: mountPath }) },
  );
}

export async function detachVolume(volumeId: string) {
  return apiFetch<{ ok: boolean }>(
    `/api/v2/volumes/${encodeURIComponent(volumeId)}/detach`,
    { method: "POST" },
  );
}

export async function listAvailableVolumes() {
  return apiFetch<{ ok: boolean; volumes: Volume[] }>("/api/v2/volumes/available");
}

export async function renameVolume(volumeId: string, name: string) {
  return apiFetch<{ ok: boolean; volume: { volume_id: string; name: string } }>(
    `/api/v2/volumes/${encodeURIComponent(volumeId)}`,
    { method: "PATCH", body: JSON.stringify({ name }) },
  );
}

export async function retryVolume(volumeId: string) {
  return apiFetch<{ ok: boolean; volume: Volume }>(
    `/api/v2/volumes/${encodeURIComponent(volumeId)}/retry`,
    { method: "POST" },
  );
}

export interface VolumeSnapshot {
  snapshot_id: string;
  volume_id: string;
  label?: string;
  size_bytes?: number;
  created_at?: number;
  status?: string;
}

export async function createVolumeSnapshot(volumeId: string, label = "") {
  return apiFetch<{ ok: boolean; snapshot: VolumeSnapshot }>(
    `/api/v2/volumes/${encodeURIComponent(volumeId)}/snapshots`,
    { method: "POST", body: JSON.stringify({ label }) },
  );
}

export async function listVolumeSnapshots(volumeId: string) {
  return apiFetch<{ ok: boolean; snapshots: VolumeSnapshot[] }>(
    `/api/v2/volumes/${encodeURIComponent(volumeId)}/snapshots`,
  );
}

export async function deleteVolumeSnapshot(volumeId: string, snapshotId: string) {
  return apiFetch<{ ok: boolean }>(
    `/api/v2/volumes/${encodeURIComponent(volumeId)}/snapshots/${encodeURIComponent(snapshotId)}`,
    { method: "DELETE" },
  );
}

// ── v2 Billing API ────────────────────────────────────────────────────

export async function configureAutoTopup(data: {
  enabled: boolean;
  amount_cad?: number;
  threshold_cad?: number;
  stripe_payment_method_id?: string;
}) {
  return apiFetch<{ ok: boolean }>(
    "/api/v2/billing/auto-topup",
    { method: "POST", body: JSON.stringify(data) },
  );
}

export async function fetchAutoTopup() {
  return apiFetch<{
    ok: boolean;
    auto_topup: {
      enabled: boolean;
      amount_cad: number;
      threshold_cad: number;
      payment_method_id: string;
      has_payment_method: boolean;
    };
  }>("/api/v2/billing/auto-topup");
}

export interface SavedPaymentMethod {
  id: string;
  brand: string;
  last4: string;
  exp_month: number | null;
  exp_year: number | null;
  is_default: boolean;
}

export interface SavedWalletPaymentMethod {
  id: string;
  type: "link";
  email: string;
}

export async function createBillingPortalSession() {
  return apiFetch<{
    ok: boolean;
    url: string;
    session_id: string;
    stripe_customer_id: string;
  }>("/api/billing/portal-session", { method: "POST" });
}

export async function createSetupIntent() {
  return apiFetch<{
    ok: boolean;
    client_secret: string;
    setup_intent_id: string;
    stripe_customer_id: string;
  }>("/api/billing/setup-intent", { method: "POST" });
}

export async function fetchPaymentMethods() {
  return apiFetch<{ ok: boolean; payment_methods: SavedPaymentMethod[]; wallet_payment_methods?: SavedWalletPaymentMethod[] }>(
    "/api/billing/payment-methods",
  );
}

export async function deletePaymentMethod(paymentMethodId: string) {
  return apiFetch<{ ok: boolean; payment_method_id: string }>(
    `/api/billing/payment-methods/${encodeURIComponent(paymentMethodId)}`,
    { method: "DELETE" },
  );
}

// ── v2 Cloud Burst API ────────────────────────────────────────────────

export async function fetchBurstStatus() {
  return apiFetch<{
    ok: boolean; enabled: boolean; budget_cad: number; total_spent_cad: number;
    budget_remaining_cad: number; max_instances: number;
    by_status: Record<string, { count: number; spent: number }>;
  }>(
    "/api/v2/burst/status",
  );
}

// ── Device sign-in (RFC 8628) ─────────────────────────────────────────

/** Approve a terminal's device code for the signed-in account. */
export async function approveDeviceCode(userCode: string) {
  return apiFetch<{ ok: boolean; user_code: string; message?: string }>("/api/auth/verify", {
    method: "POST",
    body: JSON.stringify({ user_code: userCode }),
  });
}

// ── Email Verification ────────────────────────────────────────────────

// ── Email consent (CASL) ─────────────────────────────────────────────
// api/routes/privacy.py. `product_updates` is the monthly what's-new email.

export interface EmailConsent {
  purpose: string;
  consent_type: "express" | "implied";
  granted_at: string | null;
  expires_at: string | null;
  withdrawn_at: string | null;
  active: boolean;
}

export async function fetchEmailConsents() {
  return apiFetch<{ ok: boolean; consents: EmailConsent[] }>("/api/v2/privacy/consents");
}

export async function grantEmailConsent(purpose: string) {
  return apiFetch<{ ok: boolean }>("/api/v2/privacy/consent", {
    method: "POST",
    body: JSON.stringify({ purpose, consent_type: "express" }),
  });
}

export async function withdrawEmailConsent(purpose: string) {
  return apiFetch<{ ok: boolean }>(`/api/v2/privacy/consent/${encodeURIComponent(purpose)}`, {
    method: "DELETE",
  });
}

/** Unsubscribe with the signed token from an email's link. No sign-in. */
export async function unsubscribeWithToken(token: string) {
  return apiFetch<{ ok: boolean; purpose: string }>("/api/v2/privacy/unsubscribe", {
    method: "POST",
    body: JSON.stringify({ token }),
  });
}

export async function verifyEmail(token: string) {
  return apiFetch<{
    ok: boolean;
    access_token?: string;
    user?: { user_id: string; email: string; role: string; is_admin?: boolean; name?: string; customer_id?: string };
  }>("/api/auth/verify-email", {
    method: "POST",
    body: JSON.stringify({ token }),
  });
}

export async function resendVerification(email: string) {
  return apiFetch<{ ok: boolean; message: string }>("/api/auth/resend-verification", {
    method: "POST",
    body: JSON.stringify({ email }),
  });
}

// ── Profile + email change ────────────────────────────────────────────

/** Update display name (and optionally country/province). Email is changed via
 *  the verified flow below, not here. */
export async function updateProfile(updates: {
  address_line1?: string;
  address_line2?: string;
  city?: string;
  postal_code?: string;
  account_type?: string;
  onboarding_intent?: string;
  name?: string;
  country?: string;
  province?: string;
  business_name?: string;
  gst_hst_number?: string;
  business_display_name?: string;
  business_website?: string;
  business_tagline?: string;
}) {
  // The response echoes each saved field as the API normalised it.
  return apiFetch<{
    ok: boolean;
    name?: string;
    business_display_name?: string;
    business_website?: string;
    business_tagline?: string;
  }>("/api/auth/me/profile", {
    method: "PUT",
    body: JSON.stringify(updates),
  });
}

/** Begin a verified email change, emails a confirmation link to the new address. */
export async function requestEmailChange(newEmail: string) {
  return apiFetch<{ ok: boolean; pending_email: string; message: string }>("/api/auth/me/email-change", {
    method: "POST",
    body: JSON.stringify({ new_email: newEmail }),
  });
}

/** Confirm a pending email change via the token from the verification email. */
export async function confirmEmailChange(token: string) {
  return apiFetch<{ ok: boolean; email: string; message: string }>("/api/auth/me/email-change/confirm", {
    method: "POST",
    body: JSON.stringify({ token }),
  });
}

// ── Session Management ────────────────────────────────────────────────

export interface SessionInfo {
  token_prefix: string;
  is_current: boolean;
  ip_address: string;
  user_agent: string;
  created_at: number;
  last_active: number;
  expires_at: number;
}

export async function fetchSessions() {
  return apiFetch<{ ok: boolean; sessions: SessionInfo[] }>("/api/auth/sessions");
}

export async function revokeSession(tokenPrefix: string) {
  return apiFetch<{ ok: boolean; message: string }>(`/api/auth/sessions/${tokenPrefix}`, {
    method: "DELETE",
  });
}

// ── Admin AI Insights ─────────────────────────────────────────────────

export interface AdminAiMessage {
  role: string;
  content: string;
  tool_name: string | null;
  tokens_in: number;
  tokens_out: number;
  created_at: number;
}

export interface AdminAiConversation {
  conversation_id: string;
  source: string;
  user: string;
  title: string;
  created_at: number;
  updated_at: number;
  message_count: number;
  total_input_tokens: number;
  total_output_tokens: number;
  messages: AdminAiMessage[];
}

export interface AdminAiSourceStat {
  source: string;
  conversations: number;
  messages: number;
  input_tokens: number;
  output_tokens: number;
}

export interface AdminAiTopUser {
  user_id: string;
  conversations: number;
  total_tokens: number;
}

export interface AdminAiStats {
  ok: boolean;
  total_conversations: number;
  total_messages: number;
  total_input_tokens: number;
  total_output_tokens: number;
  estimated_cost: number;
  by_source: AdminAiSourceStat[];
  daily: Record<string, string | number>[];
  top_users: AdminAiTopUser[];
}

export async function fetchAdminAiStats(days = 30) {
  return apiFetch<AdminAiStats>(`/api/admin/ai-stats?days=${days}`);
}

export async function fetchAdminAiConversations(
  source = "all",
  days = 7,
  search = "",
  page = 1,
  perPage = 30,
) {
  const params = new URLSearchParams({
    source,
    days: String(days),
    page: String(page),
    per_page: String(perPage),
  });
  if (search) params.set("search", search);
  return apiFetch<{
    ok: boolean;
    conversations: AdminAiConversation[];
    total: number;
    page: number;
    per_page: number;
  }>(`/api/admin/ai-conversations?${params}`);
}

// ── Phase D: User image templates ─────────────────────────────────────

export type UserImage = {
  image_id: string;
  owner_id: string;
  name: string;
  tag: string;
  description: string;
  source_job_id: string | null;
  host_id: string | null;
  image_ref: string;
  /** P7's lineage: what this image was built *from*, and the manifest digest
   *  that makes a sweep from it reproducible. Both are returned by
   *  `GET /api/v2/user-images` and were simply absent from this type, so no
   *  caller could see them. */
  base_image_ref: string | null;
  image_digest: string | null;
  size_bytes: number;
  status: "pending" | "ready" | "failed";
  created_at: number;
  is_public: boolean;
  labels: string[];
  starred_at: number | null;
  starred: boolean;
  is_mine: boolean;
};

export type UserImageScope = "mine" | "public" | "all";

export async function listUserImages(params: {
  scope?: UserImageScope;
  starred?: boolean;
  label?: string;
  q?: string;
  limit?: number;
  offset?: number;
} = {}) {
  const qs = new URLSearchParams();
  if (params.scope) qs.set("scope", params.scope);
  if (params.starred) qs.set("starred", "true");
  if (params.label) qs.set("label", params.label);
  if (params.q) qs.set("q", params.q);
  if (params.limit != null) qs.set("limit", String(params.limit));
  if (params.offset != null) qs.set("offset", String(params.offset));
  const suffix = qs.toString() ? `?${qs}` : "";
  return apiFetch<{ images: UserImage[]; limit: number; offset: number }>(
    `/user-images${suffix}`,
  );
}

export async function deleteUserImage(imageId: string) {
  return apiFetch<{ ok: boolean }>(
    `/user-images/${encodeURIComponent(imageId)}`,
    { method: "DELETE" },
  );
}

export async function patchUserImage(
  imageId: string,
  patch: {
    description?: string;
    is_public?: boolean;
    labels?: string[];
    starred?: boolean;
  },
) {
  return apiFetch<{ ok: boolean }>(
    `/user-images/${encodeURIComponent(imageId)}`,
    { method: "PATCH", body: JSON.stringify(patch) },
  );
}

export async function snapshotInstance(
  instanceId: string,
  body: { name: string; tag?: string; description?: string },
) {
  return apiFetch<{ ok: boolean; image_id: string; image_ref: string; status: string }>(
    `/instances/${encodeURIComponent(instanceId)}/snapshot`,
    { method: "POST", body: JSON.stringify(body) },
  );
}
