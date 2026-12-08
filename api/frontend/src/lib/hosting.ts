import type { User } from "@/lib/auth";
import type { Host } from "@/lib/api";

export type WorkspaceMode = "rent" | "host";

/** Hosting is additive: all accounts retain their customer id and rental access. */
export function hostingEnabled(user: Pick<User, "role" | "provider_id" | "onboarding_intent"> | null): boolean {
  return Boolean(user && (user.role === "provider" || user.provider_id || ["provide", "both"].includes(user.onboarding_intent || "")));
}

export function routeWorkspaceMode(pathname: string): WorkspaceMode | null {
  if (/^\/dashboard\/(hosting|hosts|earnings|telemetry)(\/|$)/.test(pathname)) return "host";
  if (/^\/dashboard\/(instances|templates|inference|hpc|volumes|artifacts|billing|marketplace|spot-pricing)(\/|$)/.test(pathname)) return "rent";
  return null;
}

/** Name order, so a page lists machines the same way on every refresh. */
function byName(a: Host, b: Host): number {
  const name = (host: Host) => (host.hostname || host.host_id || "").toLowerCase();
  return name(a).localeCompare(name(b)) || String(a.host_id).localeCompare(String(b.host_id));
}

export function hostingProgress(hosts: Host[]) {
  // The API returns hosts in storage order, which changes every time a
  // heartbeat rewrites a row: two machines swapped places on each refresh.
  const machines = hosts.filter(host => host.status !== "dead").sort(byName);
  // Registration and a running browser are not evidence of machine verification.
  const verified = machines.filter(host => host.admitted === true);
  return { machines, verified, step: machines.length === 0 ? 1 : verified.length === 0 ? 2 : 3 };
}
