/**
 * Where a signed-in account goes before the dashboard, or null when it may stay.
 *
 * An incomplete profile finishes onboarding first (its account step asks for a
 * handle too). A complete one without a handle (every account made before
 * handles existed) picks one at `/onboarding/handle` and comes straight back.
 * A handle is how a profile is reached (`/@handle`), so nobody is left to find
 * the field in Settings.
 *
 * Only an explicit empty handle sends anyone: a session payload without the
 * field at all says nothing about it, and must not loop an account that has one.
 *
 * A page that answers an agent (a plan to approve, a permission to grant) is
 * never interrupted for a handle: the owner opened an approval link, landed in
 * an account with no handle, and was asked to pick one before they could see
 * the plan (2026-12-10). The handle waits for the next dashboard visit.
 */
export type SetupGateUser = {
  profile_complete?: boolean;
  username?: string | null;
} | null;

/** Pages where a person answers an agent: a launch plan, or a permission request. */
const APPROVAL_PAGES = [/^\/dashboard\/launch-plans\/[^/?#]+\/?(?:[?#]|$)/, /^\/dashboard\/mcp\/approve\/?(?:[?#]|$)/];

export function isApprovalPage(target: string): boolean {
  return APPROVAL_PAGES.some((page) => page.test(target));
}

export function setupRedirect(user: SetupGateUser, target: string): string | null {
  if (!user) return null;
  const back = `?redirect=${encodeURIComponent(target)}`;
  if (user.profile_complete === false) return `/onboarding/account${back}`;
  if ("username" in user && !user.username && !isApprovalPage(target)) return `/onboarding/handle${back}`;
  return null;
}
