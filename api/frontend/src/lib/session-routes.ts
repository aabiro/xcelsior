/** Routes that should probe /api/auth/me on mount (dashboard redirect, auth flows). */
const SESSION_ON_MOUNT = [
  /^\/dashboard(\/|$)/,
  /^\/login$/,
  /^\/register$/,
  /^\/onboarding(\/|$)/,
  /^\/accept-invite$/,
  /^\/device$/,
  /^\/setup-2fa$/,
  // Admins only: the page waits for the session before it decides who may see it.
  /^\/sample-profile$/,
  // Profiles: the chrome (the app's or the site's) waits for the session too.
  // The page is /@handle in the address bar and /u/handle as a route.
  /^\/(?:@|%40)[^/]+\/?$/,
  /^\/u\/[^/]+\/?$/,
] as const;

export function needsSessionOnMount(pathname: string | null | undefined): boolean {
  if (!pathname) return false;
  return SESSION_ON_MOUNT.some((re) => re.test(pathname));
}
