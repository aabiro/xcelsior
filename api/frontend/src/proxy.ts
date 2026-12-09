import { NextResponse } from "next/server";
import type { NextRequest } from "next/server";

const AUTH_COOKIE = "xcelsior_session";
// The access cookie lives 15 minutes; the refresh cookie lives 30 days and is
// rotated on every refresh. Holding either one is a session: the page's first
// API call gets a 401, refreshes, and retries (lib/api.ts). Checking only the
// access cookie sent everyone to /login whenever they opened a new window or
// came back after 15 minutes, though their refresh token was still good.
const REFRESH_COOKIE = "xcelsior_refresh";

const NO_STORE_PATHS = new Set([
  "/login",
  "/register",
  "/forgot-password",
  "/reset-password",
  "/setup-2fa",
  "/verify-email",
  "/verify-email-change",
  "/unsubscribe",
  "/accept-invite",
  "/delete-data",
  "/deactivate",
  "/~offline",
]);

const CSP_HEADER =
  "default-src 'self'; " +
  "script-src 'self' https://www.googletagmanager.com https://www.google-analytics.com https://js.stripe.com https://*.js.stripe.com https://connect-js.stripe.com https://hcaptcha.com https://*.hcaptcha.com https://static.cloudflareinsights.com https://connect.facebook.net 'unsafe-inline'" +
  (process.env.NODE_ENV === "development" ? " 'unsafe-eval'" : "") + "; " +
  "style-src 'self' 'unsafe-inline'; " +
  "img-src 'self' data: blob: https:; " +
  "font-src 'self' data:; " +
  "connect-src 'self' https://www.google-analytics.com https://*.google-analytics.com https://*.analytics.google.com https://www.googletagmanager.com https://*.googletagmanager.com https://www.google.com https://static.cloudflareinsights.com wss://xcelsior.ca https://api.web3modal.org https://*.walletconnect.org wss://relay.walletconnect.org https://pulse.walletconnect.org https://api.stripe.com https://js.stripe.com https://*.js.stripe.com https://connect-js.stripe.com https://hooks.stripe.com https://m.stripe.network https://r.stripe.com https://q.stripe.com https://merchant-ui-api.stripe.com https://link.com https://*.link.com https://hcaptcha.com https://*.hcaptcha.com https://us.i.posthog.com https://us-assets.i.posthog.com https://connect.facebook.net https://*.facebook.net https://www.facebook.com https://*.facebook.com https://md-eecad2978f7a43f5b7838c919258e6de.ecs.us-east-2.on.aws https://cvw425zxroht.cloud.run; " +
  "frame-src 'self' https://js.stripe.com https://*.js.stripe.com https://connect-js.stripe.com https://hooks.stripe.com https://m.stripe.network https://link.com https://*.link.com https://hcaptcha.com https://*.hcaptcha.com https://verify.walletconnect.org; " +
  "frame-ancestors 'self';";

// Public profiles live at /@handle. The page is the route /u/[handle]; a
// direct /u/handle redirects to the /@ address so every profile has one URL,
// and /@handle/badge.svg is the API's README badge.
const PROFILE_AT = /^\/(?:@|%40)([A-Za-z0-9_-]{1,64})(\/badge\.svg)?\/?$/;
const PROFILE_ROUTE = /^\/u\/([A-Za-z0-9_-]{1,64})\/?$/;

function profileResponse(request: NextRequest): NextResponse | null {
  const { pathname, search } = request.nextUrl;
  const at = PROFILE_AT.exec(pathname);
  if (at) {
    const [, handle, badge] = at;
    if (badge) {
      const backend = (
        process.env.INTERNAL_API_URL
        || process.env.NEXT_PUBLIC_API_URL
        || "https://xcelsior.ca"
      ).replace(/\/$/, "");
      return NextResponse.rewrite(new URL(`${backend}/api/profiles/${handle}/badge.svg`));
    }
    const response = NextResponse.rewrite(new URL(`/u/${handle}${search}`, request.url));
    response.headers.set("Content-Security-Policy", CSP_HEADER);
    // The page is read with the visitor's cookie: the owner sees their own
    // private profile, so no shared cache may keep one viewer's copy.
    response.headers.set("Cache-Control", "private, no-store, max-age=0, must-revalidate");
    return response;
  }
  const route = PROFILE_ROUTE.exec(pathname);
  if (route) {
    return NextResponse.redirect(new URL(`/@${route[1]}${search}`, request.url), 308);
  }
  return null;
}

export async function proxy(request: NextRequest) {
  const { pathname } = request.nextUrl;

  const profile = profileResponse(request);
  if (profile) return profile;

  // Meta posts the data-deletion callback to the public page URL. The page
  // itself is the GET document. The POST is the signed callback.
  if (
    request.method === "POST"
    && (pathname === "/delete-data" || pathname === "/deactivate")
  ) {
    const backend = (
      process.env.INTERNAL_API_URL
      || process.env.NEXT_PUBLIC_API_URL
      || "https://xcelsior.ca"
    ).replace(/\/$/, "");
    const upstream = await fetch(`${backend}/api/auth/oauth/facebook/delete-data`, {
      method: "POST",
      headers: {
        "content-type": request.headers.get("content-type") || "application/x-www-form-urlencoded",
      },
      body: await request.text(),
      cache: "no-store",
    });
    return new NextResponse(await upstream.text(), {
      status: upstream.status,
      headers: {
        "content-type": upstream.headers.get("content-type") || "application/json",
        "cache-control": "private, no-store",
      },
    });
  }

  const hasSession = request.cookies.has(AUTH_COOKIE) || request.cookies.has(REFRESH_COOKIE);

  // Protect dashboard routes, redirect to login if no session cookie
  if (pathname.startsWith("/dashboard") || pathname.startsWith("/onboarding")) {
    if (!hasSession) {
      const loginUrl = new URL("/login", request.url);
      loginUrl.searchParams.set("redirect", pathname + request.nextUrl.search);
      const response = NextResponse.redirect(loginUrl);
      response.headers.set("Cache-Control", "private, no-store, max-age=0, must-revalidate");
      response.headers.set("Content-Security-Policy", CSP_HEADER);
      return response;
    }
    const response = NextResponse.next();
    response.headers.set("Content-Security-Policy", CSP_HEADER);
    response.headers.set("Cache-Control", "private, no-store, max-age=0, must-revalidate");
    return response;
  }

  // Allow auth pages to load (login page handles redirect if already authenticated)
  if (pathname === "/login" || pathname === "/register") {
    const response = NextResponse.next();
    response.headers.set("Content-Security-Policy", CSP_HEADER);
    response.headers.set("Cache-Control", "private, no-store, max-age=0, must-revalidate");
    return response;
  }

  const response = NextResponse.next();
  response.headers.set("Content-Security-Policy", CSP_HEADER);
  if (NO_STORE_PATHS.has(pathname) || pathname.startsWith("/dashboard")) {
    response.headers.set("Cache-Control", "private, no-store, max-age=0, must-revalidate");
  }
  return response;
}

export const config = {
  matcher: [
    /*
     * Match all request paths except for the ones starting with:
     * - _next/static (static files)
     * - _next/image (image optimization files)
     * - favicon.ico (favicon file)
     */
    "/((?!_next/static|_next/image|favicon.ico).*)",
  ],
};
