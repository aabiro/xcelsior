import "./observability/setup.js";
import http from "node:http";
import { StreamableHTTPServerTransport } from "@modelcontextprotocol/sdk/server/streamableHttp.js";
import { LATEST_PROTOCOL_VERSION } from "@modelcontextprotocol/sdk/types.js";
import { PACKAGE_VERSION } from "./version.js";
import { acceptedAudiences, loadConfig } from "./config.js";
import { createMcpServer } from "./server.js";
import {
  TokenCheckUnavailable,
  createApiClient,
  extractBearer,
  forwardedFor,
  validateBearer,
} from "./auth/bearer.js";
import { buildWwwAuthenticate } from "./auth/challenge.js";
import { acquireWatchSlot, checkRateLimit, checkToolLimit, rateLimitReady, recordAuthFailure } from "./rate-limit.js";
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { activeTransports, authFailures, metricsRegistry, rateFailures } from "./observability/metrics.js";
import { log } from "./observability/logging.js";
import { TOOL_CONTRACTS } from "./tools/contracts.js";
import { TOOL_SCOPES } from "./auth/scopes.js";
import { scopesForProfile, toolsInProfile } from "./tools/profiles.js";
import { instrumentMcpAnalytics, shutdownMcpAnalytics } from "./analytics.js";
import { shutdownObservability } from "./observability/setup.js";
import { ICON_PATH, httpIcons, readIcon } from "./icon.js";
import { loadRootPage } from "./root-page.js";
import { ApprovalSessions, approvalSessionHeader, wantsApprovalSession } from "./lib/approval-sessions.js";

const config = loadConfig();
const SERVER_ICONS = httpIcons(config.resourceAudience);
const PROFILE_OPTIONS = { companyKnowledge: config.companyKnowledge };
const PROFILE_SCOPES = scopesForProfile(config.toolProfile, PROFILE_OPTIONS);
const PROFILE_TOOLS = toolsInProfile(config.toolProfile, PROFILE_OPTIONS);
const approvalSessions = new ApprovalSessions();

/**
 * Public pre-auth metadata: the MCP Server Card (SEP-2127 / SEP-1649), the
 * domain catalog that points at it, and the branded root page. Clients and
 * directories read these before OAuth exists - the /mcp endpoint itself is
 * 401 until then, so without them every surface that renders the server
 * before sign-in shows a bare name and a generic icon. The files live in
 * assets/ beside dist/, the same shipping path as the icon. The card version
 * is stamped from PACKAGE_VERSION at serve time so it cannot drift from the
 * version initialize reports.
 */
function readAssetText(name: string): string | null {
  try {
    return readFileSync(new URL(`../assets/${name}`, import.meta.url), "utf8");
  } catch {
    return null;
  }
}

function readAssetJson(name: string): Record<string, unknown> | null {
  const raw = readAssetText(name);
  if (!raw) return null;
  try {
    return JSON.parse(raw) as Record<string, unknown>;
  } catch {
    return null;
  }
}

const SERVER_CARD: Record<string, unknown> | null = (() => {
  const card = readAssetJson("server-card.json");
  return card ? { ...card, version: PACKAGE_VERSION } : null;
})();

const AI_CATALOG = readAssetJson("ai-catalog.json");

const ROOT_PAGE = loadRootPage(
  new URL("../assets/root-index.html", import.meta.url),
  new URL("../tool-surface.json", import.meta.url),
);

const SERVER_CARD_LINK = `<${config.resourceAudience}/server-card>; rel="service-desc"; type="application/mcp-server-card+json"`;

function readBody(req: http.IncomingMessage): Promise<unknown> {
  return new Promise((resolve, reject) => {
    const chunks: Buffer[] = [];
    req.on("data", (c) => chunks.push(c));
    req.on("end", () => {
      const raw = Buffer.concat(chunks).toString("utf8");
      if (!raw) return resolve(undefined);
      try {
        resolve(JSON.parse(raw));
      } catch {
        resolve(undefined);
      }
    });
    req.on("error", reject);
  });
}

function json(res: http.ServerResponse, status: number, body: unknown, headers?: http.OutgoingHttpHeaders): void {
  res.writeHead(status, { "Content-Type": "application/json", ...headers });
  res.end(JSON.stringify(body));
}

/**
 * 401 with the RFC 9728 challenge. Both unauthenticated branches go through
 * here so neither can ever answer without telling the client where to
 * authenticate — the failure the adoption plan calls BLOCKER 1.
 */
function unauthorized(
  res: http.ServerResponse,
  body: { error: string; message: string },
  challenge?: { error: "invalid_token"; description: string },
): void {
  json(res, 401, body, {
    "WWW-Authenticate": buildWwwAuthenticate({
      realm: config.authRealm,
      resourceMetadataUrl: config.resourceMetadataUrl,
      error: challenge?.error,
      errorDescription: challenge?.description,
    }),
  });
}

async function handleMcp(
  req: http.IncomingMessage,
  res: http.ServerResponse,
  parsedBody?: unknown,
): Promise<void> {
  const bearer = extractBearer(req);
  if (!bearer) {
    authFailures.inc();
    unauthorized(res, {
      error: "unauthorized",
      message:
        `Authorization required. Discover how to authenticate at ${config.resourceMetadataUrl}, ` +
        "or use an Xcelsior agent key from dashboard settings for automation.",
    });
    return;
  }

  const forwarded = forwardedFor(req);
  let user: Awaited<ReturnType<typeof validateBearer>>;
  try {
    user = await validateBearer(config.apiUrl, bearer, acceptedAudiences(config), forwarded);
  } catch (error) {
    if (!(error instanceof TokenCheckUnavailable)) throw error;
    // Not a verdict on the token: say so, and when to retry.
    json(
      res,
      503,
      {
        error: "temporarily_unavailable",
        message: "The token could not be checked just now. Retry shortly; it has not been rejected.",
      },
      { "Retry-After": String(error.retryAfterSec) },
    );
    return;
  }
  if (!user) {
    authFailures.inc();
    const abuse = await recordAuthFailure(createHash("sha256").update(bearer).digest("hex").slice(0, 24), config.rateLimit);
    if (abuse.ok) {
      unauthorized(
        res,
        { error: "invalid_token", message: "Bearer token invalid, expired, or bound to another resource." },
        { error: "invalid_token", description: "Bearer token invalid, expired, or bound to another resource." },
      );
    } else {
      // Past the abuse threshold this is a 429, not a 401 — a challenge header
      // on a rate-limit response would just invite a retry loop.
      json(res, abuse.status, { error: abuse.code, message: abuse.message });
    }
    return;
  }
  // Approval prompts travel on the initiating POST's event stream. An idle
  // standalone GET stream is unnecessary and causes reconnects on deploys.
  // Authenticate first so discovery and invalid-token challenges still work.
  if (req.method === "GET") {
    json(res, 405, { error: "method_not_allowed", message: "Send MCP messages with POST." }, {
      Allow: "POST, DELETE",
    });
    return;
  }
  const principalKey = user.subject || user.user_id || user.email || user.customer_id || "";
  const rate = await checkRateLimit(`${principalKey}:${user.client_id || "no-client"}`, config.rateLimit);
  if (!rate.ok) {
    rateFailures.inc({ code: rate.code });
    json(res, rate.status, { error: rate.code, message: rate.message });
    return;
  }
  const toolName = extractToolName(parsedBody);
  if (toolName) {
    const toolRate = await checkToolLimit(principalKey, user.client_id || "", toolName, config.rateLimit);
    if (!toolRate.ok) {
      rateFailures.inc({ code: toolRate.code });
      json(res, toolRate.status, { error: toolRate.code, message: toolRate.message });
      return;
    }
  }
  const watchSlot = toolName === "watch_instance"
    ? await acquireWatchSlot(principalKey, config.rateLimit)
    : { decision: { ok: true } as const, release: async () => undefined };
  if (!watchSlot.decision.ok) {
    json(res, watchSlot.decision.status, { error: watchSlot.decision.code, message: watchSlot.decision.message });
    return;
  }

  try {
    const sessionId = approvalSessionHeader(req.headers["mcp-session-id"]);
    const established = sessionId ? await approvalSessions.find(sessionId, bearer, user) : undefined;
    if (sessionId && !established) {
      json(res, 404, {
        jsonrpc: "2.0",
        error: { code: -32001, message: "MCP session not found. Initialize a new session." },
        id: null,
      });
      return;
    }
    const session = established ?? (wantsApprovalSession(parsedBody)
      ? await approvalSessions.open(bearer, user, principalKey) : undefined);
    // Clients without URL elicitation keep the per-request JSON transport and
    // the approval link in the tool result. A capable client uses the SDK's
    // stateful transport so its response can find the pending elicitation.
    const transport = session?.transport ?? new StreamableHTTPServerTransport({
      sessionIdGenerator: undefined,
      enableJsonResponse: true,
    });
    if (session) session.active += 1;
    activeTransports.inc({ transport: "streamable_http" });
    res.once("close", () => {
      activeTransports.dec({ transport: "streamable_http" });
      if (session) {
        session.active -= 1;
        session.lastUsed = Date.now();
        if (!transport.sessionId) void approvalSessions.close(session);
      } else {
        void transport.close();
      }
    });
    if (!established) {
      const client = createApiClient(config.apiUrl, bearer, forwarded);
      const mcp = createMcpServer(client, user, "streamable_http", config.toolProfile, {
        companyKnowledge: config.companyKnowledge
          ? { siteUrl: config.siteUrl, docsUrl: config.docsUrl }
          : false,
      }, SERVER_ICONS);
      instrumentMcpAnalytics(mcp, config.posthogAnalytics, {
        user,
        transport: "streamable_http",
        profile: config.toolProfile,
      });
      await mcp.connect(transport);
    }
    try {
      await transport.handleRequest(req, res, parsedBody);
    } catch (error) {
      if (session && !established) await approvalSessions.close(session);
      throw error;
    }
  } finally {
    await watchSlot.release();
  }
}

const httpServer = http.createServer(async (req, res) => {
  const url = new URL(req.url || "/", `http://${req.headers.host || "localhost"}`);
  const path = url.pathname;

  if (path === "/.well-known/oauth-protected-resource" || path === "/.well-known/oauth-protected-resource/mcp") {
    // RFC 9728. `resource` is the exact identifier tokens must be bound to and
    // the value a connector echoes back as the `resource` parameter, so it has
    // to be the connector URL a user pastes — path and all — not the origin.
    json(res, 200, {
      resource: config.resourceAudience,
      authorization_servers: [config.oauthIssuer],
      jwks_uri: config.oauthJwksUrl,
      bearer_methods_supported: ["header"],
      // The profile's real scope set, derived from the tool registry, so a new
      // tool cannot advertise a scope the resource never mentions.
      scopes_supported: PROFILE_SCOPES,
      resource_name: "Xcelsior GPU Cloud",
      resource_documentation: `${config.apiUrl}/docs/mcp`,
      resource_policy_uri: `${config.apiUrl}/privacy`,
      resource_tos_uri: `${config.apiUrl}/terms`,
    });
    return;
  }

  if (path === "/.well-known/openai-apps-challenge") {
    // OpenAI's domain-verification probe. The body must be the bare token the
    // submission portal issued — no JSON envelope, no list, no trailing
    // newline. Configuration-backed on purpose: the token does not exist until
    // the portal issues it, and a hardcoded one would either be a lie now or
    // stale later. Until it is set, 404 is the honest answer.
    if (!config.openaiAppsChallenge) {
      json(res, 404, {
        error: "not_configured",
        message:
          "No OpenAI apps challenge token is configured. Set " +
          "XCELSIOR_MCP_OPENAI_APPS_CHALLENGE to the token the submission portal issued.",
      });
      return;
    }
    res.writeHead(200, {
      "Content-Type": "text/plain; charset=utf-8",
      "Cache-Control": "no-store",
    });
    res.end(config.openaiAppsChallenge);
    return;
  }

  if (path === `${config.mcpPath}/server-card` || path === "/mcp/server-card" || path === "/.well-known/mcp/server-card.json") {
    // MCP Server Card (SEP-2127; the well-known path is SEP-1649's). Served
    // pre-auth by design: this is the document clients and directories read
    // before OAuth exists. The media type and CORS header are the
    // extension's requirements, not decoration.
    if (!SERVER_CARD) {
      json(res, 404, { error: "not_found" });
      return;
    }
    json(res, 200, SERVER_CARD, {
      "Content-Type": "application/mcp-server-card+json",
      "Access-Control-Allow-Origin": "*",
      "Cache-Control": "public, max-age=3600",
    });
    return;
  }

  if (path === "/.well-known/ai-catalog.json") {
    // SEP-2127 domain catalog: how a crawler that lands on this host finds
    // the server card.
    if (!AI_CATALOG) {
      json(res, 404, { error: "not_found" });
      return;
    }
    json(res, 200, AI_CATALOG, {
      "Content-Type": "application/ai-catalog+json",
      "Access-Control-Allow-Origin": "*",
      "Cache-Control": "public, max-age=3600",
    });
    return;
  }

  if (path === "/" && (req.method === "GET" || req.method === "HEAD")) {
    // Branded root page. The host root used to fall through to the nginx
    // default welcome page; the Link header advertises the server card to
    // anything that lands here.
    if (!ROOT_PAGE) {
      json(res, 404, { error: "not_found" });
      return;
    }
    res.writeHead(200, {
      "Content-Type": "text/html; charset=utf-8",
      "Cache-Control": "public, max-age=3600",
      Link: SERVER_CARD_LINK,
    });
    res.end(ROOT_PAGE);
    return;
  }

  if (path === ICON_PATH) {
    // Advertised in serverInfo.icons. Served here, not from xcelsior.ca,
    // because clients only accept an HTTP server's icon from its own origin.
    const icon = readIcon();
    if (!icon) {
      json(res, 404, { error: "not_found" });
      return;
    }
    res.writeHead(200, {
      "Content-Type": "image/png",
      "Content-Length": icon.length,
      "Cache-Control": "public, max-age=86400",
      "X-Content-Type-Options": "nosniff",
    });
    res.end(icon);
    return;
  }

  if (path === "/health" || path === "/mcp/health" || path === `${config.mcpPath}/health`) {
    json(res, 200, {
      status: "healthy",
      service: "xcelsior-mcp",
      version: PACKAGE_VERSION,
      api_url: config.apiUrl,
      protocol: LATEST_PROTOCOL_VERSION,
      resource_audience: config.resourceAudience,
      tool_profile: config.toolProfile,
    });
    return;
  }
  if (path === "/startupz") {
    const complete = Object.keys(TOOL_SCOPES).every((name) => TOOL_CONTRACTS[name]);
    const configured = Boolean(config.apiUrl && config.resourceAudience && config.oauthIssuer && config.oauthJwksUrl);
    json(res, complete && configured ? 200 : 503, {
      ok: complete && configured,
      tool_registry_complete: complete,
      tool_count: Object.keys(TOOL_CONTRACTS).length,
      tool_profile: config.toolProfile,
      profile_tool_count: PROFILE_TOOLS.length,
      configured,
    });
    return;
  }
  if (path === "/readyz") {
    const complete = PROFILE_TOOLS.every((name) => name in TOOL_CONTRACTS);
    const checks = { redis: false, authorization_server: false, jwks: false, tool_registry: complete };
    checks.redis = await rateLimitReady(config.rateLimit);
    try {
      checks.authorization_server = (
        await fetch(`${config.oauthIssuer}/.well-known/oauth-authorization-server`, { signal: AbortSignal.timeout(3_000) })
      ).ok;
      checks.jwks = (await fetch(config.oauthJwksUrl, { signal: AbortSignal.timeout(3_000) })).ok;
    } catch { /* dependency remains false */ }
    const ok = Object.values(checks).every(Boolean);
    json(res, ok ? 200 : 503, { ok, checks });
    return;
  }
  if (path === "/metrics") {
    res.writeHead(200, { "Content-Type": metricsRegistry.contentType });
    res.end(await metricsRegistry.metrics());
    return;
  }

  const mcpPaths = [config.mcpPath, "/mcp"];
  if (!mcpPaths.some((p) => path === p || path.startsWith(`${p}/`))) {
    json(res, 404, { error: "not_found" });
    return;
  }

  // Advertise the server card on the endpoint itself (SEP-2127 discovery).
  res.setHeader("Link", SERVER_CARD_LINK);

  if (req.method !== "GET" && req.method !== "POST" && req.method !== "DELETE") {
    json(res, 405, { error: "method_not_allowed" });
    return;
  }

  try {
    const body = req.method === "POST" ? await readBody(req) : undefined;
    await handleMcp(req, res, body);
  } catch (err) {
    log.error({ err }, "MCP request error");
    if (!res.headersSent) {
      json(res, 500, { error: "internal_error", message: String(err) });
    }
  }
});

function extractToolName(body: unknown): string | null {
  if (!body || typeof body !== "object") return null;
  const record = body as Record<string, unknown>;
  if (record.method !== "tools/call" || !record.params || typeof record.params !== "object") return null;
  const name = (record.params as Record<string, unknown>).name;
  return typeof name === "string" ? name : null;
}

httpServer.listen(config.port, config.host, () => {
  log.info({ host: config.host, port: config.port, path: config.mcpPath, api_url: config.apiUrl }, "MCP listening");
});

let shuttingDown = false;

async function gracefulShutdown(signal: NodeJS.Signals): Promise<void> {
  if (shuttingDown) return;
  shuttingDown = true;
  log.info({ signal }, "MCP shutting down");
  let exitCode = 0;
  try {
    const listenerClosed = httpServer.listening
      ? new Promise<void>((resolve, reject) => httpServer.close((error) => {
        if (error) reject(error);
        else resolve();
      }))
      : Promise.resolve();
    // Close held prompt streams while the listener drains existing requests.
    await Promise.all([listenerClosed, approvalSessions.drain()]);
    log.info("MCP HTTP listener drained");
    const results = await Promise.allSettled([
      shutdownMcpAnalytics().then(() => { log.info("MCP PostHog analytics flushed"); }),
      shutdownObservability().then(() => { log.info("MCP OpenTelemetry flushed"); }),
    ]);
    log.info("MCP telemetry flushed");
    for (const result of results) {
      if (result.status === "rejected") {
        exitCode = 1;
        log.error({ err: result.reason }, "MCP shutdown hook failed");
      }
    }
  } catch (err) {
    exitCode = 1;
    log.error({ err }, "MCP graceful shutdown failed");
  } finally {
    process.exit(exitCode);
  }
}

for (const signal of ["SIGTERM", "SIGINT"] as const) {
  process.once(signal, () => { void gracefulShutdown(signal); });
}
