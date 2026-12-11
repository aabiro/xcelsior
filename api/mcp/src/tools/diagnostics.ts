import { z } from "zod";
import { PLAN_APP_CALLABLE_META } from "../lib/plan-app.js";
import type { McpServer } from "@modelcontextprotocol/sdk/server/mcp.js";
import type { AuthUser } from "../auth/bearer.js";
import { scopeDenial } from "../auth/denial.js";
import { TOOL_SCOPES, userHasScope, describeScopeRequirement } from "../auth/scopes.js";
import type { XcelsiorApiClient } from "../client/api.js";
import { apiProblem } from "../client/errors.js";
import { structuredResult } from "../lib/format.js";
import { MAX_WAIT_SECONDS, waitForPlan } from "../lib/plan-wait.js";

const output = z.object({ ok: z.boolean().optional() }).passthrough();
const id = z.string().min(1).max(160);

/** Shared scope check and error shaping for diagnostic and provider tools.
 *  Each tool calls `server.registerTool` directly with inline `inputSchema`
 *  and literal boolean `annotations` so static analyzers see every schema and
 *  hint without evaluating runtime helpers; `installToolAudit` still enforces
 *  contract parity at registration time. */
function diagnosticHandler(
  user: AuthUser | undefined,
  name: keyof typeof TOOL_SCOPES,
  request: (args: Record<string, unknown>) => Promise<unknown>,
) {
  return async (args: Record<string, unknown>) => {
    const required = TOOL_SCOPES[name];
    if (!userHasScope(user?.scopes, required)) {
      return structuredResult({ ok: false, code: "insufficient_scope", ...scopeDenial(name, user) }, `Access denied: requires ${describeScopeRequirement(required)}.`);
    }
    try {
      const value = await request(args) as Record<string, unknown>;
      return structuredResult(value, `${name} completed.`);
    } catch (error) {
      // Most clients show only the text, so it carries what the API said.
      const problem = apiProblem(error);
      return structuredResult(problem, `${name} failed: ${String(problem.detail)}`);
    }
  };
}

export function registerDiagnosticTools(server: McpServer, client: XcelsiorApiClient, user?: AuthUser): void {
  server.registerTool("explain_instance_placement", {
    inputSchema: z.object({ job_id: id }),
    outputSchema: output,
    annotations: { readOnlyHint: true, destructiveHint: false, idempotentHint: true, openWorldHint: false },
  }, diagnosticHandler(user, "explain_instance_placement", a => client.get(`/api/v1/instances/${encodeURIComponent(String(a.job_id))}/placement-explanation`)));

  server.registerTool("simulate_instance_placement", {
    inputSchema: z.object({ spec: z.record(z.string(), z.unknown()) }),
    outputSchema: output,
    annotations: { readOnlyHint: true, destructiveHint: false, idempotentHint: true, openWorldHint: false },
  }, diagnosticHandler(user, "simulate_instance_placement", a => client.post("/api/v1/placements/simulate", a.spec)));

  server.registerTool("evaluate_placement_preference", {
    inputSchema: z.object({
      spec: z.record(z.string(), z.unknown()),
      preference: z.object({
        min_uptime_pct: z.number().min(0).max(100).optional(),
        min_tier: z.string().max(32).optional(),
        require_verified: z.boolean().default(false),
        max_premium_pct: z.number().min(0).max(10000).optional(),
      }),
    }),
    outputSchema: output,
    annotations: { readOnlyHint: true, destructiveHint: false, idempotentHint: true, openWorldHint: false },
  }, diagnosticHandler(user, "evaluate_placement_preference", a => client.post("/api/v1/placements/evaluate", { spec: a.spec, preference: a.preference })));

  server.registerTool("get_instance_timeline", {
    inputSchema: z.object({ job_id: id }),
    outputSchema: output,
    annotations: { readOnlyHint: true, destructiveHint: false, idempotentHint: true, openWorldHint: false },
  }, diagnosticHandler(user, "get_instance_timeline", a => client.get(`/api/v1/instances/${encodeURIComponent(String(a.job_id))}/timeline`)));

  server.registerTool("get_instance_receipt", {
    inputSchema: z.object({ job_id: id.describe("A job_id from list_instances") }),
    outputSchema: output,
    annotations: { readOnlyHint: true, destructiveHint: false, idempotentHint: true, openWorldHint: false },
  }, diagnosticHandler(user, "get_instance_receipt", a => client.get(`/api/v1/instances/${encodeURIComponent(String(a.job_id))}/receipt`)));

  server.registerTool("get_event_history", {
    inputSchema: z.object({
      entity_type: z.enum(["job", "host"]).describe("Which kind of thing to read events for"),
      entity_id: id.describe("A job_id from list_instances, or a host_id"),
      limit: z.number().int().min(1).max(200).default(50),
    }),
    outputSchema: output,
    annotations: { readOnlyHint: true, destructiveHint: false, idempotentHint: true, openWorldHint: false },
  }, diagnosticHandler(user, "get_event_history", a => client.get(`/api/events/${encodeURIComponent(String(a.entity_type))}/${encodeURIComponent(String(a.entity_id))}`, { limit: Number(a.limit ?? 50) })));

  server.registerTool("list_providers", {
    inputSchema: z.object({ status: z.string().max(40).default("") }),
    outputSchema: output,
    annotations: { readOnlyHint: true, destructiveHint: false, idempotentHint: true, openWorldHint: false },
  }, diagnosticHandler(user, "list_providers", a => client.get("/api/providers", { status: String(a.status ?? "") })));

  server.registerTool("get_provider_account", {
    inputSchema: z.object({ provider_id: id.describe("From list_providers, or the caller's own") }),
    outputSchema: output,
    annotations: { readOnlyHint: true, destructiveHint: false, idempotentHint: true, openWorldHint: false },
  }, diagnosticHandler(user, "get_provider_account", a => client.get(`/api/providers/${encodeURIComponent(String(a.provider_id))}`)));

  server.registerTool("claim_reputation_milestones", {
    inputSchema: z.object({
      confirm: z.boolean().default(false).describe("false (the default) previews and changes nothing; true acts"),
    }),
    outputSchema: output,
    annotations: { readOnlyHint: false, destructiveHint: true, idempotentHint: true, openWorldHint: false },
  }, diagnosticHandler(user, "claim_reputation_milestones", async (a) => {
    if (a.confirm !== true) {
      return {
        ok: true,
        preview: true,
        message:
          "Would claim every reputation milestone this account has already earned and not yet " +
          "collected. Nothing has changed. Call again with confirm:true.",
      };
    }
    return client.post("/api/reputation/me/claim", {});
  }));

  server.registerTool("get_reputation_leaderboard", {
    inputSchema: z.object({ entity_type: z.enum(["host", "user"]).default("host"), limit: z.number().int().min(1).max(100).default(20) }),
    outputSchema: output,
    annotations: { readOnlyHint: true, destructiveHint: false, idempotentHint: true, openWorldHint: false },
  }, diagnosticHandler(user, "get_reputation_leaderboard", a => client.get("/api/reputation/leaderboard", { entity_type: String(a.entity_type ?? "host"), limit: Number(a.limit ?? 20) })));

  server.registerTool("get_reputation_history", {
    inputSchema: z.object({ entity_id: id.describe("The caller's own provider_id from list_providers, or a host_id from get_host_capacity"), limit: z.number().int().min(1).max(200).default(50) }),
    outputSchema: output,
    annotations: { readOnlyHint: true, destructiveHint: false, idempotentHint: true, openWorldHint: false },
  }, diagnosticHandler(user, "get_reputation_history", a => client.get(`/api/reputation/${encodeURIComponent(String(a.entity_id))}/history`, { limit: Number(a.limit ?? 50) })));

  server.registerTool("request_provider_payout", {
    inputSchema: z.object({
      provider_id: id.describe("From list_providers, or the caller's own"),
      method: z.enum(["stripe", "wise"]).optional().describe("Where the withdrawal goes; omit to use the provider's saved payout method"),
      confirm: z.boolean().default(false).describe("false (the default) previews and changes nothing; true asks to withdraw"),
    }),
    outputSchema: output,
    annotations: { readOnlyHint: false, destructiveHint: true, idempotentHint: true, openWorldHint: false },
  }, diagnosticHandler(user, "request_provider_payout", async a => {
    const providerId = encodeURIComponent(String(a.provider_id));
    // Provider money leaves only through the balance: a withdrawal takes the
    // whole balance to Stripe or Wise. There is no per-job payout any more.
    const read = await client.get(`/api/providers/${providerId}/balance`) as { balance?: Record<string, unknown> };
    const balance = read.balance ?? {};
    const method = String(a.method ?? balance.payout_method ?? "");
    if (!a.confirm) {
      const methods = (balance.methods ?? {}) as Record<string, { ready?: boolean; note?: string }>;
      const ready = method === "stripe" || method === "wise" ? Boolean(methods[method]?.ready) : false;
      const blockers: string[] = [];
      if (!method) blockers.push("No payout method is chosen: pass method, stripe or wise.");
      else if (!ready) blockers.push(methods[method]?.note || `The ${method} payout method is not ready.`);
      if (balance.open_withdrawal) blockers.push("A withdrawal is already on its way; another can be made once it is paid.");
      if (!balance.can_withdraw && !balance.open_withdrawal) {
        blockers.push(`The balance is $${String(balance.available_cad ?? 0)}; withdrawals start at $${String(balance.minimum_cad ?? "")}.`);
      }
      return {
        ok: true,
        preview: true,
        provider_id: String(a.provider_id),
        method,
        amount_micros: balance.available_micros ?? 0,
        amount_cad: balance.available_cad ?? 0,
        minimum_cad: balance.minimum_cad,
        held_cad: balance.held_cad ?? 0,
        held_jobs: balance.held_jobs ?? 0,
        can_withdraw: Boolean(balance.can_withdraw) && ready,
        blockers,
        message:
          (blockers.length
            ? "Would not withdraw now: " + blockers.join(" ")
            : `Would withdraw the whole balance, $${String(balance.available_cad ?? 0)}, to ${method}.`) +
          " A first withdrawal is held for a few days and one far above earlier ones waits for an " +
          "admin's review; the API decides both. Nothing has changed. Withdrawing needs the provider " +
          "signed in to the dashboard: send them to the earnings page, or call again with confirm:true " +
          "and report what the API says.",
      };
    }
    return client.post(`/api/providers/${providerId}/withdrawals`, { method });
  }));

  server.registerTool("register_provider", {
    inputSchema: z.object({
      provider_type: z.enum(["individual", "company"]).default("individual"),
      legal_name: z.string().max(200).default(""),
      province: z.string().max(40).default("").describe("ON, QC, BC … or a region code"),
      country: z.string().max(2).default("").describe("ISO-3166 alpha-2; omit to use the saved seller profile"),
      corporation_name: z.string().max(200).default("").describe("Required for provider_type=company"),
      business_number: z.string().max(40).default(""),
      gst_hst_number: z.string().max(40).default(""),
      confirm: z.boolean().default(false).describe("false (the default) previews and changes nothing; true acts"),
    }),
    outputSchema: output,
    annotations: { readOnlyHint: false, destructiveHint: true, idempotentHint: true, openWorldHint: false },
  }, diagnosticHandler(user, "register_provider", async a => {
    if (!a.confirm) {
      return {
        ok: true,
        preview: true,
        provider_type: String(a.provider_type ?? "individual"),
        legal_name: String(a.legal_name ?? ""),
        province: String(a.province ?? ""),
        country: String(a.country ?? ""),
        message:
          "Would register this account as a provider and open its payout account with Stripe, " +
          "under the details above. Onboarding then finishes in the browser. Nothing has " +
          "changed. Check the details with the user, then call again with confirm:true.",
      };
    }
    const data = await client.post("/api/providers/register", {
      // The API derives the provider identity from the credential and ignores
      // any id sent, so none is sent. `email` must match the caller's own or
      // the route refuses — it is not a parameter the model gets to choose.
      provider_id: "",
      email: user?.email ?? "",
      provider_type: String(a.provider_type ?? "individual"),
      legal_name: String(a.legal_name ?? ""),
      province: String(a.province ?? ""),
      country: String(a.country ?? ""),
      corporation_name: String(a.corporation_name ?? ""),
      business_number: String(a.business_number ?? ""),
      gst_hst_number: String(a.gst_hst_number ?? ""),
    }) as Record<string, unknown>;
    // The route serves the browser too, so it returns an AccountLink and the
    // Connect account id. Neither leaves here: an AccountLink can set the
    // external bank account, which makes the URL a payout-destination-change
    // capability, and Stripe's own guidance is not to distribute it. Same
    // call as `list_pending_verifications` declining the `client_secret`.
    delete data.onboarding_url;
    delete data.stripe_account_id;
    return { ...data, finish_onboarding_at: "https://xcelsior.ca/onboarding/provider" };
  }));

  server.registerTool("get_paypal_status", {
    inputSchema: z.object({ provider_id: id.describe("From list_providers, or the caller's own") }),
    outputSchema: output,
    annotations: { readOnlyHint: true, destructiveHint: false, idempotentHint: true, openWorldHint: false },
  }, diagnosticHandler(user, "get_paypal_status", a => client.get(`/api/providers/${encodeURIComponent(String(a.provider_id))}/paypal`)));

  server.registerTool("get_wise_status", {
    inputSchema: z.object({ provider_id: id.describe("From list_providers, or the caller's own") }),
    outputSchema: output,
    annotations: { readOnlyHint: true, destructiveHint: false, idempotentHint: true, openWorldHint: false },
  }, diagnosticHandler(user, "get_wise_status", a => client.get(`/api/providers/${encodeURIComponent(String(a.provider_id))}/wise`)));

  server.registerTool("get_my_reputation", {
    inputSchema: z.object({}),
    outputSchema: output,
    annotations: { readOnlyHint: true, destructiveHint: false, idempotentHint: true, openWorldHint: false },
  }, diagnosticHandler(user, "get_my_reputation", () => client.get("/api/reputation/me")));

  server.registerTool("get_reputation_journey", {
    inputSchema: z.object({}),
    outputSchema: output,
    annotations: { readOnlyHint: true, destructiveHint: false, idempotentHint: true, openWorldHint: false },
  }, diagnosticHandler(user, "get_reputation_journey", () => client.get("/api/reputation/me/journey")));

  server.registerTool("get_trust_tiers", {
    inputSchema: z.object({}),
    outputSchema: output,
    annotations: { readOnlyHint: true, destructiveHint: false, idempotentHint: true, openWorldHint: false },
  }, diagnosticHandler(user, "get_trust_tiers", () => client.get("/api/trust-tiers")));

  server.registerTool("get_reputation_breakdown", {
    inputSchema: z.object({ entity_id: id.describe("The caller's own provider_id from list_providers, or a host_id from get_host_capacity") }),
    outputSchema: output,
    annotations: { readOnlyHint: true, destructiveHint: false, idempotentHint: true, openWorldHint: false },
  }, diagnosticHandler(user, "get_reputation_breakdown", a => client.get(`/api/reputation/${encodeURIComponent(String(a.entity_id))}/breakdown`)));

  server.registerTool("get_provider_earnings", {
    inputSchema: z.object({ provider_id: id.describe("From list_providers, or the caller's own") }),
    outputSchema: output,
    annotations: { readOnlyHint: true, destructiveHint: false, idempotentHint: true, openWorldHint: false },
  }, diagnosticHandler(user, "get_provider_earnings", a => client.get(`/api/providers/${encodeURIComponent(String(a.provider_id))}/earnings`)));

  server.registerTool("get_active_lease", {
    inputSchema: z.object({ job_id: id }),
    outputSchema: output,
    annotations: { readOnlyHint: true, destructiveHint: false, idempotentHint: true, openWorldHint: false },
  }, diagnosticHandler(user, "get_active_lease", a => client.get(`/api/v1/instances/${encodeURIComponent(String(a.job_id))}/active-lease`)));

  server.registerTool("get_scheduler_health", {
    inputSchema: z.object({}),
    outputSchema: output,
    annotations: { readOnlyHint: true, destructiveHint: false, idempotentHint: true, openWorldHint: false },
  }, diagnosticHandler(user, "get_scheduler_health", () => client.get("/api/v1/control-plane/health")));

  server.registerTool("get_host_capacity", {
    inputSchema: z.object({ host_id: id }),
    outputSchema: output,
    annotations: { readOnlyHint: true, destructiveHint: false, idempotentHint: true, openWorldHint: false },
  }, diagnosticHandler(user, "get_host_capacity", a => client.get(`/api/v1/hosts/${encodeURIComponent(String(a.host_id))}/capacity`)));

  server.registerTool("list_reconciliation_findings", {
    inputSchema: z.object({
      status: z.enum(["open", "resolved", "all"]).default("open"),
      cursor: z.string().max(512).optional(),
      limit: z.number().int().min(1).max(200).default(100),
    }),
    outputSchema: output,
    annotations: { readOnlyHint: true, destructiveHint: false, idempotentHint: true, openWorldHint: false },
  }, diagnosticHandler(user, "list_reconciliation_findings", a => client.get("/api/v1/control-plane/reconciliation-findings", {
    status: String(a.status), cursor: a.cursor ? String(a.cursor) : undefined, limit: Number(a.limit),
  })));

  // Slurm: read the reconciler's copy. These never reach a cluster, which is
  // the point: agents can watch without adding load (Alliance's automation
  // nodes are "not suitable for usage of AI agents").
  server.registerTool("list_hpc_clusters", {
    inputSchema: z.object({}),
    outputSchema: output,
    annotations: { readOnlyHint: true, destructiveHint: false, idempotentHint: true, openWorldHint: false },
  }, diagnosticHandler(user, "list_hpc_clusters", () => client.get("/api/v1/hpc/clusters")));

  server.registerTool("list_hpc_jobs", {
    inputSchema: z.object({
      cluster_id: id.optional(),
      state: z.enum(["open", "settled", "all"]).default("open"),
      cursor: z.string().max(512).optional(),
      limit: z.number().int().min(1).max(200).default(100),
    }),
    outputSchema: output,
    annotations: { readOnlyHint: true, destructiveHint: false, idempotentHint: true, openWorldHint: false },
  }, diagnosticHandler(user, "list_hpc_jobs", a => client.get("/api/v1/hpc/jobs", {
    cluster_id: a.cluster_id ? String(a.cluster_id) : undefined,
    state: String(a.state), cursor: a.cursor ? String(a.cursor) : undefined, limit: Number(a.limit),
  })));

  server.registerTool("get_hpc_job", {
    inputSchema: z.object({ xcelsior_job_id: id }),
    outputSchema: output,
    annotations: { readOnlyHint: true, destructiveHint: false, idempotentHint: true, openWorldHint: false },
  }, diagnosticHandler(user, "get_hpc_job", a => client.get(`/api/v1/hpc/jobs/${encodeURIComponent(String(a.xcelsior_job_id))}`)));

  server.registerTool("get_hpc_job_output", {
    inputSchema: z.object({
      xcelsior_job_id: id,
      stream: z.enum(["out", "err"]).default("out"),
    }),
    outputSchema: output,
    annotations: { readOnlyHint: true, destructiveHint: false, idempotentHint: true, openWorldHint: false },
  }, diagnosticHandler(user, "get_hpc_job_output", a => client.get(`/api/v1/hpc/jobs/${encodeURIComponent(String(a.xcelsior_job_id))}/output`, {
    stream: String(a.stream),
  })));

  // Slurm writes. Both only change Xcelsior's own records: the control
  // plane's submitter and reconciler are what talk to the cluster, on their
  // own schedule. A research-only (Alliance) cluster is refused by the API
  // with a 403 problem before anything is written.
  server.registerTool("submit_hpc_job", {
    inputSchema: z.object({
      cluster_id: id,
      command: z.string().min(1).max(8192),
      idempotency_key: z.string().min(8).max(200),
      name: z.string().min(1).max(128).optional(),
      num_gpus: z.number().int().min(0).max(64).default(1),
      gpu_model: z.string().min(1).max(64).optional(),
      image: z.string().min(1).max(256).optional(),
      confirm: z.boolean().default(false).describe("false (the default) previews and changes nothing; true acts"),
    }),
    outputSchema: output,
    annotations: { readOnlyHint: false, destructiveHint: true, idempotentHint: true, openWorldHint: false },
  }, diagnosticHandler(user, "submit_hpc_job", async (a) => {
    if (a.confirm !== true) {
      return {
        ok: true,
        preview: true,
        cluster_id: String(a.cluster_id),
        command: String(a.command),
        message:
          "Would queue this Slurm job. Nothing has been submitted. Call again with confirm:true.",
      };
    }
    return client.post("/api/v1/hpc/jobs", {
    cluster_id: String(a.cluster_id),
    command: String(a.command),
    idempotency_key: String(a.idempotency_key),
    num_gpus: Number(a.num_gpus),
    ...(a.name ? { name: String(a.name) } : {}),
    ...(a.gpu_model ? { gpu_model: String(a.gpu_model) } : {}),
    ...(a.image ? { image: String(a.image) } : {}),
  }, { idempotencyKey: String(a.idempotency_key), retry: "idempotent" });
  }));

  server.registerTool("cancel_hpc_job", {
    inputSchema: z.object({
      xcelsior_job_id: id,
      confirm: z.boolean().default(false),
    }),
    outputSchema: output,
    annotations: { readOnlyHint: false, destructiveHint: true, idempotentHint: true, openWorldHint: false },
  }, diagnosticHandler(user, "cancel_hpc_job", async a => {
    const jobId = String(a.xcelsior_job_id);
    if (a.confirm !== true) {
      return {
        preview: true,
        xcelsior_job_id: jobId,
        message: "Cancelling stops this Slurm job; work it has not written out is lost. " +
          "Set confirm:true to cancel. Nothing has changed.",
      };
    }
    return client.delete(`/api/v1/hpc/jobs/${encodeURIComponent(jobId)}`);
  }));

  server.registerTool("get_mcp_action_status", {
    inputSchema: z.object({
      plan_id: id,
      wait_seconds: z.number().int().min(0).max(MAX_WAIT_SECONDS).default(0).describe(
        "While the plan is waiting for the user's approval, keep checking for up to this many " +
        "seconds and return as soon as it is approved, declined or expired. Use it right after " +
        "sending the user an approval link instead of asking them what the page showed.",
      ),
    }),
    outputSchema: output,
    annotations: { readOnlyHint: true, destructiveHint: false, idempotentHint: true, openWorldHint: false },
    // The plan card calls this to learn of the approval.
    _meta: PLAN_APP_CALLABLE_META,
  }, async (args, extra) => {
    const required = TOOL_SCOPES.get_mcp_action_status;
    if (!userHasScope(user?.scopes, required)) {
      return structuredResult(
        { ok: false, code: "insufficient_scope", ...scopeDenial("get_mcp_action_status", user) },
        `Access denied: requires ${describeScopeRequirement(required)}.`,
      );
    }
    return waitForPlan(client, String(args.plan_id), Number(args.wait_seconds ?? 0), extra);
  });
}
