import { z } from "zod";
import type { McpServer } from "@modelcontextprotocol/sdk/server/mcp.js";
import type { XcelsiorApiClient } from "../client/api.js";
import { apiProblem, formatApiError } from "../client/errors.js";
import { jsonText, structuredResult } from "../lib/format.js";
import { notOnThisAccount, readPreviewTarget } from "../lib/preview-target.js";
import { TOOL_SCOPES } from "../auth/scopes.js";
import { scopeDenial } from "../auth/denial.js";
import type { AuthUser } from "../auth/bearer.js";

type PresetTokenPrice = {
  input_price_cad_per_m: number;
  output_price_cad_per_m: number;
  cached_input_price_cad_per_m: number;
};

function scopeDenied(tool: string, user: AuthUser | undefined) {
  const denial = scopeDenial(tool, user);
  return denial ? jsonText(denial) : null;
}

export function registerServerlessTools(
  server: McpServer,
  client: XcelsiorApiClient,
  user?: AuthUser,
): void {
  server.registerTool(
    "list_serverless_endpoints",
    {
      inputSchema: z.object({
        include_presets: z.boolean().default(false).describe("Also list the model presets and published token rates available when creating an endpoint."),
      }),
      annotations: { readOnlyHint: true, destructiveHint: false, idempotentHint: true, openWorldHint: false },
    },
    async ({ include_presets }) => {
      const denied = scopeDenied("list_serverless_endpoints", user);
      if (denied) return denied;
      try {
        const endpoints = client.get<Record<string, unknown>>("/api/v2/serverless/endpoints");
        if (!include_presets) return jsonText(await endpoints);
        const [data, pricing] = await Promise.all([
          endpoints,
          client.get<{ quotes: Record<string, PresetTokenPrice> }>("/api/v2/serverless/preset-token-pricing"),
        ]);
        const preset_prices = Object.entries(pricing.quotes).map(([model_ref, rates]) => ({
          model_ref,
          input_price_cad_per_m: rates.input_price_cad_per_m,
          output_price_cad_per_m: rates.output_price_cad_per_m,
          cached_input_price_cad_per_m: rates.cached_input_price_cad_per_m,
        }));
        return jsonText({ ...data, preset_prices });
      } catch (e) {
        return jsonText({ error: formatApiError(e) });
      }
    },
  );

  server.registerTool(
    "create_serverless_endpoint",
    {
      inputSchema: z.object({
        name: z.string().min(1).max(128),
        model_ref: z.string().describe("HuggingFace model id or image ref"),
        gpu_tier: z.string().default("RTX 4090"),
        gpu_count: z.number().int().min(1).max(8).default(1),
        region: z.string().default("").describe("Omit for any region"),
        min_workers: z.number().int().min(0).max(32).default(0),
        max_workers: z.number().int().min(1).max(32).default(2),
        confirm: z.boolean().default(false),
        plan_id: z.string().min(1).max(160).optional(),
        idempotency_key: z.string().uuid().optional(),
      }),
      outputSchema: z.object({ preview: z.boolean().optional(), plan_id: z.string().optional() }).passthrough(),
      annotations: { readOnlyHint: false, destructiveHint: true, idempotentHint: true, openWorldHint: false },
    },
    async (args) => {
      const denied = scopeDenied("create_serverless_endpoint", user);
      if (denied) return denied;
      const { confirm, plan_id, idempotency_key, ...payload } = args;
      if (!confirm || !plan_id) {
        try {
          const plan = await client.post<Record<string, unknown>>(
            "/api/v1/serverless/endpoint-plans", payload,
            { idempotencyKey: idempotency_key, retry: idempotency_key ? "idempotent" : "none" },
          );
          return structuredResult({
            ...plan,
            approval_required: Boolean(confirm && !plan_id),
          }, "Review and approve the serverless endpoint plan before execution.");
        } catch (e) {
          return structuredResult({ preview: true, ...apiProblem(e) });
        }
      }
      try {
        const data = await client.post<Record<string, unknown>>(
          `/api/v1/serverless/endpoint-plans/${encodeURIComponent(plan_id)}/execute`,
          { confirm: true },
          { idempotencyKey: idempotency_key, retry: idempotency_key ? "idempotent" : "none" },
        );
        return structuredResult(data, `Serverless endpoint plan ${plan_id} executed.`);
      } catch (e) {
        return structuredResult({ ...apiProblem(e), plan_id });
      }
    },
  );

  server.registerTool(
    "should_i_run_pel_job",
    {
      inputSchema: z.object({
        endpoint_id: z.string().optional(),
        model_ref: z.string().optional(),
        estimated_input_tokens: z.number().int().min(0).default(1000),
        estimated_output_tokens: z.number().int().min(0).default(500),
        duration_hours: z.number().min(0).max(168).default(0.1),
        gpu_tier: z.string().default("RTX 4090"),
      }),
      annotations: { readOnlyHint: true, destructiveHint: false, idempotentHint: true, openWorldHint: false },
    },
    async (args) => {
      const denied = scopeDenied("should_i_run_pel_job", user);
      if (denied) return denied;
      try {
        const data = await client.post("/api/v2/serverless/should-i-run-this", args);
        return jsonText(data);
      } catch (e) {
        return jsonText({ error: formatApiError(e) });
      }
    },
  );

  server.registerTool(
    "run_serverless_job",
    {
      inputSchema: z.object({
        endpoint_id: z.string(),
        input: z.record(z.string(), z.unknown()).default({}),
        webhook: z.string().url().optional(),
        idempotency_key: z.string().uuid().optional().describe("Stable request UUID. Reuse the same key and exact inputs when retrying the same job."),
        confirm: z.boolean().default(false).describe("false (the default) previews and changes nothing; true acts"),
      }),
      annotations: { readOnlyHint: false, destructiveHint: true, idempotentHint: false, openWorldHint: false },
    },
    async ({ endpoint_id, input, webhook, idempotency_key, confirm }) => {
      const denied = scopeDenied("run_serverless_job", user);
      if (denied) return denied;
      if (!confirm) {
        const target = await readPreviewTarget(
          () => client.get(`/api/v2/serverless/endpoints/${encodeURIComponent(endpoint_id)}`),
          `endpoint ${endpoint_id}`,
          "list_serverless_endpoints",
        );
        if (!target.found) return target.result;
        const endpoint = (target.value.endpoint ?? target.value) as Record<string, unknown>;
        return jsonText({
          ok: true,
          preview: true,
          endpoint_id,
          name: endpoint.name ?? null,
          status: endpoint.status ?? null,
          message:
            `Would run one job on ${endpoint.name ?? endpoint_id} (${endpoint.status ?? "status unknown"}), ` +
            "billed for the work it does. Nothing has run. Call again with confirm:true.",
        });
      }
      try {
        const body: Record<string, unknown> = { input };
        if (webhook) body.webhook = webhook;
        const data = await client.post(
          `/v1/serverless/${encodeURIComponent(endpoint_id)}/run`,
          body,
          { idempotencyKey: idempotency_key, retry: idempotency_key ? "idempotent" : "none" },
        );
        return jsonText(data);
      } catch (e) {
        return jsonText({ error: formatApiError(e) });
      }
    },
  );

  server.registerTool(
    "get_serverless_job_status",
    {
      inputSchema: z.object({
        endpoint_id: z.string(),
        job_id: z.string(),
      }),
      annotations: { readOnlyHint: true, destructiveHint: false, idempotentHint: true, openWorldHint: false },
    },
    async ({ endpoint_id, job_id }) => {
      const denied = scopeDenied("get_serverless_job_status", user);
      if (denied) return denied;
      try {
        const data = await client.get(
          `/v1/serverless/${encodeURIComponent(endpoint_id)}/status/${encodeURIComponent(job_id)}`,
        );
        return jsonText(data);
      } catch (e) {
        return jsonText({ error: formatApiError(e) });
      }
    },
  );

  server.registerTool(
    "get_serverless_endpoint",
    { inputSchema: z.object({ endpoint_id: z.string().min(1) }), annotations: { readOnlyHint: true, destructiveHint: false, idempotentHint: true, openWorldHint: false } },
    async ({ endpoint_id }) => {
      const denied = scopeDenied("get_serverless_endpoint", user);
      if (denied) return denied;
      try {
        return jsonText(
          await client.get(`/api/v2/serverless/endpoints/${encodeURIComponent(endpoint_id)}`),
        );
      } catch (e) {
        return jsonText({ error: formatApiError(e) });
      }
    },
  );

  server.registerTool(
    "get_serverless_endpoint_health",
    { inputSchema: z.object({ endpoint_id: z.string().min(1) }), annotations: { readOnlyHint: true, destructiveHint: false, idempotentHint: true, openWorldHint: false } },
    async ({ endpoint_id }) => {
      const denied = scopeDenied("get_serverless_endpoint_health", user);
      if (denied) return denied;
      try {
        return jsonText(
          await client.get(`/api/v2/serverless/endpoints/${encodeURIComponent(endpoint_id)}/health`),
        );
      } catch (e) {
        return jsonText({ error: formatApiError(e) });
      }
    },
  );

  server.registerTool(
    "list_serverless_endpoint_jobs",
    {
      inputSchema: z.object({
        endpoint_id: z.string().min(1),
        limit: z.number().int().min(1).max(200).default(50),
      }),
      annotations: { readOnlyHint: true, destructiveHint: false, idempotentHint: true, openWorldHint: false },
    },
    async ({ endpoint_id, limit }) => {
      const denied = scopeDenied("list_serverless_endpoint_jobs", user);
      if (denied) return denied;
      try {
        return jsonText(
          await client.get(`/api/v2/serverless/endpoints/${encodeURIComponent(endpoint_id)}/jobs`, {
            limit: Number(limit ?? 50),
          }),
        );
      } catch (e) {
        return jsonText({ error: formatApiError(e) });
      }
    },
  );

  /**
   * The exits.
   *
   * GT0 surfaced a pattern across the whole surface: entrances exist where
   * exits do not. An agent could create a serverless endpoint and run jobs on
   * it, and had no tool to stop either — the money-moving direction was
   * reachable and the money-stopping direction was not.
   *
   * Both are confirm-gated for the same reason `cancel_instance` is: they end
   * work in flight, and a preview costs one call while an unwanted cancellation
   * costs the run.
   *
   * A note on scope. `TOOL_SCOPES` requires `inference:write` for both, and the
   * MCP layer enforces it before the request is made — but the routes
   * themselves check ownership only and read no scope at all (34 of 35 on that
   * surface; see `tests/test_serverless_writes_honour_scope.py`). So the
   * enforcement here is real for anything arriving through a tool and is *not*
   * a substitute for scoping the routes. That work is tracked, not done.
   */
  server.registerTool(
    "cancel_serverless_job",
    {
      inputSchema: z.object({
        endpoint_id: z.string().min(1).max(160),
        job_id: z.string().min(1).max(160),
        confirm: z.boolean().default(false),
      }),
      annotations: { readOnlyHint: false, destructiveHint: true, idempotentHint: true, openWorldHint: false },
    },
    async ({ endpoint_id, job_id, confirm }) => {
      const denied = scopeDenied("cancel_serverless_job", user);
      if (denied) return denied;
      if (!confirm) {
        const target = await readPreviewTarget(
          () =>
            client.get(
              `/v1/serverless/${encodeURIComponent(endpoint_id)}/status/${encodeURIComponent(job_id)}`,
            ),
          `inference job ${job_id} on ${endpoint_id}`,
          "list_serverless_endpoint_jobs",
        );
        if (!target.found) return target.result;
        return jsonText({
          ok: true,
          preview: true,
          status: target.value.status ?? null,
          endpoint_id,
          job_id,
          message:
            "Set confirm:true to cancel this inference job. It stops the work " +
            "and its spend; anything the job had not returned is lost.",
        });
      }
      try {
        return jsonText(
          // One template literal, not two concatenated. Split across a `+` the
          // path becomes unreadable to `tests/test_tools_reach_the_routes_they_call.py`,
          // which resolves every tool call site against the live route table —
          // and it read this as `POST /api/v2/serverless/endpoints/{}`, a route
          // that does not exist. A path a guard cannot parse is a path nobody
          // verifies.
          await client.post(
            `/api/v2/serverless/endpoints/${encodeURIComponent(endpoint_id)}/jobs/${encodeURIComponent(job_id)}/cancel`,
          ),
        );
      } catch (e) {
        return jsonText({ error: formatApiError(e) });
      }
    },
  );

  server.registerTool(
    "delete_serverless_endpoint",
    {
      inputSchema: z.object({
        endpoint_id: z.string().min(1).max(160),
        confirm: z.boolean().default(false),
      }),
      annotations: { readOnlyHint: false, destructiveHint: true, idempotentHint: true, openWorldHint: false },
    },
    async ({ endpoint_id, confirm }) => {
      const denied = scopeDenied("delete_serverless_endpoint", user);
      if (denied) return denied;
      if (!confirm) {
        const target = await readPreviewTarget(
          () => client.get(`/api/v2/serverless/endpoints/${encodeURIComponent(endpoint_id)}`),
          `endpoint ${endpoint_id}`,
          "list_serverless_endpoints",
        );
        if (!target.found) return target.result;
        const endpoint = (target.value.endpoint ?? target.value) as Record<string, unknown>;
        return jsonText({
          ok: true,
          preview: true,
          name: endpoint.name ?? null,
          endpoint_id,
          message:
            "Set confirm:true to delete this endpoint. It stops the endpoint " +
            "serving and ends its idle cost. Jobs still in flight on it are " +
            "cancelled, and the endpoint id stops resolving.",
        });
      }
      try {
        return jsonText(
          await client.delete(
            `/api/v2/serverless/endpoints/${encodeURIComponent(endpoint_id)}`,
          ),
        );
      } catch (e) {
        return jsonText({ error: formatApiError(e) });
      }
    },
  );
}
