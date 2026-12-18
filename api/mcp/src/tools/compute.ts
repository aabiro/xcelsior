import { createHash } from "node:crypto";
import { PLAN_APP_TOOL_META } from "../lib/plan-app.js";
import { z } from "zod";
import type { McpServer } from "@modelcontextprotocol/sdk/server/mcp.js";
import type { XcelsiorApiClient } from "../client/api.js";
import { ApiError, apiProblem, formatApiError } from "../client/errors.js";
import { jsonText, structuredResult } from "../lib/format.js";
import { notOnThisAccount, readPreviewTarget } from "../lib/preview-target.js";
import { inspectSshKeyInput } from "../lib/ssh-key.js";
import { formatCad, runwayPhrase, spendCapFacts } from "../lib/spend-cap.js";
import { DEFAULT_IMAGE, describeLaunchPreview, limitInputs, requireLimit } from "../lib/launch-preview.js";
import { presentPreview } from "../lib/approval-prompt.js";
import { sshConnection } from "../lib/instance-ssh.js";
import { instanceStateSentence } from "../lib/instance-state.js";
import { describeBudget } from "./budget.js";
import { answerRefusedStart, signInSchemes } from "../lib/approval-step-up.js";
import { loadConfig } from "../config.js";
import { scopeDenial } from "../auth/denial.js";
import type { AuthUser } from "../auth/bearer.js";

const { apiUrl } = loadConfig();
const wsBase = apiUrl.replace(/^http/, "ws");

function scopeDenied(tool: string, user: AuthUser | undefined) {
  const denial = scopeDenial(tool, user);
  return denial ? jsonText(denial) : null;
}

export function registerComputeTools(
  server: McpServer,
  client: XcelsiorApiClient,
  user?: AuthUser,
): void {
  server.registerTool(
    "list_instances",
    {
      inputSchema: z.object({
        status: z
          .string()
          .optional()
          .describe("Filter: queued, assigned, starting, running, completed, failed, cancelled"),
        cursor: z.string().max(128).optional(),
        limit: z.number().int().min(1).max(200).default(100),
      }),
      annotations: { readOnlyHint: true, destructiveHint: false, idempotentHint: true, openWorldHint: false },
    },
    async ({ status, cursor, limit }) => {
      const denied = scopeDenied("list_instances", user);
      if (denied) return denied;
      try {
        const data = await client.get<Record<string, unknown>>("/instances", status ? { status } : undefined);
        const rows = Array.isArray(data.instances) ? data.instances : [];
        let offset = 0;
        if (cursor) {
          try { offset = Number(Buffer.from(cursor, "base64url").toString("utf8")); } catch { offset = -1; }
          if (!Number.isSafeInteger(offset) || offset < 0) return jsonText({ ok: false, code: "invalid_cursor" });
        }
        const page = rows.slice(offset, offset + limit);
        return jsonText({
          ...data, instances: page,
          next_cursor: offset + limit < rows.length
            ? Buffer.from(String(offset + limit)).toString("base64url") : null,
        });
      } catch (e) {
        return jsonText({ error: formatApiError(e) });
      }
    },
  );

  server.registerTool(
    "get_instance",
    {
      inputSchema: z.object({
        job_id: z.string().describe("Instance job ID"),
      }),
      annotations: { readOnlyHint: true, destructiveHint: false, idempotentHint: true, openWorldHint: false },
    },
    async ({ job_id }) => {
      const denied = scopeDenied("get_instance", user);
      if (denied) return denied;
      try {
        const data = await client.get<Record<string, unknown>>(`/api/v1/instances/${encodeURIComponent(job_id)}`);
        const instance = ((data?.instance ?? data) ?? {}) as Record<string, unknown>;
        // A running instance also says when it stops itself; a failed budget
        // read only drops that half of the sentence.
        let budget: string | null = null;
        if (instance.status === "running") {
          try {
            const cap = await client.get<Record<string, unknown>>(
              `/api/v1/instances/${encodeURIComponent(job_id)}/spend-cap`,
            );
            budget = describeBudget(job_id, cap);
          } catch {
            budget = null;
          }
        }
        return jsonText({ ...data, state: instanceStateSentence({ job_id, ...instance }, budget) });
      } catch (e) {
        return jsonText({ error: formatApiError(e) });
      }
    },
  );

  server.registerTool(
    "get_instance_logs",
    {
      inputSchema: z.object({
        job_id: z.string(),
        limit: z.number().int().min(1).max(500).default(100),
      }),
      annotations: { readOnlyHint: true, destructiveHint: false, idempotentHint: true, openWorldHint: false },
    },
    async ({ job_id, limit }) => {
      const denied = scopeDenied("get_instance_logs", user);
      if (denied) return denied;
      try {
        const data = await client.get(`/instances/${encodeURIComponent(job_id)}/logs`, { limit });
        return jsonText(data);
      } catch (e) {
        return jsonText({ error: formatApiError(e) });
      }
    },
  );

  server.registerTool(
    "create_instance",
    {
      inputSchema: z.object({
        name: z.string().min(1).max(128),
        vram_needed_gb: z.number().min(0).default(0),
        num_gpus: z.number().int().min(1).max(64).default(1),
        gpu_model: z.string().optional(),
        host_id: z.string().optional(),
        image: z.string().optional().describe(
          `Container image. Defaults to ${DEFAULT_IMAGE} (Ubuntu 22.04 with CUDA 12.4), which ` +
            "every host has already pulled. An instance without an image cannot start.",
        ),
        git_repo: z.string().max(512).optional(),
        init_script: z.string().max(4096).optional(),
        pricing_mode: z.enum(["on_demand"]).default("on_demand"),
        whole_machine: z.boolean().optional().describe(
          "Rent every GPU on one machine. num_gpus must equal that machine's GPU count. " +
            "Priced at the GPU's published rate times its GPU count.",
        ),
        max_rate_micros: z.number().int().positive().optional().describe(
          "The rate per GPU-hour the user was shown, in micros (1,000,000 is $1.00), or the most " +
            "they will pay. If today's rate is higher, the launch is refused with the new rate to " +
            "confirm; at or under it, the instance launches at today's rate.",
        ),
        interactive: z.boolean().default(true),
        restart_elsewhere_on_host_failure: z.boolean().optional().describe(
          "If the machine running this instance fails mid-run, start a new rental of the same GPU " +
            "model at once, at the front of the line on another machine. It is a new rental with its " +
            "own quote, funding hold and spending limit. Without it, the user is offered that " +
            "relaunch and it starts only when they confirm. Either way the failed run is not billed " +
            "after the machine stopped running it, and the user gets a failure credit within the " +
            "account's limit.",
        ),
        // Required on the preview, enforced in the handler rather than here:
        // the execute call carries only plan_id, and the limit is already
        // bound into the approved plan.
        ...limitInputs(),
        confirm: z.boolean().default(false),
        plan_id: z.string().min(1).max(160).optional(),
        idempotency_key: z.string().uuid().optional(),
      }),
      outputSchema: z.object({
        preview: z.boolean().optional(),
        plan_id: z.string().optional(),
        approval_state: z.string().optional(),
        approval_required: z.boolean().optional(),
        canonical_spec: z.record(z.string(), z.unknown()).optional(),
        estimate: z.record(z.string(), z.unknown()).optional(),
        availability: z.record(z.string(), z.unknown()).optional(),
        // Null when no person has to approve (standing policy). `optional()`
        // alone rejected that, so such a preview failed output validation.
        approval_url: z.string().nullable().optional(),
        expires_at: z.string().nullable().optional(),
        spend_cap: z.record(z.string(), z.unknown()).nullable().optional(),
      }).passthrough(),
      annotations: {
        readOnlyHint: false,
        destructiveHint: true,
        idempotentHint: true,
        openWorldHint: false,
      },
      // The plan card, in chat apps that host MCP Apps, and the sign-in that
      // ChatGPT asks for its approval in.
      _meta: { ...PLAN_APP_TOOL_META, ...signInSchemes("create_instance") },
    },
    async (args, extra) => {
      const denied = scopeDenied("create_instance", user);
      if (denied) return denied;

      const { confirm, plan_id, idempotency_key, max_minutes, max_spend_cad, ...spec } = args;
      if (!confirm || !plan_id) {
        // Before any API call: a plan without a limit is the plan that
        // authorized an hour while the agent told the user ten minutes.
        const limit = requireLimit(max_minutes, max_spend_cad);
        if (!limit.ok) return limit.result;
        // A plan without an image was approved, then refused on the host
        // ("no image specified"): the user approved something that could
        // never start. Every host has pulled the default.
        const image = spec.image?.trim() || DEFAULT_IMAGE;
        try {
          const plan = await client.post<Record<string, unknown>>(
            "/api/v1/launch-plans",
            { ...spec, image, ...limit.fields },
            { idempotencyKey: idempotency_key, retry: idempotency_key ? "idempotent" : "none" },
          );
          const request = {
            gpuModel: spec.gpu_model,
            numGpus: spec.num_gpus,
            image,
            restartElsewhereOnHostFailure: spec.restart_elsewhere_on_host_failure === true,
          };
          return presentPreview(describeLaunchPreview(plan, "create_instance", request), { server, extra, client, user });
        } catch (e) {
          return structuredResult({ preview: true, ...apiProblem(e) });
        }
      }

      try {
        const data = await client.post<Record<string, unknown>>(
          `/api/v1/launch-plans/${encodeURIComponent(plan_id)}/execute`,
          { confirm: true },
          { idempotencyKey: idempotency_key, retry: idempotency_key ? "idempotent" : "none" },
        );
        const executedPlan = (data.plan ?? null) as Record<string, unknown> | null;
        const cap = executedPlan ? spendCapFacts(executedPlan) : null;
        const capLine = cap?.limitMicros
          ? ` It stops itself at its spending limit of ${formatCad(cap.limitMicros)}` +
            `${cap.minutes !== null ? ` (${runwayPhrase(cap.minutes, cap.hourlyMicros)})` : ""}.`
          : "";
        const jobId = executedPlan?.job_id;
        const watch = typeof jobId === "string"
          ? { job_id: jobId, wait_for_ssh: true, poll_interval_seconds: 10 }
          : null;
        const next = watch
          ? " If the user expects terminal access, call watch_instance with the returned " +
            "terminal_watch arguments, then send the user the returned SSH command in a code block."
          : "";
        return structuredResult(
          { ...data, ...(watch ? { terminal_watch: watch } : {}) },
          `Launch plan ${plan_id} executed.${capLine}${next}`,
        );
      } catch (e) {
        const problem = apiProblem(e);
        return (
          (await answerRefusedStart(client, user, plan_id, problem, "create_instance")) ??
          structuredResult({ ...problem, plan_id })
        );
      }
    },
  );

  server.registerTool(
    "cancel_instance",
    {
      inputSchema: z.object({
        job_id: z.string(),
        confirm: z.boolean().default(false),
      }),
      annotations: { readOnlyHint: false, destructiveHint: true, idempotentHint: true, openWorldHint: false },
    },
    async ({ job_id, confirm }) => {
      const denied = scopeDenied("cancel_instance", user);
      if (denied) return denied;
      if (!confirm) {
        const target = await readPreviewTarget(
          () => client.get(`/api/v1/instances/${encodeURIComponent(job_id)}`),
          `instance ${job_id}`,
          "list_instances",
        );
        if (!target.found) return target.result;
        const instance = (target.value.instance ?? target.value.job ?? target.value) as Record<string, unknown>;
        return jsonText({
          ok: true,
          preview: true,
          message: `Set confirm:true to cancel ${instance.name ?? job_id} (${instance.status ?? "status unknown"}).`,
          job_id,
          name: instance.name ?? null,
          status: instance.status ?? null,
        });
      }
      try {
        const data = await client.post(`/instances/${encodeURIComponent(job_id)}/cancel`);
        return jsonText(data);
      } catch (e) {
        return jsonText({ error: formatApiError(e) });
      }
    },
  );

  server.registerTool(
    "terminate_instance",
    {
      inputSchema: z.object({
        job_id: z.string(),
        confirm: z.boolean().default(false),
      }),
      annotations: { readOnlyHint: false, destructiveHint: true, idempotentHint: true, openWorldHint: false },
    },
    async ({ job_id, confirm }) => {
      const denied = scopeDenied("terminate_instance", user);
      if (denied) return denied;
      if (!confirm) {
        const target = await readPreviewTarget(
          () => client.get(`/api/v1/instances/${encodeURIComponent(job_id)}`),
          `instance ${job_id}`,
          "list_instances",
        );
        if (!target.found) return target.result;
        const instance = (target.value.instance ?? target.value.job ?? target.value) as Record<string, unknown>;
        return jsonText({
          ok: true,
          preview: true,
          message: `Set confirm:true to permanently terminate ${instance.name ?? job_id} (${instance.status ?? "status unknown"}).`,
          job_id,
          name: instance.name ?? null,
          status: instance.status ?? null,
        });
      }
      try {
        const data = await client.post(`/instances/${encodeURIComponent(job_id)}/terminate`);
        return jsonText(data);
      } catch (e) {
        return jsonText({ error: formatApiError(e) });
      }
    },
  );

  server.registerTool(
    "stop_instance",
    {
      inputSchema: z.object({
        job_id: z.string(),
        confirm: z.boolean().default(false),
      }),
      annotations: { readOnlyHint: false, destructiveHint: true, idempotentHint: true, openWorldHint: false },
    },
    async ({ job_id, confirm }) => {
      const denied = scopeDenied("stop_instance", user);
      if (denied) return denied;
      if (!confirm) {
        const target = await readPreviewTarget(
          () => client.get(`/api/v1/instances/${encodeURIComponent(job_id)}`),
          `instance ${job_id}`,
          "list_instances",
        );
        if (!target.found) return target.result;
        const instance = (target.value.instance ?? target.value.job ?? target.value) as Record<string, unknown>;
        return jsonText({
          ok: true,
          preview: true,
          message:
            `Set confirm:true to stop ${instance.name ?? job_id} (${instance.status ?? "status unknown"}). ` +
            "The container is kept and the instance can be started again. Nothing has changed.",
          job_id,
          name: instance.name ?? null,
          status: instance.status ?? null,
        });
      }
      try {
        const data = await client.post(`/instances/${encodeURIComponent(job_id)}/stop`);
        return jsonText(data);
      } catch (e) {
        return jsonText({ error: formatApiError(e) });
      }
    },
  );

  server.registerTool(
    "register_ssh_key",
    {
      inputSchema: z.object({
        public_key: z
          .string()
          .min(1)
          .describe(
            "Your SSH *public* key — the contents of a .pub file, e.g. " +
              "'ssh-ed25519 AAAAC3... you@laptop'. Never send a private key.",
          ),
        name: z
          .string()
          .optional()
          .describe("A label for this key, e.g. 'laptop'. Defaults to 'default'."),
        confirm: z.boolean().default(false).describe("false (the default) previews and changes nothing; true acts"),
      }),
      annotations: { readOnlyHint: false, destructiveHint: true, idempotentHint: true, openWorldHint: false },
    },
    async ({ public_key, name, confirm }) => {
      const denied = scopeDenied("register_ssh_key", user);
      if (denied) return denied;

      // Classified before anything is sent: the one tool whose wrong argument
      // is itself a secret. See lib/ssh-key.ts.
      const inspection = inspectSshKeyInput(public_key);
      if (inspection.verdict !== "public") {
        return jsonText({
          ok: false,
          error:
            inspection.verdict === "private"
              ? "private_key_supplied"
              : "not_an_ssh_public_key",
          message: inspection.message,
        });
      }

      if (!confirm) {
        // Standing access: anyone with the matching private key gets a shell
        // on the user's instances. Say which key, by the fingerprint the user
        // can compare with `ssh-keygen -lf`, before adding it.
        const [type, blob] = inspection.key.split(/\s+/);
        const fingerprint = `SHA256:${createHash("sha256")
          .update(Buffer.from(blob ?? "", "base64"))
          .digest("base64")
          .replace(/=+$/, "")}`;
        return jsonText({
          ok: true,
          preview: true,
          key_type: type,
          fingerprint,
          name: name ?? "default",
          message:
            `Would register ${type} key ${fingerprint} as '${name ?? "default"}'. Anyone holding ` +
            "its private key could open a shell on this account's running instances. Nothing " +
            "has changed. Check the fingerprint with the user, then call again with confirm:true.",
        });
      }
      try {
        const data = await client.post("/api/ssh/keys", {
          public_key: inspection.key,
          name: name ?? "default",
        });
        return jsonText({
          ...(data as Record<string, unknown>),
          note:
            "Registered. Running interactive instances you own pick this up " +
            "without relaunching. Anyone holding the matching private key can " +
            "open a shell on them.",
        });
      } catch (e) {
        // The contract publishes `idempotentHint: true` for this tool, and the
        // endpoint is not: a second POST of the same key returns 409 "This key
        // is already added". A model that retried a call whose response was
        // lost would read that 409 as a failure and tell the user their key is
        // not registered — when it is. The desired end state holds, so report
        // it as reached, and say it was already there rather than claiming to
        // have done something.
        if (e instanceof ApiError && e.status === 409) {
          return jsonText({
            ok: true,
            already_registered: true,
            message:
              "That key was already registered on this account; nothing " +
              "changed. Your running interactive instances already accept it.",
          });
        }
        return jsonText({ error: formatApiError(e) });
      }
    },
  );

  server.registerTool(
    "list_ssh_keys",
    {
      // No arguments: the route resolves the account from the caller's own
      // credential, so there is no way to ask for somebody else's keys.
      inputSchema: z.object({}),
      annotations: { readOnlyHint: true, destructiveHint: false, idempotentHint: true, openWorldHint: false },
    },
    async () => {
      const denied = scopeDenied("list_ssh_keys", user);
      if (denied) return denied;
      try {
        // Fingerprints and names only — the response carries public keys, which
        // are public by construction, and no private material can exist here.
        const data = await client.get("/api/ssh/keys");
        return jsonText(data);
      } catch (e) {
        return jsonText({ error: formatApiError(e) });
      }
    },
  );

  server.registerTool(
    "delete_ssh_key",
    {
      inputSchema: z.object({
        key_id: z.string().min(1).max(160),
        confirm: z
          .boolean()
          .default(false)
          .describe("false returns a preview of the key that would be removed"),
      }),
      annotations: { readOnlyHint: false, destructiveHint: true, idempotentHint: true, openWorldHint: false },
    },
    async ({ key_id, confirm }) => {
      const denied = scopeDenied("delete_ssh_key", user);
      if (denied) return denied;
      // Preview first, for the same reason `delete_volume` does: revocation
      // reaches running instances, so someone working through that key is
      // disconnected. A model that guessed an id gets one chance to notice.
      if (!confirm) {
        try {
          const listing = (await client.get("/api/ssh/keys")) as Record<string, unknown>;
          const keys = (listing.keys as Array<Record<string, unknown>>) ?? [];
          const match = keys.find((k) => String(k.key_id ?? k.id) === key_id);
          if (!match) return notOnThisAccount(`key ${key_id}`, "list_ssh_keys");
          return jsonText({
            ok: true,
            preview: true,
            confirm_required: true,
            key: match,
            message:
              `Would remove ${match.name ?? key_id} (${match.fingerprint ?? "no fingerprint"}). ` +
              "Shell access is revoked on running instances too, disconnecting anyone " +
              "using it. Call again with confirm:true.",
          });
        } catch (e) {
          return jsonText({ error: formatApiError(e) });
        }
      }
      try {
        const data = await client.delete(`/api/ssh/keys/${encodeURIComponent(key_id)}`);
        return jsonText({
          ...(data as Record<string, unknown>),
          note:
            "Revoked, including on running instances. The user can restore access " +
            "by registering the same public key again; nobody else can do that for them.",
        });
      } catch (e) {
        return jsonText({ error: formatApiError(e) });
      }
    },
  );

  server.registerTool(
    "open_instance_access",
    {
      inputSchema: z.object({
        job_id: z.string(),
        method: z
          .enum(["auto", "ssh", "terminal"])
          .default("auto")
          .describe(
            "'ssh' returns the endpoint to connect to and spends nothing. " +
              "'terminal' mints a single-use browser/websocket ticket. 'auto' " +
              "prefers ssh when the instance publishes a port.",
          ),
        confirm: z.boolean().default(false).describe("false (the default) previews and changes nothing; true acts"),
      }),
      annotations: { readOnlyHint: false, destructiveHint: true, idempotentHint: false, openWorldHint: false },
    },
    async ({ job_id, method, confirm }) => {
      const denied = scopeDenied("open_instance_access", user);
      if (denied) return denied;

      let instance: Record<string, unknown>;
      try {
        const data = await client.get(`/instance/${encodeURIComponent(job_id)}`);
        instance = ((data as Record<string, unknown>)?.instance ?? data) as Record<string, unknown>;
      } catch (e) {
        return jsonText({ ok: false, error: formatApiError(e) });
      }

      const status = String(instance?.status ?? "unknown");
      if (status !== "running") {
        // Checked before minting anything. A terminal ticket is a credential
        // with a clock on it, and issuing one for an instance that cannot
        // accept a connection burns it for nothing and reads to the model as
        // "access is ready".
        return jsonText({
          ok: false,
          error: "instance_not_running",
          status,
          message:
            `This instance is '${status}', not running, so there is nothing to ` +
            "connect to yet. Use watch_instance to wait for it to reach running.",
        });
      }

      const ssh = sshConnection(instance?.ssh_port, instance?.host_key_fingerprint, job_id);
      const useSsh = method === "ssh" || (method === "auto" && ssh !== null);

      if (!confirm) {
        return jsonText({
          ok: true,
          preview: true,
          job_id,
          method: useSsh ? "ssh" : "terminal",
          message: useSsh
            ? `Would return the SSH endpoint for ${instance?.name ?? job_id}; nothing is minted. ` +
              "Call again with confirm:true."
            : `Would mint a single-use browser terminal ticket for ${instance?.name ?? job_id}: a ` +
              "short-lived credential that opens a shell. Nothing has been issued. Call again with confirm:true.",
        });
      }

      if (useSsh) {
        if (ssh === null) {
          return jsonText({
            ok: false,
            error: "no_ssh_endpoint",
            message:
              "This instance publishes no SSH port — it was most likely " +
              "launched non-interactive. Call again with method:'terminal'.",
          });
        }
        return jsonText({
          ok: true,
          ...ssh,
          requires:
            "A registered public key. If ssh refuses the connection, call " +
            "register_ssh_key with the contents of a .pub file.",
        });
      }

      try {
        const data = (await client.post("/api/terminal/ticket", {
          instance_id: job_id,
        })) as Record<string, unknown>;
        return jsonText({
          ok: true,
          method: "terminal",
          ticket: data?.ticket,
          expires_in_seconds: data?.expires_in,
          websocket_url: `${wsBase}/ws/terminal/${encodeURIComponent(job_id)}`,
          note:
            "Single-use and short-lived: this ticket is consumed by the first " +
            "connection and cannot be replayed. Ask for another if it expires.",
        });
      } catch (e) {
        return jsonText({ ok: false, error: formatApiError(e) });
      }
    },
  );
}
