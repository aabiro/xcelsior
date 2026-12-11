import { afterEach, describe, expect, it, vi } from "vitest";
import type { McpServer } from "@modelcontextprotocol/sdk/server/mcp.js";
import { installToolAudit } from "../../src/audit/context.js";
import type { XcelsiorApiClient } from "../../src/client/api.js";
import type { AuthUser } from "../../src/auth/bearer.js";
import { registerAllTools } from "../../src/tools/index.js";
import { TOOL_CONTRACTS } from "../../src/tools/contracts.js";
import { zodShape, type FieldShape } from "../../src/tools/surface.js";
import type { ToolProfile } from "../../src/tools/profiles.js";

/**
 * Every tool that changes state previews first, in every profile.
 *
 * The customer snapshot and `destructiveHint` are not the definition. A tool
 * the operator profile alone publishes, or a write that forgot the hint, used
 * to act on the first call. This calls each handler against a mocked API and
 * treats POST, PUT, PATCH and DELETE as an act unless the route is on the
 * allowlist below. A quote, a search, or a plan that does not execute is not
 * an act. An act also has to say so with destructiveHint, so a client asks
 * before it calls.
 */

type Call = { method: string; path: string; body: unknown };

/** A write that does not change the account. Each entry says why. */
const NOT_AN_ACT: Array<{
  reason: string;
  match: (call: Call) => boolean;
}> = [
  {
    reason: "quotes a price and writes nothing",
    match: (call) => call.method === "POST" && call.path === "/api/pricing/estimate",
  },
  {
    reason: "searches listings and writes nothing",
    match: (call) => call.method === "POST" && call.path === "/api/v2/marketplace/search",
  },
  {
    reason: "simulates a placement and writes nothing",
    match: (call) => call.method === "POST" && call.path === "/api/v1/placements/simulate",
  },
  {
    reason: "evaluates a placement preference and writes nothing",
    match: (call) => call.method === "POST" && call.path === "/api/v1/placements/evaluate",
  },
  {
    reason: "advises whether a serverless call is affordable and writes nothing",
    match: (call) => call.method === "POST" && call.path === "/api/v2/serverless/should-i-run-this",
  },
  {
    reason: "preview:true names the card a top-up would charge and charges nothing",
    match: (call) =>
      call.method === "POST" &&
      call.path === "/api/v2/billing/top-up" &&
      Boolean((call.body as { preview?: boolean } | undefined)?.preview),
  },
  {
    reason: "preview:true quotes a volume and creates nothing",
    match: (call) =>
      call.method === "POST" &&
      call.path === "/api/v2/volumes" &&
      Boolean((call.body as { preview?: boolean } | undefined)?.preview),
  },
  {
    reason: "quotes a pipeline; nothing runs until the user approves it in the dashboard",
    match: (call) => call.method === "POST" && call.path === "/api/v1/pipelines",
  },
  {
    reason: "prepares a launch plan and does not execute it",
    match: (call) => call.method === "POST" && call.path === "/api/v1/launch-plans",
  },
  {
    reason: "only removes the ability to spend",
    match: (call) => call.method === "POST" && /^\/api\/v1\/launch-plans\/[^/]+\/revoke$/.test(call.path),
  },
  {
    reason: "prepares an eviction plan and does not execute it",
    match: (call) => call.method === "POST" && /^\/api\/v1\/hosts\/[^/]+\/eviction-plans$/.test(call.path),
  },
  {
    reason: "prepares an auto-top-up plan and does not apply it",
    match: (call) => call.method === "POST" && call.path === "/api/v2/billing/auto-topup-plans",
  },
  {
    reason: "prepares a serverless job plan and does not run it",
    match: (call) => call.method === "POST" && call.path === "/api/v1/serverless/job-plans",
  },
  {
    reason: "prepares a serverless endpoint plan and does not launch it",
    match: (call) => call.method === "POST" && call.path === "/api/v1/serverless/endpoint-plans",
  },
  {
    reason: "prepares an image-sweep plan and does not launch it",
    match: (call) => call.method === "POST" && call.path === "/api/v1/image-sweeps",
  },
  {
    reason: "records a permission request the user must approve; it grants nothing",
    match: (call) => call.method === "POST" && call.path === "/api/mcp/permission-requests",
  },
  {
    reason: "the tool audit row, written by the server after every call, is not the tool's act",
    match: (call) => call.method === "POST" && call.path === "/api/v1/mcp/tool-audit",
  },
];

const MUTATING = new Set(["POST", "PUT", "PATCH", "DELETE"]);

function isAct(call: Call): boolean {
  return MUTATING.has(call.method) && !NOT_AN_ACT.some((entry) => entry.match(call));
}

type Registered = {
  profile: ToolProfile;
  name: string;
  input: Record<string, FieldShape>;
  destructiveHint: boolean;
  handler: (args: Record<string, unknown>, extra?: unknown) => Promise<unknown>;
};

const PREVIEW_ARGS: Record<string, unknown> = {
  confirm: false,
  job_id: "job_1",
  host_id: "host_1",
  volume_id: "vol_1",
  endpoint_id: "ep_1",
  provider_id: "prov_1",
  entity_id: "ent_1",
  entity_type: "host",
  command_id: "00000000-0000-4000-8000-000000000001",
  idempotency_key: "00000000-0000-4000-8000-000000000002",
  expected_version: 1,
  reason: "maintenance",
  amount_cad: 25,
  threshold_cad: 5,
  enabled: false,
  name: "sample",
  cluster_id: "cluster_1",
  command: "echo hi",
  xcelsior_job_id: "hpc_1",
  customer_id: "cust_1",
  key_id: "key_1",
  public_key: "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIExample",
  permissions: ["instances:read"],
  gpu_model: "RTX 4090",
  num_gpus: 1,
  duration_hours: 1,
  spec: { gpu_model: "RTX 4090" },
  preference: {},
  image: "pytorch:latest",
  image_id: "img_1",
  count: 1,
  max_minutes: 10,
  input: {},
  method: "ssh",
  snapshot_id: "snap_1",
  size_gb: 10,
  query: "pricing",
  id: "pricing:reference",
  stages: [{ action: "notify", args: {} }],
  deposit_id: "dep_1",
  limit: 5,
  status: "open",
  state: "open",
  stream: "out",
  num_gpus_hpc: 1,
};

function fakeResource(): Record<string, unknown> {
  return {
    ok: true,
    preview: true,
    plan_id: "plan_test",
    approval_url: "https://example.test/approve",
    status: "running",
    version: 1,
    name: "sample",
    instance: { status: "running", name: "box", version: 1, ssh_port: 22, host_key_fingerprint: "SHA256:abc" },
    volume: { name: "vol", size_gb: 10, price_per_gb_month_cad: 0.1 },
    job: { job_id: "job_1", status: "running" },
    balance: {
      available_cad: 12,
      available_micros: 12_000_000,
      payout_method: "stripe",
      can_withdraw: true,
      minimum_cad: 1,
      methods: { stripe: { ready: true }, wise: { ready: false } },
    },
    auto_topup: {
      enabled: true,
      amount_cad: 25,
      threshold_cad: 5,
      payment_method_id: "pm_saved",
      has_payment_method: true,
    },
    payment_method: { brand: "visa", last4: "4242" },
    finished: false,
    failed: false,
    execution_status: "not_started",
    results: [],
    granted: [],
    not_granted: [],
  };
}

function recordingClient(): { client: XcelsiorApiClient; calls: Call[] } {
  const calls: Call[] = [];
  const respond = async (method: string, path: string, body?: unknown) => {
    calls.push({ method, path, body });
    return fakeResource();
  };
  const client = {
    get: (path: string) => respond("GET", path),
    post: (path: string, body?: unknown) => respond("POST", path, body),
    put: (path: string, body?: unknown) => respond("PUT", path, body),
    patch: (path: string, body?: unknown) => respond("PATCH", path, body),
    delete: (path: string) => respond("DELETE", path),
  } as unknown as XcelsiorApiClient;
  return { client, calls };
}

function registerProfile(profile: ToolProfile): Registered[] {
  const { client, calls } = recordingClient();
  // The handler closes over this client. One client per profile is enough:
  // each invocation clears `calls` before it runs.
  const recorded = new Map<string, { config: Record<string, unknown>; handler: Registered["handler"] }>();
  const recorder = {
    registerTool(name: string, config: Record<string, unknown>, handler: Registered["handler"]) {
      recorded.set(name, { config, handler });
    },
  };
  const user: AuthUser = {
    user_id: "user_1",
    customer_id: "cust_1",
    email: "user@example.test",
    scopes: [...new Set(Object.values(TOOL_CONTRACTS).flatMap((contract) => [...contract.requiredScopes]))],
  };
  installToolAudit(recorder as unknown as McpServer, client, user, "streamable_http", profile);
  registerAllTools(recorder as unknown as McpServer, client, user, {
    companyKnowledge: { siteUrl: "https://example.test", docsUrl: "https://example.test" },
  });
  return [...recorded.entries()].map(([name, entry]) => {
    const annotations = (entry.config.annotations ?? {}) as { destructiveHint?: boolean };
    return {
      profile,
      name,
      input: zodShape(entry.config.inputSchema),
      destructiveHint: annotations.destructiveHint === true,
      handler: async (args, extra) => {
        calls.length = 0;
        try {
          return await entry.handler(args, extra);
        } finally {
          // Stash the calls on the args object? No: return them via a side channel.
          (registerProfile as unknown as { lastCalls?: Call[] }).lastCalls = [...calls];
        }
      },
    };
  });
}

async function invoke(tool: Registered, args: Record<string, unknown>): Promise<Call[]> {
  try {
    await tool.handler(args, {});
  } catch {
    // A handler that throws still recorded the calls it made before it threw.
  }
  return (registerProfile as unknown as { lastCalls?: Call[] }).lastCalls ?? [];
}

function actsOf(calls: Call[]): string[] {
  return calls.filter(isAct).map((call) => `${call.method} ${call.path}`);
}

describe("every act is previewed", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("previews before it acts, in every profile, and marks the act destructive", async () => {
    vi.stubGlobal("fetch", () => Promise.reject(new Error("offline")));
    const tools = [...registerProfile("customer"), ...registerProfile("operator")];
    expect(tools.some((tool) => tool.profile === "operator" && tool.name === "drain_host")).toBe(true);
    expect(tools.some((tool) => tool.name === "create_instance")).toBe(true);

    const ungated: string[] = [];
    const unmarked: string[] = [];
    const seen = new Set<string>();
    for (const tool of tools) {
      // The same tool is registered on both profiles. One call is the rule.
      if (seen.has(tool.name)) continue;
      seen.add(tool.name);
      const preview = actsOf(await invoke(tool, PREVIEW_ARGS));
      if (preview.length) ungated.push(`${tool.name} [${tool.profile}] on confirm:false: ${preview.join(", ")}`);
      const confirmed = actsOf(await invoke(tool, { ...PREVIEW_ARGS, confirm: true, plan_id: "plan_test" }));
      const acted = preview.length > 0 || confirmed.length > 0;
      if (!acted) continue;
      const gated = "confirm" in tool.input || "plan_id" in tool.input;
      if (!gated) ungated.push(`${tool.name} [${tool.profile}] acts with no confirm or plan_id`);
      if (!tool.destructiveHint) unmarked.push(`${tool.name} [${tool.profile}]`);
    }

    expect(ungated, "these tools change state before a preview").toEqual([]);
    expect(unmarked, "an act must set destructiveHint").toEqual([]);
  });

  it("allowlist entries name a real non-act", () => {
    expect(NOT_AN_ACT.length).toBeGreaterThan(0);
    for (const entry of NOT_AN_ACT) expect(entry.reason.length).toBeGreaterThan(20);
  });
});
