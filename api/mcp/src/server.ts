import { McpServer } from "@modelcontextprotocol/sdk/server/mcp.js";
import type { XcelsiorApiClient } from "./client/api.js";
import type { AuthUser } from "./auth/bearer.js";
import { registerAllTools, type ToolRegistrationOptions } from "./tools/index.js";
import { registerResources } from "./resources/index.js";
import { registerPlaybooks } from "./prompts/playbooks.js";
import { installToolAudit } from "./audit/context.js";
import type { ToolProfile } from "./tools/profiles.js";
import type { Icon } from "@modelcontextprotocol/sdk/types.js";
import { PACKAGE_VERSION } from "./version.js";

// Everything a client can show about the server before a tool is called.
// VS Code builds its tool prefix from `title` (else `name`), lowercased, unsafe
// runs to "_", cut to 13 characters: "Xcelsior MCP" -> "mcp_xcelsior_mcp_…".
// The longer display name lives in server.json for the registry listing.
const SERVER_INFO = {
  name: "xcelsior-mcp",
  title: "Xcelsior MCP",
  description: "Rent GPUs by the second and run serverless inference on the Xcelsior marketplace.",
  version: PACKAGE_VERSION,
  websiteUrl: "https://xcelsior.ca/mcp",
};

export function createMcpServer(
  client: XcelsiorApiClient,
  user?: AuthUser,
  transport: "streamable_http" | "stdio" = "streamable_http",
  profile: ToolProfile = "customer",
  options: ToolRegistrationOptions = {},
  icons: Icon[] = [],
): McpServer {
  const server = new McpServer({ ...SERVER_INFO, ...(icons.length ? { icons } : {}) }, {
    capabilities: {
      tools: {},
      resources: {},
      prompts: {},
    },
    instructions: [
      "You are connected to Xcelsior — a GPU compute marketplace with transparent pricing and infrastructure for teams worldwide. Xcelsior sets one published rate per GPU model, the same on any host.",
      "Two ways to run work: rent an on-demand GPU instance billed by the second at that rate, or call a serverless inference endpoint, whose running workers bill GPU time by the second (preset chat, embedding and rerank endpoints bill the higher of that and their per-token price).",
      "The rate is locked for the run when it starts. Once a run starts, no host and no other customer can take its GPU away; it ends when the user stops it, when it reaches its max_minutes or max_spend_cad limit, when the wallet balance runs out, or if its host machine fails.",
      "Always discover before launching: list_available_gpus and search_marketplace return live rates and availability.",
      "Prefer serverless for bursty inference. Endpoints can scale to zero workers, and model-cache storage is billed separately while the volume exists.",
      "Rates are quoted and settled in CAD; call get_pricing_reference for the live table rather than assuming a price.",
      "Check spend before committing: should_i_run_this, or estimate_job_cost + get_wallet_balance.",
      "Every launch needs max_minutes or max_spend_cad, and the instance stops itself at that limit; tell the user the limit, about how long it lasts, and when the approval expires.",
      "When unlock_required is true, follow next_step. Only Xcelsior verifies the saved passphrase and submits that exact plan. Never ask for it in chat or repeat the prompt. Continue from the recorded status.",
      "Destructive tools require confirm:true — call with confirm:false first for a preview.",
      "When you first connect, call get_permissions and tell the user in one plain sentence what this connection can do; give them the link to change it only if they ask, or if a task needs a permission it lacks.",
      "If a tool answers insufficient_scope, say which permission is missing and offer request_permission, which returns an approval link only the user can approve; never work around a refusal with another tool.",
    ].join(" "),
  });
  installToolAudit(server, client, user, transport, profile);
  registerAllTools(server, client, user, options);
  registerResources(server, client);
  registerPlaybooks(server);
  return server;
}
