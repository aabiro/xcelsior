# Xcelsior GPU Cloud

<img src="https://mcp.xcelsior.ca/icon.png" alt="Xcelsior logo" width="72" height="72">

Find GPU capacity, launch and monitor instances, and run serverless inference
from your MCP client. Review the launch plan before provisioning and get the
SSH command when an interactive instance is ready.

## Connect

Add `https://mcp.xcelsior.ca/mcp` as a Streamable HTTP server. Sign in to
Xcelsior and review the requested permissions in the OAuth consent screen.

### VS Code

[Install in VS Code](https://vscode.dev/redirect/mcp/install?name=xcelsior&config=%7B%22type%22%3A%22http%22%2C%22url%22%3A%22https%3A%2F%2Fmcp.xcelsior.ca%2Fmcp%22%7D)
and follow the sign-in prompt when the server starts. You can also run
**MCP: Add Server**, select **HTTP**, and enter the server URL, or add this
configuration to `.vscode/mcp.json` in your workspace.

```json
{
  "servers": {
    "xcelsior": {
      "type": "http",
      "url": "https://mcp.xcelsior.ca/mcp"
    }
  }
}
```

### Claude

[Connect to Claude](https://claude.ai/customize/connectors?modal=add-custom-connector&connectorName=Xcelsior%20GPU%20Cloud&connectorUrl=https%3A%2F%2Fmcp.xcelsior.ca%2Fmcp)
- the connector name ("Xcelsior GPU Cloud") and the server URL are
prefilled. A custom connector shows the name it was added with, so keep
that name rather than shortening it.

### Try it

> Show available GPUs and compare their VRAM and hourly rates.

When you're ready to provision, ask your agent to prepare a launch plan for the
GPU, image, and runtime you need. Review the hardware and spending limit before
approving. For an interactive instance, ask your agent to watch for readiness
and return the SSH command.

### Launch passphrase

In **Settings → AI Agents → Launch passphrase**, a billing administrator can
protect that workspace's agent launches. Choose a passphrase once and keep
it safe. Changing it or turning protection off requires the current one.

When an agent prepares an instance, training job, budgeted launch or image
sweep, review the hardware and spending limit on Xcelsior. Enter the saved
passphrase and select **Unlock and start**. Xcelsior submits that exact plan
immediately, even if you close the chat. The agent can follow the resulting
job or sweep with `get_mcp_action_status`. You never need to type “I approved.”

- If your client offers a private Xcelsior window, use it. ChatGPT can show
  the plan in its sign-in window. Never send the passphrase to the agent.
- If the client offers **Wait here** or **Pause**, open the notification on
  Xcelsior. The choice controls only whether the agent waits. Clients without
  prompts can show the plan link.
- **Decline** on Xcelsior cancels that plan. Closing the prompt leaves it
  pending until it expires. Opening a page or checking status cannot spend.

A standing allowance cannot skip protection. A changed rate, replaced image,
expired quote or new rental needs a new plan. Automatic replacement rentals
are unavailable with protection enabled. Pipeline stages cannot run yet, so
a protected pipeline preview does not request a passphrase.

[Xcelsior MCP overview](https://xcelsior.ca/mcp)

### OAuth discovery

1. The client calls `/mcp` with no credentials and gets `401` plus
   `WWW-Authenticate: Bearer realm="xcelsior", resource_metadata="…"`.
2. It fetches `/.well-known/oauth-protected-resource`, which names the
   authorization server and the exact resource identifier.
3. It identifies itself through a Client ID Metadata Document, dynamic
   registration at `/oauth/register`, or the pre-provisioned public client
   `xcelsior-connector`.
4. You sign in and approve the requested scopes on Xcelsior's consent screen.
   Approval is specific to the client, scope set, and resource. Manage it in
   **Settings → AI Agents**.
5. The client exchanges the code with S256 PKCE at `/oauth/token` for an
   access token bound to `https://mcp.xcelsior.ca/mcp` and a refresh token.

### Server card

The server's public metadata - title, description, icon, endpoint - is
served pre-auth as an MCP Server Card, for the clients and directories
that render the server before sign-in:

- Server card: https://mcp.xcelsior.ca/mcp/server-card (the same document
  is served at `/.well-known/mcp/server-card.json`)
- Domain catalog: https://mcp.xcelsior.ca/.well-known/ai-catalog.json

### Automation path — `client_credentials`

For CI, scripts, and headless agents where no human is present to consent.
Create a machine client in **Dashboard → Settings → Connect AI Agents**, then:

```bash
curl -s -X POST https://xcelsior.ca/oauth/token \
  -H 'Content-Type: application/x-www-form-urlencoded' \
  -d 'grant_type=client_credentials' \
  -d 'resource=https://mcp.xcelsior.ca/mcp' \
  -d "client_id=$MCP_CLIENT_ID" -d "client_secret=$MCP_CLIENT_SECRET"
```

```json
{
  "mcpServers": {
    "xcelsior": {
      "url": "https://mcp.xcelsior.ca/mcp",
      "headers": { "Authorization": "Bearer YOUR_ACCESS_TOKEN" }
    }
  }
}
```

`client_credentials` is fully supported and is not going away — it is simply
not the front door for a person connecting an assistant.

### Resource identifier

`https://mcp.xcelsior.ca/mcp` — the exact URL a user pastes, path included.
Protected-resource metadata, the `resource` parameter on authorization and
token requests, and the `aud` claim all carry that one value. Tokens issued
before the migration carry the bare origin `https://mcp.xcelsior.ca`; they were
accepted until **2026-11-30** and are now rejected like any other
wrong-audience token.

## Trust surfaces

One codebase, one image, two exposed surfaces (`XCELSIOR_MCP_TOOL_PROFILE`):

| Profile | Where | Tools |
|---|---|---|
| `customer` (default) | `https://mcp.xcelsior.ca/mcp`, submitted to directories | Tenant workflows only |
| `operator` | Separate unlisted host | Adds platform-global host and control-plane tools |

Operator tools are not registered at all under the customer profile, so they
cannot appear in `tools/list` and cannot be called by name. A token without
operator scopes never enumerates them even on the operator host.

## Environment

| Variable | Default | Description |
|----------|---------|-------------|
| `XCELSIOR_MCP_API_URL` | `http://127.0.0.1:8000` | Upstream FastAPI base URL |
| `XCELSIOR_MCP_RESOURCE_AUDIENCE` | `https://mcp.xcelsior.ca/mcp` | Canonical RFC 8707 token audience |
| `XCELSIOR_MCP_LEGACY_RESOURCE_AUDIENCE` | origin of the above | Pre-migration audience, accepted until sunset |
| `XCELSIOR_MCP_LEGACY_AUDIENCE_SUNSET` | `2026-11-30T00:00:00Z` | When the legacy audience stops being accepted |
| `XCELSIOR_MCP_RESOURCE_METADATA_URL` | derived | What the 401 challenge points at |
| `XCELSIOR_MCP_TOOL_PROFILE` | `customer` | `customer` or `operator` |
| `XCELSIOR_MCP_COMPANY_KNOWLEDGE` | `0` | Register ChatGPT company-knowledge `search`/`fetch` |
| `XCELSIOR_MCP_POSTHOG_PROJECT_API_KEY` | browser project key, then disabled | PostHog `phc_` project key for MCP analytics |
| `XCELSIOR_MCP_POSTHOG_HOST` | browser host or `https://us.i.posthog.com` | PostHog ingestion host |
| `XCELSIOR_DOCS_URL` | `https://docs.xcelsior.ca` | Documentation corpus for company knowledge |
| `MCP_HOST` | `0.0.0.0` | Bind address |
| `MCP_PORT` | `8770` | Listen port |
| `MCP_PATH` | `/mcp` | HTTP path |
| `MCP_RATE_LIMIT_PER_MIN` | `60` | Per-token tool call budget |

## MCP analytics

`@posthog/mcp` is pinned to `0.11.4` because its pre-1.0 API may change. When a
PostHog project key is configured, the server instruments both hosted HTTP and
STDIO MCP traffic and emits the standard `$mcp_*` lifecycle/tool events. The
authenticated Xcelsior `user_id` is used as `distinct_id` (with OAuth subject
and tenant id as machine-principal fallbacks), so calls remain grouped across
the hosted service's stateless per-request server instances.

Analytics is metadata-only: Xcelsior removes tool arguments, tool results, and
exception messages before send, disables GeoIP and exception fan-out, and does
not inject PostHog's `context` or `conversation_id` arguments into the reviewed
tool schemas. The Streamable HTTP transport uses JSON responses so the SDK can
carry its signed `Mcp-Session-Id` token across replicas. The shared
`posthog-node` client is flushed during graceful shutdown.

Authenticated `GET /mcp` returns 405: this stateless service sends RPC results
through POST responses and has no standalone notification stream. This avoids
opening idle SSE connections that clients report as disconnected on a deploy
or proxy timeout. Unauthenticated GET still returns the OAuth challenge.

If MCP analytics identifies users, production must also set
`XCELSIOR_POSTHOG_PERSONAL_API_KEY` and `XCELSIOR_POSTHOG_PROJECT_ID` for the
privacy-deletion worker. Startup validation rejects identification without
those deletion credentials.

## Tools (v2)

- **Discovery:** `list_available_gpus`, `get_pricing_reference`, `search_marketplace`, `get_host_evidence`
- **Compute:** `list_instances`, `get_instance`, `get_instance_logs`, `create_instance`, `open_instance_access`, `stop_instance`, `cancel_instance`, `terminate_instance`, `get_instance_budget`, `extend_instance_budget`, `get_instance_receipt`, `revoke_launch_plan`
- **Images:** `create_instance_snapshot`, `list_user_images`, `delete_user_image`, `create_image_sweep`, `get_image_sweep`
- **Storage:** `list_volumes`, `get_volume`, `create_volume`, `attach_volume`, `detach_volume`, `delete_volume`, `snapshot_volume`, `list_volume_snapshots`, `restore_volume_snapshot`, `promote_artifact_to_volume`, `get_promotion_status`, `get_artifact_expiry`
- **SSH keys:** `list_ssh_keys`, `register_ssh_key`, `delete_ssh_key`
- **Billing:** `get_wallet_balance`, `get_wallet_history`, `get_spend_envelope`, `estimate_job_cost`, `list_invoices`, `list_payment_methods`, `list_funding_options`, `list_pending_verifications`, `top_up_wallet`, `get_auto_topup`, `configure_auto_topup`
- **Guardrails:** `should_i_run_this` (estimate + wallet + optional `max_hourly_cad`), `should_i_run_pel_job` (serverless)
- **Workflows:** `run_training_job`, `schedule_under_budget`, `run_pipeline`, `get_pipeline_status`
- **Serverless:** `list_serverless_endpoints`, `get_serverless_endpoint`, `get_serverless_endpoint_health`, `create_serverless_endpoint`, `delete_serverless_endpoint`, `run_serverless_job`, `get_serverless_job_status`, `list_serverless_endpoint_jobs`, `cancel_serverless_job`
- **Monitoring:** `watch_instance` (poll status + telemetry + logs), `get_event_history`
- **Diagnostics:** `explain_instance_placement`, `simulate_instance_placement`, `evaluate_placement_preference`,
  `get_instance_timeline`, `get_active_lease`, `get_mcp_action_status`
- **Operations (tenant):** `retry_instance`, `reconcile_instance`
- **Reputation:** `get_my_reputation`, `get_reputation_breakdown`, `get_reputation_history`, `get_reputation_journey`, `get_reputation_leaderboard`, `get_trust_tiers`
- **Providers:** `list_providers`, `register_provider`, `get_provider_account`, `get_provider_earnings`, `get_paypal_status`, `get_wise_status`
- **Permissions:** `get_permissions`, `request_permission`

The published list, with each tool's scopes and annotations, is
[`tool-surface.json`](tool-surface.json).

`list_available_gpus` keeps rentable GPUs in `gpus` and also returns `capacity`
(online/ready hosts and total/free/allocated/held/unavailable GPU counts), an
`inventory` breakdown by model and region, and `observed_at`. An empty `gpus`
array can mean all online GPUs are allocated. Use `list_instances` with
`status: "running"` for the caller's workloads. Public inventory never includes
another tenant's job IDs, device UUIDs, or private host addresses.

Operator profile only: `get_scheduler_health`, `get_host_capacity`,
`list_reconciliation_findings`, `drain_host`, `undrain_host`,
`evict_host_workloads`, `retry_agent_command`.

**Company knowledge (optional, off by default):** `search` and `fetch`, with
OpenAI's exact schemas, over the documentation site, `llms.txt`, the pricing
table, and live marketplace listings. Every result carries an absolute,
human-openable URL and an internal id. Enable with
`XCELSIOR_MCP_COMPANY_KNOWLEDGE=1`; it is deliberately not on for the base
directory submission.

**Resources:** `xcelsior://docs/llms`, `xcelsior://pricing/reference`
**Prompts:** `diagnose-queued-instance`, `cheapest-gpu-now`, `fine-tune`, `serverless-inference`

`create_instance` and `create_serverless_endpoint` always create a
server-bound action plan first. `confirm:true` expresses intent but never
replaces approval; execute with the returned `plan_id` after standing-policy
or human approval. A confirmed call without a plan safely prepares a plan and
returns `approval_required`. Host draining never evicts workloads; eviction has
its own scope and action plan.

Every `create_instance` preview needs `max_minutes` or `max_spend_cad`. The
server binds that spending limit into the plan and stops the instance before it
is reached; `extend_instance_budget` raises it through another approved plan.

## Stdio package (v2)

```bash
npx @xcelsior-gpu/mcp
```

Requires `XCELSIOR_ACCESS_TOKEN`. See `mcp-cli/README.md`.

## Local development

The server requires Node.js `^20.20.0` or `>=22.22.0`.

```bash
cd api/mcp
npm ci
XCELSIOR_MCP_API_URL=http://127.0.0.1:8000 npm run dev
```

The local server listens on `http://localhost:8770/mcp`. Check `/health` for
liveness and `/readyz` for readiness.

### Compare source declarations with production

```bash
npx tsx scripts/check-live-surface.ts /path/to/private/token-file
```

The file contains a bearer token or an agent-key JSON response. The checker
compares tool names, annotations, and whether each tool declares an output
schema with the customer registry in this checkout. It reads the tool list
without invoking the tools.

## Production deploy

Production promotion is blue/green across ports 8770/8771. Deployment runs
readiness, bearer-authenticated protocol initialize, and tools/list against the
standby before switching Nginx; a failure leaves the previous MCP serving.

## Staging smoke

```bash
MCP_CLIENT_ID=... MCP_CLIENT_SECRET=... python3 scripts/mcp_smoke.py
```

## Test with MCP Inspector

```bash
npx @modelcontextprotocol/inspector@latest
```

Point at `http://localhost:8770/mcp` with your MCP-audience Bearer token.
