<div align="center">

# Xcelsior

### GPU compute your agent can run end to end

**Launch it, connect to it, spend on it and tear it down — through scoped MCP tools.
Every launch runs from a plan a person approves, or under a spending policy they set.
Every host admission-gated before it takes work.**

[![License: BSL 1.1](https://img.shields.io/badge/License-BSL_1.1-blue.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![TypeScript SDK](https://img.shields.io/badge/SDK-TypeScript-3178C6.svg)](https://docs.xcelsior.ca)
[![Docs](https://img.shields.io/badge/docs-xcelsior.ca-0891b2.svg)](https://docs.xcelsior.ca)
[![npm version](https://img.shields.io/npm/v/@xcelsior-gpu/mcp)](https://www.npmjs.com/package/@xcelsior-gpu/mcp)

[Website](https://xcelsior.ca) · [API Docs](https://docs.xcelsior.ca) · [Blog](https://xcelsior.ca/blog) · [Pricing](https://xcelsior.ca/pricing)

</div>

---

## Architecture

```mermaid
graph TB
    subgraph clients["Clients"]
        dashboard["Dashboard · Next.js"]
        sdk["TypeScript SDK"]
        cli["CLI"]
    end

    subgraph platform["Xcelsior Platform"]
        api["FastAPI Gateway · public API + dashboard"]
        scheduler["Scheduler · Job matching & admission"]
        db[("PostgreSQL + Redis")]
        billing["Billing · metering · holds · payouts"]
        reputation["Reputation · 6-tier trust scoring"]
    end

    subgraph hosts["GPU Host Network"]
        mesh["Headscale Mesh · Private Overlay"]
        worker1["Worker Agent · RTX 4090"]
        worker2["Worker Agent · A100 80 GB"]
        worker3["Worker Agent · H100 80 GB"]
    end

    dashboard & sdk & cli -->|HTTPS| api
    api --> scheduler
    api --> db
    api --> billing
    api --> reputation
    scheduler -->|SSH over mesh| mesh
    mesh --- worker1 & worker2 & worker3
```

---

## Features

| | |
|---|---|
| **Global supply** | Capacity from independent hosts worldwide. Each GPU model is billed one published rate on any host; placement weighs availability, measured performance, and host reputation. |
| **Layered Security** | Version gating → least-privilege Docker → egress rules and mining detection → gVisor / Kata sandbox where the host supports it. |
| **Agent-Native Surface** | MCP tools with per-tool scopes — launch, connect, spend, snapshot, terminate. Every action previews first, and every launch carries a spending limit. |
| **Serverless Inference** | vLLM presets or custom Docker handlers behind autoscaling workers, with OpenAI-compatible routes; running workers bill GPU time by the second. |
| **Metered Billing** | Per-second metering against wallet holds that expire; Stripe, PayPal, and Wise payout rails; spending widened only through an approvable plan. |
| **Reputation Engine** | Multi-factor scoring with 7-day grace decay. New user → Bronze → Silver → Gold → Platinum → Diamond tiers, which weight placement. |
| **Private Mesh** | Headscale overlay network — GPU workers never exposed to the public internet. |
| **Admission Gating** | Hosts must pass version checks + GPU fingerprinting before receiving any work. |
| **Spot Instances** | Interruptible GPUs at published spot rates (no bidding). Capacity-based preemption when on-demand needs capacity. |

---

## Spot Instances

Spot workloads use **`pricing_mode: "spot"`** — not an auction. Customers accept the **published spot rate** at launch; the rate is **locked for billing** when the job is submitted. Preemption is **capacity-driven** (on-demand contention or host drain), not bid-based.

```bash
# Launch an interruptible spot instance
curl -X POST https://xcelsior.ca/instance \
  -H "Authorization: Bearer $XCELSIOR_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"name": "embed-batch", "vram_needed_gb": 8, "pricing_mode": "spot", "gpu_model": "RTX 4090"}'
```

| | On-Demand | Spot |
|---|-----------|------|
| Availability | Starts when a matching GPU is free | Best-effort; may queue |
| Price | Published catalog rate | Published spot rate, moves with supply and demand, never above on-demand |
| Preemption | No | Yes — when higher-priority work needs GPUs |
| Billing | Per second at the on-demand rate | Per second at `spot_rate_cad`, locked at submission |

**Provider controls:** `spot_enabled`, `spot_gpu_slots`, `spot_min_cents` per host. **Kill switch:** `XCELSIOR_SPOT_ENABLED=false` disables new spot launches (503). The on-call runbook and the staging/production rollout plan are internal and not in this repository.

> **Breaking change:** `max_bid` and spot bidding are removed. Use `pricing_mode=spot` instead. See [CHANGELOG.md](CHANGELOG.md).

---

## Quick Start

```bash
git clone https://github.com/aabiro/xcelsior.git && cd xcelsior
uv sync && cp .env.example .env

# API on :9500 and the Next.js app on :3000 (sets PYTHONPATH from pyproject.toml)
./run-dev.sh

# Worker and CLI (separate terminal), on the module path run-dev.sh sets
export PYTHONPATH=archive:billing:workers:auth:hosts:privacy:api:core:.
XCELSIOR_HOST_ID=my-gpu XCELSIOR_SCHEDULER_URL=http://localhost:9500 uv run python workers/worker_agent.py

# Submit a job
uv run python core/cli.py run --model my-model --vram 8
```

> **Dashboard** → `http://localhost:3000/dashboard`
> **Health** → `http://localhost:9500/healthz`
> **Worker Auth** → hosted/prod workers can use either `XCELSIOR_API_TOKEN` or `XCELSIOR_OAUTH_CLIENT_ID` + `XCELSIOR_OAUTH_CLIENT_SECRET`. If both are set, the worker prefers OAuth.

---

## Host Admission Flow

```mermaid
sequenceDiagram
    participant H as GPU Host
    participant A as API Gateway
    participant S as Security Engine

    H->>A: PUT /host (gpu_model, vram, province)
    A-->>H: status = pending, admitted = false

    H->>A: POST /agent/versions (driver, runc, ctk, docker)
    A->>S: admit_node()
    S->>S: check_node_versions()
    S->>S: recommend_runtime()
    S-->>A: admitted = true | rejection reasons

    alt Admitted
        A-->>H: status = active → enters allocation pool
        loop Every 10s
            H->>A: POST /agent/telemetry
        end
    else Rejected
        A-->>H: status = pending, reasons logged
    end
```

**Minimum versions** — runc ≥ 1.1.12 · nvidia-ctk ≥ 1.17.8 · Docker ≥ 24.0 · Driver ≥ 550 (`MINIMUM_VERSIONS` in `auth/security.py`)

---

## Project Structure

```
api/api.py               FastAPI gateway (public API, SSE)
api/routes/              API route handlers (agent, instances, billing, admin, etc.)
api/frontend/            Next.js 16 website + dashboard (xcelsior.ca), English and French
api/mcp/                 Hosted MCP server (mcp.xcelsior.ca)
api/mcp-cli/             @xcelsior-gpu/mcp: stdio MCP package and browser sign-in
api/wizard/              Onboarding wizard: rent, provide, or SDK setup (TypeScript)
api/fern/                Public OpenAPI and API documentation (docs.xcelsior.ca)
api/scripts/             Deployment, install, and bootstrap scripts
workers/scheduler.py     Job queue, host allocation, spot pricing
workers/worker_agent.py  Pull-based GPU agent, telemetry, Docker execution
control_plane/           Placement, reservations, leases, billing snapshots, preemption
auth/security.py         Version gating, least-privilege containers, egress rules, gVisor/Kata
billing/                 Metering, wallet holds, tax, payouts (Stripe Connect, PayPal, Wise)
core/events.py           Event-sourced job state machine, auditable history
core/reputation.py       Multi-factor scoring, New user → Diamond tiers
privacy/                 Data retention, consent, export and erasure
hosts/verification.py    GPU verification checks and re-verification
core/artifacts.py        Presigned-URL artifact storage (B2/R2)
core/cli.py              CLI for jobs, hosts, billing, marketplace
core/ai_assistant.py     Xcel AI: the in-app tool-calling assistant
tests/                   Backend tests (pytest); frontend tests run with vitest
```

---

## Deployment

Counts and versions the product quotes in more than one place (the MCP tool
count, the wizard release, package versions) each come from the one file that
decides them; [`core/release_facts.py`](core/release_facts.py) names each. After
changing one, run `python3 api/scripts/generate_release_facts.py` to rewrite the
copies that cannot read it at run time (the frontend's
`src/lib/release-facts.json`, the registry's `api/mcp/server.json`);
`tests/test_release_facts.py` fails until you do.

### Docker Compose (production)

```bash
docker compose up --build -d    # API + Frontend + Scheduler
curl https://xcelsior.ca/healthz
```

### Systemd (alternative)

```bash
sudo cp xcelsior-*.service /etc/systemd/system/
sudo systemctl daemon-reload && sudo systemctl enable --now xcelsior-api xcelsior-health
```

See `.env.example` for every configuration variable.

---

## Testing

```bash
# Backend
./run-tests.sh quick                    # fast unit tests
./run-tests.sh                          # full suite

# Frontend
cd api/frontend && npm test             # vitest

# Linting
.venv/bin/ruff check . && .venv/bin/black --check <files you changed>
```

Hosted GitHub Actions runs `ci.yml` on every pull request and push to `main`,
but it reports after the push, so run the gates yourself before calling a change
done; [AGENTS.md](AGENTS.md) ("Before you say it works") lists every one.

---

## Contributing

1. Fork the repo
2. Create a feature branch (`git checkout -b feat/my-feature`)
3. Run the test suite — all tests must pass
4. Submit a PR with a clear description

See [docs.xcelsior.ca](https://docs.xcelsior.ca) for full API reference and integration guides.

- **Asking for a feature:** see [ROADMAP.md](ROADMAP.md).
- **Reporting a security problem:** see [SECURITY.md](SECURITY.md). Never in a public issue.
- **Working with an AI agent in this repo:** it reads [AGENTS.md](AGENTS.md).

---

## License

Xcelsior is licensed under the **Business Source License 1.1 (BSL 1.1)** by **Xcelsior Compute Inc.** — see [LICENSE](LICENSE) for the full terms.

- **Allowed in production:** Running Xcelsior host agents, workers, CLI tools, SDKs, and MCP clients to supply compute capacity to or consume capacity from the Xcelsior platform (`xcelsior.ca`), as well as internal development, testing, benchmarking, and evaluation. Using Xcelsior's hosted services requires no license under this repository.
- **Commercial license required:** Operating or offering a competing compute marketplace, brokerage, or hosted multi-tenant GPU platform using this codebase.
- **Open-source conversion:** On **November 11, 2030** (four years from the license switch), each version automatically converts to the **Apache License 2.0**.
- **The benchmark is Apache-2.0 now:** [`workers/xcelsior_bench.py`](workers/xcelsior_bench.py), the benchmark behind every listing, is under the **Apache License 2.0** (see its header), so anyone can run, audit, change and redistribute it and check a listing's numbers.
- **Pre-switch releases:** Commits and releases published prior to November 11, 2026 remain under the MIT License at those historical revisions.

---

<div align="center">

[![mcptry](https://mcptry.com/badge/io.github.aabiro/xcelsior)](https://mcptry.com/servers/io.github.aabiro/xcelsior)
[![Xcelsior Compute MCP on mcprush](https://mcprush.com/badge/xcelsior-compute-mcp/score.svg)](https://mcprush.com/to/xcelsior-compute-mcp?ref=badge)
[![M8ven Verified](https://m8ven.ai/badge/mcp/aabiro-xcelsior-012k18?variant=verified)](https://m8ven.ai/mcp/aabiro-xcelsior-012k18?s=readme)

**BSL 1.1 License** · [LICENSE](LICENSE)

Built with 🍁 in Canada — **Ever upward.**

[xcelsior.ca](https://xcelsior.ca)

</div>
