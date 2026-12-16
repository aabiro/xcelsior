# Instance lifecycle (stop / start)

User-facing **pause** and **resume** HTTP routes were removed. Use **stop** and **start** instead (RunPod-style semantics).

## User API

| Action | Method | Route | Notes |
|--------|--------|-------|-------|
| Stop | `POST` | `/instances/{job_id}/stop` | Preserves container/volumes; storage billing may continue |
| Start | `POST` | `/instances/{job_id}/start` | Requires wallet balance; resumes compute billing |
| Cancel | `POST` | `/instances/{job_id}/cancel` | Terminates job |

Auth: session cookie or Bearer token; caller must own the job (or platform admin).

## Billing / low balance

When the wallet is empty or suspended, billing calls `stop_instance`, which enqueues the worker command `pause_container` (`docker stop` only — container is kept for `docker start`). This is an **internal** worker primitive, not a public API.

Legacy statuses such as `paused_low_balance` may still appear in DB rows; the dashboard maps them to a single **stopped** surface.

## Workers

Status updates and agent callbacks use `X-Xcelsior-API-Key` / `XCELSIOR_API_TOKEN` (`_require_worker_status_update`), not end-user session auth.

Removed symbols: `pause_instance`, `resume_instance`, `POST .../pause`, `POST .../resume`. See `billing.py` and migration `031_drop_pause_resume_state`.

## Once a run starts

Every instance is on-demand, billed by the second at the published rate for its GPU model, locked for the whole run. Once a run starts, no host and no other customer can take the GPU away; if the hardware fails, billing stops and the renter gets a credit.

`pricing_mode` is `on_demand`. `POST /instance` with any other mode answers 422 and says so: Xcelsior rents GPUs on demand, and a queued launch waits for a free GPU rather than stopping a running one (`control_plane/contracts.py`, `require_job_pricing_mode`).
