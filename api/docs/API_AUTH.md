# API authentication model

## End users

Dashboard and renter flows use session cookies (`credentials: "include"`) or Bearer tokens from `/api/auth/login`. Scoped routes call `_require_auth` and often `_require_scope` (e.g. `instances:write`, `inference:read`).

Customer-scoped billing paths use `_require_customer_access` so `customer_id` in the URL must match the caller (unless platform admin).

## Workers and platform

Host registration, job status PATCH, inference result callbacks, billing `bill-job`, and agent command drain require `X-Xcelsior-API-Key` / `XCELSIOR_API_TOKEN` (`_require_worker_status_update` or `_require_platform_worker`).

## Ownership checks

Jobs and inference results: `_check_job_access` / `_require_inference_job_access` (owner, `customer_id`, or admin).

Events: `_require_entity_event_access` by entity type.

## Public read endpoints

Some marketplace/SLA/compute-score routes are intentionally unauthenticated reads. Do not put PII or per-user billing data on those paths.

## Hardened routes

- `GET /v1/inference/{job_id}` — requires auth + inference job ownership (was open poll).

## Routes that act on a named account

A route that takes a `customer_id`, `provider_id` or `host_id` from the request
acts on that account, so it must check the caller may: `_require_customer_access`
for a customer's wallet, usage and invoices, `_require_provider_access` for a
provider's balance, payouts and payout accounts, and host ownership (or the
worker key) for host records and host writes.

`GUARDED_ROUTE_HANDLERS` in `scripts/audit_route_auth.py` lists these handlers.
CI runs `python scripts/audit_route_auth.py --guarded --strict`, which fails
when a listed handler stops calling a guard, when an entry names a handler that
no longer exists, or when the list is empty. Add a handler to the list when it
takes an account id from the request.

### Intentional public reads (no session)

- `GET /api/v2/gpu/available`, `GET /api/pricing/reference`, `POST /api/pricing/estimate`
- `GET /api/sla/targets` (tier definitions only)
- OAuth/login/register under `/api/auth/`
