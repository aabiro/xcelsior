/**
 * How much one top-up can add, as the server enforces it
 * (api/routes/billing.py `_MIN_TOPUP_CAD`, `_MAX_TOPUP_CAD`; a test holds them equal).
 *
 * The minimum top-up is $5.00 on every payment route (owner, 2026-12-15).
 */
export const MIN_TOPUP_CAD = 5;
export const MAX_TOPUP_CAD = 10000;
