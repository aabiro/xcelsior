/**
 * How much one top-up can add, as the server enforces it
 * (api/routes/billing.py `_MIN_TOPUP_CAD`, `_MAX_TOPUP_CAD`; a test holds them equal).
 *
 * The floor is the smallest card payment Stripe takes in CAD, and the only
 * one: Xcelsior publishes "No minimum spend", so it sets none of its own
 * (owner, 2026-12-09).
 */
export const MIN_TOPUP_CAD = 0.5;
export const MAX_TOPUP_CAD = 10000;
