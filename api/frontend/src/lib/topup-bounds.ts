import releaseFacts from "./release-facts.json";

/**
 * How much one top-up can add, as the server enforces it.
 *
 * The minimum is the pricing config's `min_credit_purchase_micros` (migration
 * 224), the one value every payment route checks (api/routes/billing.py
 * `min_topup_micros`). The build cannot read the database, so it is quoted
 * from release-facts.json, written from core/billing_terms_in_force.json; the
 * API warns at startup while that copy is not the config in force. The maximum
 * is `MAX_TOPUP_MICROS` in core/billing_terms.py, an operational limit the
 * config's minimum is held under; a test holds them equal.
 */
export const MIN_TOPUP_CAD: number = releaseFacts.minimumTopUpAmount;
export const MAX_TOPUP_CAD = 10000;
