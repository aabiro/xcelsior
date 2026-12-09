/**
 * Limits the profile API enforces (`core/profiles.py`), mirrored for the form
 * inputs so a visitor is stopped before the server refuses.
 * `src/__tests__/profile-limits-match-the-server.test.ts` fails on drift.
 */
export const REVIEW_BODY_MAX = 1000;
export const REPLY_MAX = 600;
export const PARTNER_FACTS_MAX = 24;
export const PARTNER_FACT_VALUE_MAX = 200;
/** A declared fact's key: 2-40 of a-z, 0-9 and _. */
export const PARTNER_FACT_KEY = /^[a-z0-9_]{2,40}$/;
