// Written by api/scripts/generate_release_facts.py from the pricing config in force
// (core/take_in_force.json). Do not edit: write it again, and
// tests/test_release_facts.py fails until you do.

/** What every host keeps of every rental, in percent. */
export const HOST_KEEP_PCT = 80;
/** What Xcelsior keeps of every rental, in percent. */
export const TAKE_RATE_PCT = 20;
/** What a host keeps at each ladder level, in percent. */
export const HOST_KEEP_PCT_BY_LEVEL = { operator: 80, veteran: 80, elite: 80, zenith: 80 } as const;
