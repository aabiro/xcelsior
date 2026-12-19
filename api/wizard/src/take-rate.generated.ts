// Written by api/scripts/generate_release_facts.py from the pricing config in force
// (core/take_in_force.json). Do not edit: write it again, and
// tests/test_release_facts.py fails until you do.

/** What a host keeps of every rental: one figure while every host pays the same
 * take, the lowest to the highest ladder level's while they differ. */
export const HOST_KEEP_SHARE = "80%";
/** What a host keeps at each ladder level, in percent. */
export const HOST_KEEP_PCT_BY_LEVEL = { operator: 80, veteran: 80, elite: 80, zenith: 80 } as const;
