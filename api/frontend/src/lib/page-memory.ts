/**
 * What each dashboard page last loaded, held in this tab's memory so a page
 * visited again paints its last figures at once and refreshes them behind the
 * scenes, instead of dropping to an empty dark area on every sidebar click.
 *
 * Everything held belongs to one owner: the signed-in account and the
 * workspace it acts in (see `memoryOwner` in `use-remembered.ts`). A read for
 * any other owner finds nothing, and the first write for another owner drops
 * everything held before it, so one account never sees another's figures.
 * Nothing goes to storage: a reload, a sign-out (a full page load, and
 * `forgetPages` besides) or a closed tab forgets it all.
 *
 * Kept free of React and of the auth module so the sign-out path and the test
 * setup can clear it without loading either.
 */

const held = new Map<string, unknown>();
let heldFor = "";

/** The value last remembered under `key` for `owner`, or undefined if none. */
export function recallPage<T>(owner: string, key: string): { value: T } | undefined {
  if (!owner || owner !== heldFor || !held.has(key)) return undefined;
  return { value: held.get(key) as T };
}

/** Remember `value` under `key` for `owner`. A new owner starts from nothing. */
export function rememberPage(owner: string, key: string, value: unknown): void {
  if (!owner) return;
  if (owner !== heldFor) {
    held.clear();
    heldFor = owner;
  }
  held.set(key, value);
}

/** Forget everything: sign-out, and between tests. */
export function forgetPages(): void {
  held.clear();
  heldFor = "";
}
