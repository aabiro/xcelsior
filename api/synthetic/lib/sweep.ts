/**
 * The sweeps' shared parts: the manifest (every page and GET route, generated
 * from the code by api/scripts/generate_synthetic_manifest.py), what production
 * answered each route when it was last learned, and the rules for judging a
 * new answer against that.
 *
 * Only GET is ever swept. A sweep that sent a POST or DELETE to every route
 * would act on production the first time a guard broke, which is exactly the
 * moment it would matter.
 */
import { existsSync, readFileSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import type { APIRequestContext } from "@playwright/test";
import { settings } from "./env";

export type RouteKind = "admin" | "machine" | "user" | "public";
export type Route = { path: string; kind: RouteKind; module: string; params: boolean; excluded?: string };
export type Sampler = {
  links_on?: string;
  or_api?: string;
  api?: string;
  ids?: string;
  plan?: boolean;
  paths?: string[];
};
/** `excluded`: production does not serve this page (the reason says why); the sweep leaves it out. */
export type PageEntry = { path: string; kind: "public" | "token" | "dashboard" | "admin"; sample?: Sampler; excluded?: string };

const MANIFEST = join(__dirname, "..", "manifest");
const read = <T>(name: string): T => JSON.parse(readFileSync(join(MANIFEST, name), "utf8")) as T;

export const routes = read<{ routes: Route[] }>("routes.json").routes;
export const pages = read<{ pages: PageEntry[] }>("pages.json").pages.filter((p) => !p.excluded);
export const swept = routes.filter((r) => !r.excluded);

export type Persona = "anon" | "customer";
/** What production answered, per persona and probe key. A list means it varies between those. */
type Learned = Record<Persona, Record<string, number | number[]>>;
const EXPECTED_FILE = join(MANIFEST, "expected-status.json");
export const learned: Learned = existsSync(EXPECTED_FILE)
  ? read<Learned>("expected-status.json")
  : { anon: {}, customer: {} };

/** An id that belongs to nobody, shaped like the real ones so validation passes and ownership is what refuses it. */
export const FOREIGN_ID = "00000000-0000-4000-8000-000000000000";

/** One call: `foreign` when the path carries an id that belongs to nobody. */
export type Probe = { key: string; url: string; route: Route; foreign: boolean };

/**
 * The concrete calls for one route. A path with parameters is called with an
 * id that belongs to nobody, so the answer must be a refusal or "not found";
 * a `{customer_id}` route is also called with the account's own id, which must
 * keep working.
 */
export function probes(route: Route, own: { customerId: string }): Probe[] {
  const fill = (value: string) =>
    route.path.replace(/\{([^}:]+)(:path)?\}/g, (_m, name: string, catchAll?: string) =>
      catchAll ? "synthetic-monitor" : name === "customer_id" && value === "own" ? own.customerId : FOREIGN_ID,
    );
  const out: Probe[] = [{ key: `GET ${route.path}`, url: fill("foreign"), route, foreign: route.params }];
  if (route.path.includes("{customer_id}")) {
    out.push({ key: `GET ${route.path}#own`, url: fill("own"), route, foreign: false });
  }
  return out;
}

/** At most three requests a second: the API's own limit is 300 a minute per IP, and customers share the server. */
let last = 0;
async function pace(): Promise<void> {
  const wait = last + 340 - Date.now();
  if (wait > 0) await new Promise((resolve) => setTimeout(resolve, wait));
  last = Date.now();
}

export type Answer = { probe: Probe; status: number; ms: number };

async function once(http: APIRequestContext, probe: Probe): Promise<Answer> {
  await pace();
  const started = Date.now();
  try {
    const res = await http.get(probe.url, { maxRedirects: 0, timeout: 15_000, failOnStatusCode: false });
    await res.dispose();
    return { probe, status: res.status(), ms: Date.now() - started };
  } catch {
    return { probe, status: 0, ms: Date.now() - started };
  }
}

/**
 * GET one probe. A request that gets no answer is status 0, never an exception.
 * A 5xx or no answer is asked again once, a second later, and the second
 * answer stands: the sweep projects run without Playwright's whole-test
 * retry (a retry would repeat hundreds of calls for one blip), so this is
 * their retry. A route that is really failing fails both times.
 */
export async function call(http: APIRequestContext, probe: Probe): Promise<Answer> {
  const first = await once(http, probe);
  if (first.status !== 0 && first.status < 500) return first;
  await new Promise((resolve) => setTimeout(resolve, 1_000));
  return once(http, probe);
}

type Class = "ok" | "redirect" | "denied" | "refused" | "error" | "none";
export function classOf(status: number): Class {
  if (status === 0) return "none";
  if (status >= 500) return "error";
  if (status === 401 || status === 403) return "denied";
  if (status >= 400) return "refused";
  if (status >= 300) return "redirect";
  return "ok";
}

export function expectedFor(persona: Persona, key: string): number[] | undefined {
  const value = learned[persona]?.[key];
  if (value === undefined) return undefined;
  return Array.isArray(value) ? value : [value];
}

const shown = (statuses: number[]) => statuses.join(" or ");
const open = (c: Class) => c === "ok" || c === "redirect";
const closed = (c: Class) => c === "denied" || c === "refused";

/**
 * Whether an answer is a problem, and which kind. `exposure` means a stranger
 * or a customer reached something they must not: a route that refused them
 * now answers, an unreviewed route answers a stranger or answers for an id
 * that belongs to nobody, or an admin or machine route answers a customer.
 * `health` means a route that worked stopped working: a 5xx, no answer, or a
 * different kind of answer from the one learned. A refusal that became a
 * different refusal (404 → 403 once a route is deployed) is neither.
 */
export function judge(persona: Persona, answer: Answer): { exposure?: string; health?: string; unlearned?: boolean } {
  const { probe, status } = answer;
  const kind = probe.route.kind;
  const was = expectedFor(persona, probe.key);
  const now = classOf(status);
  const label = `${persona} ${probe.key} → ${status || "no answer"}`;
  const privileged = kind === "admin" || kind === "machine";

  if (now === "ok" && privileged && persona === "customer") {
    return { exposure: `${label}: a ${kind} route answered a customer` };
  }
  if (was && was.every((s) => closed(classOf(s))) && open(now)) {
    return { exposure: `${label}: refused before (${shown(was)}), now answers` };
  }
  if (!was) {
    if (now === "ok" && persona === "anon" && kind !== "public") {
      return { exposure: `${label}: answers a stranger, and nobody has reviewed that` };
    }
    if (now === "ok" && probe.foreign) {
      return { exposure: `${label}: answers for an id that belongs to nobody, and nobody has reviewed that` };
    }
    if (now === "error" || now === "none") return { health: `${label}: server error on a route not yet learned` };
    return { unlearned: true };
  }
  if (now === "error") return { health: `${label}: server error (learned ${shown(was)})` };
  if (now === "none") return { health: `${label}: no answer within 15 s (learned ${shown(was)})` };
  if (was.some((s) => open(classOf(s))) && !was.some((s) => classOf(s) === now)) {
    return { health: `${label}: learned ${shown(was)}` };
  }
  return {};
}

/**
 * Learn mode (SYNTHETIC_LEARN=1): record what production answered instead of
 * judging it, into results/learned.json, merged with earlier learn runs so an
 * answer that differs between runs is kept as a list. A person reviews it and
 * copies it to manifest/expected-status.json; nothing is learned silently.
 */
export const learning = (process.env.SYNTHETIC_LEARN ?? "").trim() === "1";
const LEARN_FILE = resolve(__dirname, "..", settings.outputDir, "learned.json");

export function record(persona: Persona, answers: Answer[]): void {
  const book: Learned = existsSync(LEARN_FILE) ? JSON.parse(readFileSync(LEARN_FILE, "utf8")) : { anon: {}, customer: {} };
  book[persona] ??= {};
  for (const { probe, status } of answers) {
    const seen = new Set<number>([book[persona][probe.key] ?? []].flat() as number[]);
    seen.add(status);
    const list = Array.from(seen).sort((a, b) => a - b);
    book[persona][probe.key] = list.length === 1 ? list[0] : list;
  }
  for (const persona of ["anon", "customer"] as const) {
    book[persona] = Object.fromEntries(Object.entries(book[persona] ?? {}).sort(([a], [b]) => a.localeCompare(b)));
  }
  writeFileSync(LEARN_FILE, JSON.stringify(book, null, 1) + "\n");
}

/** A list for an assertion message: the first few, and how many more. */
export function listed(items: string[], max = 12): string {
  if (!items.length) return "";
  return items.slice(0, max).join("; ") + (items.length > max ? `; and ${items.length - max} more` : "");
}
