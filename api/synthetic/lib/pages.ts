/**
 * The page sweeps' shared parts: open one page in a fresh tab and say what is
 * wrong with it, and find a real path for a page whose path has a parameter.
 */
import type { APIRequestContext, BrowserContext } from "@playwright/test";
import { settings } from "./env";
import { open, pageProblems, watch } from "./page";
import type { PageEntry } from "./sweep";

export type Visit = {
  path: string;
  landed: string;
  problems: string[];
  responses: Array<{ path: string; status: number }>;
  /** Every path the tab's main frame was at, in order: a bounce through /login shows here even when login sends the visitor on. */
  visited: string[];
};

/**
 * Open `path` in a new tab of `context`, judge it, close the tab. Never throws.
 * A page with problems is opened once more and the second visit stands (the
 * sweep has no whole-test retry; see playwright.config.ts).
 */
export async function visit(context: BrowserContext, path: string, origin = settings.baseUrl): Promise<Visit> {
  const first = await visitOnce(context, path, origin);
  if (!first.problems.length) return first;
  return visitOnce(context, path, origin);
}

async function visitOnce(context: BrowserContext, path: string, origin: string): Promise<Visit> {
  const page = await context.newPage();
  const responses: Visit["responses"] = [];
  const visited: string[] = [];
  page.on("response", (res) => {
    if (res.url().startsWith(origin)) responses.push({ path: new URL(res.url()).pathname, status: res.status() });
  });
  page.on("framenavigated", (frame) => {
    if (frame === page.mainFrame() && frame.url().startsWith(origin)) visited.push(new URL(frame.url()).pathname);
  });
  try {
    const findings = await watch(page, origin);
    const status = await open(page, path);
    const problems = status >= 400 || status === 0 ? [`${path} answered ${status || "nothing"}`] : [];
    problems.push(...(await pageProblems(page, findings, path)));
    return { path, landed: new URL(page.url()).pathname, problems, responses, visited };
  } catch (error) {
    const first = String(error instanceof Error ? error.message : error).split("\n")[0].slice(0, 160);
    return { path, landed: "", problems: [`${path}: ${first}`], responses, visited };
  } finally {
    await page.close().catch(() => {});
  }
}

/** The first value of `key` anywhere in a JSON body. */
function firstValue(node: unknown, key: string): string | undefined {
  if (Array.isArray(node)) {
    for (const item of node) {
      const found = firstValue(item, key);
      if (found) return found;
    }
  } else if (node && typeof node === "object") {
    const value = (node as Record<string, unknown>)[key];
    if (typeof value === "string" && value) return value;
    for (const child of Object.values(node)) {
      const found = firstValue(child, key);
      if (found) return found;
    }
  }
  return undefined;
}

const fill = (template: string, value: string) => template.replace(/\[[^\]]+\]/, encodeURIComponent(value));
const pattern = (template: string) => new RegExp("^" + template.replace(/\[[^\]]+\]/g, "[^/]+") + "$");

/**
 * A real path for a dynamic page, or the reason there is none. `plan` samplers
 * are handled by the caller, which must revoke the plan it creates.
 */
export async function sample(
  entry: PageEntry,
  context: BrowserContext,
  api: APIRequestContext,
): Promise<{ paths: string[]; none?: string }> {
  const s = entry.sample ?? {};
  if (s.paths) return { paths: s.paths };
  if (s.links_on) {
    const page = await context.newPage();
    try {
      await page.goto(s.links_on, { waitUntil: "load" });
      const hrefs = await page.locator("a[href]").evaluateAll((as) => as.map((a) => (a as HTMLAnchorElement).pathname));
      const match = hrefs.find((href) => pattern(entry.path).test(href));
      if (match) return { paths: [match] };
    } finally {
      await page.close().catch(() => {});
    }
  }
  const source = s.api ?? s.or_api;
  if (source && s.ids) {
    const res = await api.get(source);
    if (res.ok()) {
      const id = firstValue(await res.json(), s.ids);
      if (id) return { paths: [fill(entry.path, id)] };
    }
    return { paths: [], none: `nothing to open: ${source} lists no ${s.ids}` };
  }
  return { paths: [], none: s.links_on ? `${s.links_on} links to no ${entry.path}` : "no sampler" };
}
