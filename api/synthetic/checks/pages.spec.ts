/**
 * pages — every page of the website renders for a visitor, and so does the
 * documentation site.
 *
 * The list is every page in the code (manifest/pages.json, generated from
 * api/frontend/src/app): public pages, and the pages reached from an email
 * link, opened without their token (they must say the link is missing, not
 * crash). A page with a parameter in its path is opened at a real path found
 * on its listing page. Each page must render as a page: a heading, no error
 * boundary, no uncaught error, no same-origin request failing with a 5xx, no
 * CSP violation, no text like "undefined" or "NaN".
 */
import { test, expect } from "../lib/api";
import { listed, pages } from "../lib/sweep";
import { sample, visit } from "../lib/pages";
import { expectNone } from "../lib/problems";

test("every public page renders", async ({ context, session }) => {
  test.setTimeout(540_000);
  const broken: string[] = [];
  const unsampled: string[] = [];
  let opened = 0;
  for (const entry of pages.filter((p) => p.kind === "public" || p.kind === "token")) {
    const { paths, none } = entry.sample ? await sample(entry, context, session.api) : { paths: [entry.path] };
    if (none) unsampled.push(`${entry.path} (${none})`);
    for (const path of paths) {
      opened++;
      broken.push(...(await visit(context, path)).problems);
    }
  }
  if (unsampled.length) test.info().annotations.push({ type: "not opened", description: listed(unsampled) });
  expectNone(broken, `${broken.length} problems on ${opened} pages: ${listed(broken, 4)}`);
});

test("the documentation site renders", async ({ context }) => {
  const docs = "https://docs.xcelsior.ca";
  const result = await visit(context, `${docs}/`, docs);
  expectNone(result.problems, "the documentation site");
});
