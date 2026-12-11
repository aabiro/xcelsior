import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";

/**
 * Marketing copy does not name a currency or a fixed GPU lineup.
 * Currency stays on the contract, on invoices, and on tax and payment lines.
 */
const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..", "lib", "i18n");

const ALLOWED_PREFIXES = [
  "terms.",
  "privacy.",
  "dash.billing.statement_",
  "dash.billing.free_credits",
  "dash.billing.credits_transferring",
  "dash.earnings.gst_",
  "pricing.badge",
];

const GPU_LIST = /\b(?:RTX\s?\d{3,4}|A100|H100|H200|A6000|L40S?|3090|4090)\b/;

function entries(file: string): { key: string; value: string }[] {
  const source = readFileSync(join(ROOT, file), "utf8");
  const found: { key: string; value: string }[] = [];
  const re = /^\s+"([^"]+)":\s*("(?:\\.|[^"\\])*")/gm;
  for (const match of source.matchAll(re)) {
    found.push({ key: match[1], value: JSON.parse(match[2]) as string });
  }
  return found;
}

function violations(file: string): string[] {
  return entries(file)
    .filter(({ key }) => !ALLOWED_PREFIXES.some((prefix) => key.startsWith(prefix)))
    .flatMap(({ key, value }) => {
      const hits: string[] = [];
      if (/\bCAD\b/.test(value)) hits.push(`${key} contains CAD`);
      if (value.includes("$ CA")) hits.push(`${key} contains $ CA`);
      if (GPU_LIST.test(value)) hits.push(`${key} names a GPU model`);
      return hits;
    });
}

describe("marketing copy names no currency or fixed GPU list", () => {
  it("in English", () => {
    expect(violations("en.ts")).toEqual([]);
  });

  it("in French", () => {
    expect(violations("fr.ts")).toEqual([]);
  });
});
