#!/usr/bin/env node
/**
 * Fail when marketing components reference i18n keys missing from generated bundles.
 * Run: node scripts/check-i18n-keys.mjs
 */
import { readFileSync, readdirSync, statSync } from "node:fs";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");
const I18N = join(ROOT, "src", "lib", "i18n");
const SCAN_ROOT = join(ROOT, "src");

const KEY_RE = /^[a-z][a-z0-9_]*(\.[a-z0-9_]+)+$/i;

/** Keys built from template literals in marketing pages. */
const DYNAMIC_KEY_EXPANSIONS = [
  ...["gpus", "mcp", "serverless", "instances", "hosting", "xcelai", "volumes"].flatMap((product) => [
    `features.prod_${product}_badge`,
    `features.prod_${product}_title`,
    `features.prod_${product}_desc`,
    `features.prod_${product}_cta`,
    `features.prod_${product}_b1`,
    `features.prod_${product}_b2`,
  ]),
  ...["pick", "provision", "pulse"].flatMap((step) => [
    `gpus.velocity_${step}`,
    `gpus.velocity_${step}_desc`,
  ]),
  "mcp.landing.solution_1",
  "mcp.landing.solution_2",
  "mcp.landing.solution_3",
];

function walk(dir, out = []) {
  for (const entry of readdirSync(dir)) {
    if (entry === "node_modules" || entry === "__tests__" || entry === "i18n") continue;
    const path = join(dir, entry);
    const stat = statSync(path);
    if (stat.isDirectory()) walk(path, out);
    else if ((entry.endsWith(".tsx") || entry.endsWith(".ts")) && !entry.includes(".test.")) out.push(path);
  }
  return out;
}

function loadKeys(file) {
  const keys = new Set();
  const re = /"([^"]+)":/g;
  const source = readFileSync(file, "utf8");
  let m;
  while ((m = re.exec(source)) !== null) keys.add(m[1]);
  return keys;
}

/** Closed string sets next to `t(\`prefix_${key}\`)` in the same file. */
function expandLocalTemplates(source) {
  const arrays = [...source.matchAll(/const\s+([A-Z0-9_]+)\s*=\s*\[([\s\S]*?)\]\s*(?:as const)?;/g)];
  const withKeys = arrays
    .map((arr) => ({
      name: arr[1],
      values: [...arr[2].matchAll(/\bkey:\s*["']([a-z0-9_]+)["']/g)].map((m) => m[1]),
    }))
    .filter((arr) => arr.values.length && source.includes(`${arr.name}.map`));
  const calls = [...source.matchAll(/t\(\s*`([a-z0-9_.]*)\$\{key\}([a-z0-9_.]*)`/g)];
  // Several arrays share the name `key`. Expanding every array into every
  // template invents keys. One array and its templates is unambiguous.
  if (withKeys.length !== 1 || calls.length === 0) return [];
  const keys = [];
  for (const call of calls) {
    for (const value of withKeys[0].values) keys.push(`${call[1]}${value}${call[2]}`);
  }
  return keys;
}

function extractKeys(source) {
  const keys = new Set();
  for (const m of source.matchAll(/t\(\s*["']([a-z][a-z0-9_.]*)["']/gi)) {
    const key = m[1];
    if (KEY_RE.test(key)) keys.add(key);
  }
  return keys;
}

const english = loadKeys(join(I18N, "en.ts"));
const french = loadKeys(join(I18N, "fr.ts"));
const missingFrench = [...english].filter((key) => !french.has(key)).sort();
if (missingFrench.length) {
  console.error(`French is missing ${missingFrench.length} English key(s):`);
  for (const key of missingFrench) console.error(`  - ${key}`);
  process.exit(1);
}

const used = new Set(DYNAMIC_KEY_EXPANSIONS);
for (const file of walk(SCAN_ROOT)) {
  const source = readFileSync(file, "utf8");
  for (const key of extractKeys(source)) used.add(key);
  for (const key of expandLocalTemplates(source)) used.add(key);
}

const missing = [...used].filter((key) => !english.has(key)).sort();
if (missing.length) {
  console.error(`Missing ${missing.length} i18n key(s) in en.ts:`);
  for (const key of missing) console.error(`  - ${key}`);
  process.exit(1);
}

console.log(`OK - ${used.size} keys present, and French has every English key.`);
