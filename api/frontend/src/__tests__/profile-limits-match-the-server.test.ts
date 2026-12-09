import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, it, expect } from "vitest";
import {
  PARTNER_FACT_KEY,
  PARTNER_FACT_VALUE_MAX,
  PARTNER_FACTS_MAX,
  REPLY_MAX,
  REVIEW_BODY_MAX,
} from "@/features/profile/reviews/limits";
import { REVIEW_TAGS } from "@/features/profile/reviews/praise";

// core/profiles.py enforces these; the forms mirror them so a visitor is
// stopped before the server refuses. One of the two copies drifting fails here.
const backend = join(process.cwd(), "..", "..", "core", "profiles.py");

function constant(source: string, name: string): string {
  const m = source.match(new RegExp(`^${name}\\s*=\\s*(.+)$`, "m"));
  if (!m) throw new Error(`${name} is not defined in core/profiles.py`);
  return m[1].trim();
}

describe("the profile forms' limits match the server's", () => {
  it.runIf(existsSync(backend))("for reviews, replies and declared partner facts", () => {
    const source = readFileSync(backend, "utf8");
    expect(Number(constant(source, "REVIEW_BODY_MAX"))).toBe(REVIEW_BODY_MAX);
    expect(Number(constant(source, "REPLY_MAX"))).toBe(REPLY_MAX);
    expect(Number(constant(source, "PARTNER_FACTS_MAX"))).toBe(PARTNER_FACTS_MAX);
    expect(Number(constant(source, "PARTNER_FACT_VALUE_MAX"))).toBe(PARTNER_FACT_VALUE_MAX);
    expect(constant(source, "_FACT_KEY_RE")).toBe(`re.compile(r"${PARTNER_FACT_KEY.source}")`);
    const tags = constant(source, "REVIEW_TAGS").match(/"([a-z_]+)"/g)!.map((s) => s.slice(1, -1));
    expect(tags).toEqual([...REVIEW_TAGS]);
  });
});
