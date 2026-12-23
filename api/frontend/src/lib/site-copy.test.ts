import { readFileSync, readdirSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import en from "./i18n/en-public";
import fr from "./i18n/fr-public";
import { SITE_DESCRIPTION, SITE_TITLE } from "./site-copy";

const MARKETING = join(process.cwd(), "src/app/(marketing)");

describe("what the site says about itself", () => {
  it("fits a search result without being cut off", () => {
    expect(SITE_TITLE.length).toBeLessThanOrEqual(60);
    expect(SITE_DESCRIPTION.length).toBeLessThanOrEqual(160);
  });

  it("publishes a rate per GPU model, never per GPU", () => {
    const pages = readdirSync(MARKETING, { recursive: true, encoding: "utf8" })
      .filter((name) => /\.tsx$/.test(name))
      .map((name) => readFileSync(join(MARKETING, name), "utf8"));
    const copy = [SITE_DESCRIPTION, ...pages, ...Object.values(en)];
    for (const text of copy) expect(text).not.toMatch(/published (?:on-demand )?rate per GPU(?! (?:model|type))/i);
    for (const text of Object.values(fr)) expect(text).not.toMatch(/tarif (?:affiché|publié) par GPU/i);
  });

  it("promises no latency figure nobody measures", () => {
    for (const text of [...Object.values(en), ...Object.values(fr)]) expect(text).not.toMatch(/<\s?\d+\s?ms/);
  });
});
