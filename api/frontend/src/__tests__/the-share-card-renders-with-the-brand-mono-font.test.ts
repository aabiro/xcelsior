// @vitest-environment node
/**
 * The share image (/@handle's opengraph-image) sets its labels in Geist Mono.
 * The renderer cannot parse that font's substitution table and threw on every
 * card; `withoutGsub` hides the table so the card renders.
 */
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { createElement } from "react";
import { describe, expect, it } from "vitest";
import { ImageResponse } from "next/og";
import { withoutGsub } from "@/features/profile/share-card";

const MONO = readFileSync(join(process.cwd(), "public", "brand-system", "GeistMono-Regular.ttf"));

function render(font: Uint8Array): Promise<ArrayBuffer> {
  const card = createElement("div", { style: { display: "flex", fontFamily: "Mono", fontSize: 32 } }, "VETERAN · 99.7% · 3,412");
  return new ImageResponse(card, { width: 600, height: 80, fonts: [{ name: "Mono", data: font as Buffer, weight: 400 }] }).arrayBuffer();
}

describe("the share card's mono font", () => {
  it("renders once its substitution table is hidden", async () => {
    const png = new Uint8Array(await render(withoutGsub(MONO)));
    expect(Array.from(png.slice(1, 4))).toEqual([0x50, 0x4e, 0x47]);
  });

  it("keeps every byte but the table's tag", () => {
    const tags = (font: Buffer) =>
      Array.from({ length: font.readUInt16BE(4) }, (_, i) => font.toString("latin1", 12 + i * 16, 16 + i * 16));
    const fixed = withoutGsub(MONO);
    expect(tags(MONO)).toContain("GSUB");
    expect(tags(fixed)).not.toContain("GSUB");
    expect(tags(fixed)).toContain("gsub");
    expect(fixed.length).toBe(MONO.length);
  });
});

describe("the share card's heavy type", () => {
  const BRAND = join(process.cwd(), "public", "brand-system");
  const BLACK = readFileSync(join(BRAND, "Geist-ExtraBold.ttf"));

  it("is a real 800 cut of Geist, shipped with its licence", () => {
    const tables = Array.from({ length: BLACK.readUInt16BE(4) }, (_, i) => ({
      tag: BLACK.toString("latin1", 12 + i * 16, 16 + i * 16),
      offset: BLACK.readUInt32BE(12 + i * 16 + 8),
    }));
    const os2 = tables.find((t) => t.tag === "OS/2")!;
    expect(BLACK.readUInt16BE(os2.offset + 4)).toBe(800);
    expect(readFileSync(join(BRAND, "Geist-OFL.txt"), "utf8")).toContain("SIL Open Font License");
  });

  it("is what the card route loads for the name and the numbers", () => {
    const route = readFileSync(join(process.cwd(), "src", "app", "(marketing)", "u", "[handle]", "opengraph-image.tsx"), "utf8");
    expect(route).toContain('"Geist-ExtraBold.ttf"');
    expect(route).toMatch(/data: geistExtraBold, weight: 800/);
  });
});

describe("the share card's lockup", () => {
  it("is cropped to the logo's ink, as the design draws it at 140 × 21", () => {
    const svg = readFileSync(join(process.cwd(), "public", "brand-system", "lockup-light.svg"), "utf8");
    const route = readFileSync(join(process.cwd(), "src", "app", "(marketing)", "u", "[handle]", "opengraph-image.tsx"), "utf8");
    // The route rewrites the root's box; the logo file must still carry one to rewrite.
    expect(svg.match(/viewBox="[^"]*" width="[^"]*" height="[^"]*"/g)).toHaveLength(1);
    expect(route).toContain('viewBox="0 -146 1006.5 150.5"');
    expect(route).toMatch(/src=\{LOCKUP\} width=\{140\.4\} height=\{21\}/);
  });
});
