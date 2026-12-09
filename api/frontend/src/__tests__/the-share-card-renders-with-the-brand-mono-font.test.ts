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
