import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { customerToolCount, renderRootPage, toolCountFloor } from "../../src/root-page.js";

const surface = readFileSync(new URL("../../tool-surface.json", import.meta.url), "utf8");
const page = readFileSync(new URL("../../assets/root-index.html", import.meta.url), "utf8");

describe("the MCP root page", () => {
  it("reads the customer tool count from the tool surface", () => {
    const count = customerToolCount(surface);
    expect(count).toBe(JSON.parse(surface).tools.length);
  });

  it("says the count rounded down to the ten, so it stays true as tools are added", () => {
    const count = customerToolCount(surface);
    const floor = Math.floor(count / 10) * 10;
    expect(page).toContain("{mcpToolCountFloor}+ tools");
    expect(page).not.toMatch(/\b\d+\+? tools\b/);
    const rendered = renderRootPage(page, count);
    expect(rendered).toContain(`${floor}+ tools`);
    expect(rendered).not.toContain("{mcpToolCountFloor}");
    expect(rendered).not.toContain("{mcpToolCount}");
  });

  it("fills both placeholders, the exact count and its floor", () => {
    expect(toolCountFloor(89)).toBe(80);
    expect(toolCountFloor(90)).toBe(90);
    expect(renderRootPage("{mcpToolCount} / {mcpToolCountFloor}+", 87)).toBe("87 / 80+");
  });
});
