import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { customerToolCount, renderRootPage } from "../../src/root-page.js";

const surface = readFileSync(new URL("../../tool-surface.json", import.meta.url), "utf8");
const page = readFileSync(new URL("../../assets/root-index.html", import.meta.url), "utf8");

describe("the MCP root page", () => {
  it("reads the customer tool count from the tool surface", () => {
    const count = customerToolCount(surface);
    expect(count).toBe(JSON.parse(surface).tools.length);
    expect(page).toContain("{mcpToolCount} tools");
    expect(page).not.toMatch(/\b\d+ tools\b/);
    expect(renderRootPage(page, count)).toContain(`${count} tools`);
    expect(renderRootPage(page, count)).not.toContain("{mcpToolCount}");
  });
});
