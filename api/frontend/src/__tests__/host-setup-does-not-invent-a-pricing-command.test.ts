import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";

describe("host setup", () => {
  it("does not tell a host to run a pricing command that does not exist", () => {
    const page = readFileSync(
      join(dirname(fileURLToPath(import.meta.url)), "../app/(dashboard)/dashboard/hosts/page.tsx"),
      "utf8",
    );
    expect(page).not.toContain("xcelsior pricing compare");
  });
});
