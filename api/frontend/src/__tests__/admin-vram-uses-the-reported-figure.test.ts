import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { knownVramGb, sumKnownVram } from "@/app/(dashboard)/dashboard/admin/control-plane/host-vram";

describe("admin VRAM", () => {
  it("does not invent 24 GB when a host has not reported memory", () => {
    expect(knownVramGb(undefined)).toBeNull();
    expect(knownVramGb(0)).toBeNull();
    expect(knownVramGb(80)).toBe(80);
    expect(sumKnownVram([{ vram_gb: 80 }, { vram_gb: 0 }, {}])).toBe(80);
    const page = readFileSync(
      join(dirname(fileURLToPath(import.meta.url)), "../app/(dashboard)/dashboard/admin/control-plane/page.tsx"),
      "utf8",
    );
    expect(page).not.toMatch(/\|\|\s*24\b/);
    expect(page).not.toContain("NVIDIA RTX 4090");
  });
});
