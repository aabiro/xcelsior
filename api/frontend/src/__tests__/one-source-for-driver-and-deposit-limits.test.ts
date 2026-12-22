import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { MIN_NVIDIA_DRIVER_MAJOR } from "@/lib/host-setup-requirements";
import { MAX_LIGHTNING_CAD, MIN_LIGHTNING_CAD } from "@/lib/lightning-bounds";
import { MAX_TOPUP_CAD, MIN_TOPUP_CAD } from "@/lib/topup-bounds";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..", "..", "..", "..");

function read(path: string): string {
  return readFileSync(join(ROOT, path), "utf8");
}

describe("the NVIDIA driver floor is written once", () => {
  it("matches the installer and the worker's documented minimum", () => {
    const installer = read("api/scripts/install.sh");
    const worker = read("workers/worker_agent.py");
    const hosts = read("api/frontend/src/app/(dashboard)/dashboard/hosts/page.tsx");
    expect(installer).toContain(`NVIDIA driver (${MIN_NVIDIA_DRIVER_MAJOR} or newer)`);
    expect(worker).toContain(`needs driver ${MIN_NVIDIA_DRIVER_MAJOR}+`);
    expect(hosts).not.toMatch(/drivers?\s*(?:>=|&ge;)\s*550\b/);
    expect(hosts).toContain("MIN_NVIDIA_DRIVER_MAJOR");
  });
});

describe("deposit limits match the server", () => {
  it("uses the top-up minimum for Bitcoin, which the billing route already enforces", () => {
    const route = read("api/routes/billing.py");
    const modal = read("api/frontend/src/components/billing/crypto-deposit-modal.tsx");
    const copy = JSON.parse(read("core/billing_terms_in_force.json"));
    // The server checks the pricing config's minimum; the form quotes its written copy.
    expect(MIN_TOPUP_CAD * 1_000_000).toBe(copy.min_credit_purchase_micros);
    expect(route).toContain("min_topup_micros()");
    expect(route).toContain("_validate_topup_amount(req.amount_cad, user)");
    expect(modal).toContain("MIN_TOPUP_CAD");
    expect(modal).toContain("MAX_TOPUP_CAD");
    expect(modal).not.toMatch(/numericAmount >= 1\b/);
    expect(MIN_TOPUP_CAD).toBeLessThan(MAX_TOPUP_CAD);
  });

  it("mirrors the Lightning defaults next to the environment lookup", () => {
    const worker = read("workers/lightning.py");
    expect(worker).toContain(`XCELSIOR_LN_MIN_CAD", "${MIN_LIGHTNING_CAD}"`);
    expect(worker).toContain(`XCELSIOR_LN_MAX_CAD", "${MAX_LIGHTNING_CAD}"`);
    const modal = read("api/frontend/src/components/billing/lightning-deposit-modal.tsx");
    expect(modal).toContain("MIN_LIGHTNING_CAD");
    expect(modal).toContain("MAX_LIGHTNING_CAD");
    expect(modal).not.toMatch(/numericAmount <= 1000\b/);
  });
});
