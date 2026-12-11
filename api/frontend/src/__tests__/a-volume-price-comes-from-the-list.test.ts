import { describe, expect, it } from "vitest";
import { quotedMonthly, storageRate } from "@/app/(dashboard)/dashboard/volumes/page";

describe("a volume price comes from the list the API already sent", () => {
  it("uses that per-gigabyte rate and a volume's own monthly quote", () => {
    const volumes = [{ price_per_gb_month_cad: 0.07, size_gb: 10 }];
    expect(storageRate(volumes)).toBe(0.07);
    expect(quotedMonthly({ size_gb: 40 }, storageRate(volumes))).toBeCloseTo(2.8);
    expect(quotedMonthly({ size_gb: 40, monthly_cost_cad: 1.2 }, 0.07)).toBe(1.2);
  });

  it("does not invent a price when the API sent none", () => {
    expect(storageRate([])).toBeNull();
    expect(quotedMonthly({ size_gb: 50 }, null)).toBeNull();
  });
});
