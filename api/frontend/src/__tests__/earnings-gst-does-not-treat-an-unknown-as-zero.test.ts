import { describe, expect, it } from "vitest";
import { gstReading } from "@/app/(dashboard)/dashboard/earnings/gst-reading";

describe("the earnings GST card", () => {
  it("shows the payout figure and the registration flag the server returned", () => {
    const reading = gstReading({
      ok: true,
      determinable: true,
      total_revenue_cad: 31250.5,
      threshold_cad: 30000,
      must_register: true,
    });
    expect(reading.determinable).toBe(true);
    expect(reading.totalRevenueCad).toBe(31250.5);
    expect(reading.mustRegister).toBe(true);
  });

  it("does not treat an unreadable total as zero or as exempt", () => {
    const reading = gstReading({
      ok: false,
      determinable: false,
      threshold_cad: 30000,
      message: "Payouts could not be read, so GST/HST registration status cannot be determined.",
    });
    expect(reading.determinable).toBe(false);
    expect(reading.totalRevenueCad).toBeNull();
    expect(reading.mustRegister).toBe(false);
    expect(reading.message).toContain("cannot be determined");
  });
});
