import { describe, expect, it } from "vitest";
import { formatMicrosAmount, formatWholeMoney, numberLocale } from "@/features/profile/format";

/** Money is integer micros and carries no currency; a profile names none. */
describe("a profile shows amounts from micros without naming a currency", () => {
  it("shows dollars and cents in English and French", () => {
    expect(formatMicrosAmount(490_000, "en")).toBe("$0.49");
    expect(formatMicrosAmount(490_000, "fr")).toBe("0,49 $");
  });

  it("shows whole amounts with the page language's grouping", () => {
    expect(formatWholeMoney(1_819_000_000, "en")).toBe("$1,819");
    expect(formatWholeMoney(1_819_000_000, "fr").replace(/\s/g, " ")).toBe("1 819 $");
  });

  it("never writes a currency code", () => {
    for (const locale of ["en", "fr"]) {
      expect(formatMicrosAmount(12_340_000, locale)).not.toMatch(/CAD|USD|CA\$|US\$/);
    }
  });

  it("keeps the sign of a negative amount and drops it from a zero", () => {
    expect(formatMicrosAmount(-2_500_000, "en")).toBe("-$2.50");
    expect(formatMicrosAmount(-1, "en")).toBe("$0.00");
  });

  it("formats numbers by language only, with no country", () => {
    expect(numberLocale("fr")).toBe("fr");
    expect(numberLocale("en")).toBe("en");
  });
});
