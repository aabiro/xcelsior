import { describe, expect, it } from "vitest";
import fixture from "./fixtures/billing-settings.json";
import {
  type SettingCatalogItem,
  bpToMultipleText,
  bpToPercentText,
  describeRange,
  dollarsToMicros,
  durationToSeconds,
  durationUnitOf,
  entryText,
  firstBrokenRange,
  formatDollars,
  formatDuration,
  formatMultiple,
  formatPercent,
  formatSetting,
  microsToDollarText,
  multipleToBp,
  parseEntry,
  percentToBp,
  ruleInWords,
} from "@/lib/pricing-settings";

// The catalog GET /api/admin/price-book/config sends, written from the code
// (api/scripts/write_settings_page_fixture.py; a Python test fails when it is stale).
const catalog = fixture.catalog as SettingCatalogItem[];
const item = (setting: string) => {
  const found = catalog.find((entry) => entry.setting === setting);
  if (!found) throw new Error(`${setting} is not in the catalog`);
  return found;
};
const parsed = (result: ReturnType<typeof dollarsToMicros>) => (result.ok ? result.value : result.error);

describe("text is read as the stored whole number, exactly or not at all", () => {
  it("reads dollars as micros", () => {
    expect(parsed(dollarsToMicros("20"))).toBe(20_000_000);
    expect(parsed(dollarsToMicros("0.025"))).toBe(25_000);
    expect(parsed(dollarsToMicros("$1,234.50"))).toBe(1_234_500_000);
    expect(parsed(dollarsToMicros("1,234,567"))).toBe(1_234_567_000_000);
    expect(parsed(dollarsToMicros(".5"))).toBe(500_000);
    expect(parsed(dollarsToMicros("10000"))).toBe(10_000_000_000);
  });

  it("refuses what is not a whole number of micros instead of rounding it", () => {
    expect(parsed(dollarsToMicros("0.0000001"))).toBe("Not a whole number of millionths of a dollar");
    expect(parsed(dollarsToMicros("0.1 + 0.2"))).toBe("Enter a number");
    // "12,50" is how many people write 12.50: it is never read as 1250.
    for (const typed of ["12,50", "1,5", "0,025", "1,2345", "1234,567", ",500", "1,234,5", "1.234,50", "1.5,000"]) {
      expect(parsed(dollarsToMicros(typed)), typed).toBe("Write cents after a point, such as 12.50");
    }
    expect(parsed(dollarsToMicros(""))).toBe("Enter a number");
    expect(parsed(dollarsToMicros("."))).toBe("Enter a number");
    expect(parsed(dollarsToMicros("99999999999999999999"))).toBe("Too large");
  });

  it("reads percentages and multiples as basis points", () => {
    expect(parsed(percentToBp("20"))).toBe(2_000);
    expect(parsed(percentToBp("12.5%"))).toBe(1_250);
    expect(parsed(percentToBp("0.01"))).toBe(1);
    expect(parsed(percentToBp("0.005"))).toBe("Not a whole number of hundredths of a percent");
    expect(parsed(multipleToBp("1.5"))).toBe(15_000);
    expect(parsed(multipleToBp("3x"))).toBe(30_000);
    expect(parsed(multipleToBp("1.2×"))).toBe(12_000);
    expect(parsed(multipleToBp("1.00005"))).toBe("Not a whole number of ten-thousandths");
  });

  it("reads durations as seconds", () => {
    expect(parsed(durationToSeconds("7", "days"))).toBe(604_800);
    expect(parsed(durationToSeconds("1.5", "days"))).toBe(129_600);
    expect(parsed(durationToSeconds("0.5", "seconds"))).toBe("Not a whole number of seconds");
  });

  it("writes every value of the real config back to the same number", () => {
    const config = fixture.config as Record<string, unknown>;
    let checked = 0;
    for (const entry of catalog) {
      const value = config[entry.setting];
      const values = typeof value === "number" ? [value] : value && typeof value === "object" ? Object.values(value as Record<string, number>) : [];
      for (const number of values) {
        // A duration's field is in the largest whole unit (604800 seconds is "7" days).
        const unit = entry.edited_as === "duration" ? durationUnitOf(number) : undefined;
        expect(parsed(parseEntry(entry.edited_as, entryText(entry.edited_as, number), unit))).toBe(number);
        checked += 1;
      }
    }
    expect(checked).toBeGreaterThan(25);
  });

  it("round-trips the boundaries of money, percentages and multiples", () => {
    for (const micros of [1, 9, 10, 25_000, 30_000, 12_000_000, 20_000_000, 10_000_000_000]) {
      expect(parsed(dollarsToMicros(microsToDollarText(micros)))).toBe(micros);
    }
    for (const bp of [0, 1, 99, 100, 1_250, 9_999, 10_000]) {
      expect(parsed(percentToBp(bpToPercentText(bp)))).toBe(bp);
      expect(parsed(multipleToBp(bpToMultipleText(bp)))).toBe(bp);
    }
  });
});

describe("values read in plain units", () => {
  it("formats money, percentages, multiples and durations", () => {
    expect(formatDollars(10_000_000_000)).toBe("$10,000.00");
    expect(formatDollars(30_000)).toBe("$0.03");
    expect(formatPercent(2_000)).toBe("20%");
    expect(formatMultiple(15_000)).toBe("1.5×");
    expect(formatDuration(604_800)).toBe("7 days");
    expect(formatDuration(3_600)).toBe("1 hour");
    expect(formatSetting("switch", true)).toBe("On");
    expect(formatSetting("multiple_table", { community: 8_000, standard: 10_000 })).toBe("community 0.8×, standard 1×");
  });
});

describe("each setting's allowed values come from the rules the server enforces", () => {
  it("shows the smallest withdrawal's owner range in whole cents", () => {
    expect(describeRange(item("payout_minimum_micros"))).toBe("$12.00 to $20.00, in steps of $0.01");
  });

  it("shows the largest top-up as the smallest top-up's ceiling: a bigint column's real limit", () => {
    expect(describeRange(item("min_credit_purchase_micros"))).toBe("$0.01 to $10,000.00, in steps of $0.01");
  });

  it("leaves out a bound that is only an integer column's limit", () => {
    expect(describeRange(item("failure_credit_hours"))).toBe("at least 0 hours");
    expect(describeRange(item("zero_balance_hold_s"))).toBe("at least 1 day, in steps of 1 day");
    expect(describeRange(item("payout_review_multiple_bp"))).toBe("at least 1×");
  });

  it("shows each ladder level's take, and nothing for a setting guarded only by a check", () => {
    for (const level of ["operator", "veteran", "elite", "zenith"]) {
      expect(describeRange(item("take_ladder_bp"), level)).toBe("0.01% to 99.99%");
    }
    expect(describeRange(item("multipliers_bp"))).toBeNull();
    expect(describeRange(item("take_ladder_on"))).toBeNull();
  });

  it("names the first range a value breaks, in the server's order and words", () => {
    const minimum = item("payout_minimum_micros");
    expect(firstBrokenRange(minimum, 25_000_000)?.says).toMatch(/^payout_minimum_micros is from \$12 to \$20/);
    expect(firstBrokenRange(minimum, 15_000_001)?.says).toBe("payout_minimum_micros is whole cents");
    expect(firstBrokenRange(minimum, 15_000_000)).toBeNull();
    expect(firstBrokenRange(item("take_ladder_bp"), 10_000, "elite")?.says).toBe(
      "the elite take must be a whole number of basis points above 0 and below 10000",
    );
  });

  it("puts labels in place of config names in a rule's words", () => {
    const labels = Object.fromEntries(catalog.map((entry) => [entry.setting, entry.label]));
    const says = item("quiet_below_bp").rules.find((rule) => rule.check)!.says;
    expect(ruleInWords(says, labels)).toBe(`"${labels.quiet_below_bp}" is below "${labels.busy_above_bp}", which is at most 10000`);
  });
});
