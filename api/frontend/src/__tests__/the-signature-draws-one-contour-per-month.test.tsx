import { describe, it, expect } from "vitest";
import { render, screen } from "@testing-library/react";
import { SignatureArt, signaturePaths, weeklyHours } from "@/features/profile/record";

/** The mean distance of a ring's points from the centre (150, 150) is its base radius. */
function radius(d: string): number {
  const nums = d.match(/-?\d+(\.\d+)?/g)!.map(Number);
  let sum = 0;
  for (let i = 0; i < nums.length; i += 2) sum += Math.hypot(nums[i] - 150, nums[i + 1] - 150);
  return sum / (nums.length / 2);
}

describe("the signature art", () => {
  it("draws one closed contour per month hosted", () => {
    const months = [120, 300, 0, 450, 610, 280, 700];
    const paths = signaturePaths(months, "host", "kestrel");
    expect(paths).toHaveLength(months.length);
    paths.forEach((p) => expect(p.d.trim().endsWith("Z")).toBe(true));

    render(<SignatureArt values={months} variant="host" seed="kestrel" />);
    expect(screen.getByTestId("signature-art").querySelectorAll("path")).toHaveLength(months.length);
  });

  it("draws one contour per week on a partner's card", () => {
    const weeks = [40, 90, 130, 80];
    expect(signaturePaths(weeks, "partner")).toHaveLength(weeks.length);
  });

  it("draws nothing for a host with no months yet", () => {
    expect(signaturePaths([], "host")).toHaveLength(0);
    expect(signaturePaths([], "partner")).toHaveLength(0);
  });

  it("tightens the rings so a long-standing host's outer ring sits where the design's ninth ring does", () => {
    const design = signaturePaths(Array.from({ length: 9 }, () => 100), "host", "kestrel");
    const long = signaturePaths(Array.from({ length: 40 }, () => 100), "host", "kestrel");
    expect(long).toHaveLength(40);
    expect(radius(design[0].d)).toBeCloseTo(58, 0);
    expect(radius(design[8].d)).toBeCloseTo(142, 0);
    expect(radius(long[39].d)).toBeCloseTo(142, 0);
  });

  it("sums a partner's days into weeks, from the first week with hours", () => {
    const days = Array.from({ length: 21 }, (_, i) => ({ hours: i < 7 ? 0 : i < 14 ? 1 : 2, paused: false }));
    expect(weeklyHours(days)).toEqual([7, 14]);
  });
});
