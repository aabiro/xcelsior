import { renderHook } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

vi.mock("@/features/serverless/region-names", () => ({
  useSubdivisionNames: () => ({ "CA-QC": "Québec" }),
  subdivisionName: (code: string, names: Record<string, string>) => names[code] ?? code,
}));

import { usePlace } from "@/features/profile/AboutSection";

describe("a profile names where its host is, country first", () => {
  it("names the region to a signed-out visitor in any country", () => {
    const de = renderHook(() =>
      usePlace({ country: "DE", subdivision: "BY", subdivision_name: "Bayern" }, false, "en"),
    );
    expect(de.result.current).toMatch(/ · Bayern$/);
    const jp = renderHook(() =>
      usePlace({ country: "JP", subdivision: "13", subdivision_name: "Tokyo" }, false, "en"),
    );
    expect(jp.result.current).toMatch(/ · Tokyo$/);
  });

  it("names the region to a signed-out visitor from the profile itself", () => {
    const { result } = renderHook(() =>
      usePlace({ country: "CA", subdivision: "ON", subdivision_name: "Ontario" }, false, "en"),
    );
    expect(result.current).toMatch(/Canada · Ontario$/);
  });

  it("prefers the catalog's name in the page's language for a signed-in viewer", () => {
    const { result } = renderHook(() =>
      usePlace({ country: "CA", subdivision: "QC", subdivision_name: "Quebec" }, true, "fr"),
    );
    expect(result.current).toMatch(/· Québec$/);
  });

  it("never shows a bare code when no name is known", () => {
    const { result } = renderHook(() => usePlace({ country: "CA", subdivision: "ON" }, false, "en"));
    expect(result.current).not.toMatch(/ON/);
  });
});
