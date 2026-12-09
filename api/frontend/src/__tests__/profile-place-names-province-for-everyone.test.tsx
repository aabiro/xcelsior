import { renderHook } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

vi.mock("@/features/serverless/region-names", () => ({
  useSubdivisionNames: () => ({ "CA-QC": "Québec" }),
  subdivisionName: (code: string, names: Record<string, string>) => names[code] ?? code,
}));

import { usePlace } from "@/features/profile/AboutSection";

describe("a profile names where its host is, country first", () => {
  it("names the province to a signed-out visitor from the profile itself", () => {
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
