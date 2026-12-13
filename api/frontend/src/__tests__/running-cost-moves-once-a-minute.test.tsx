import { act, renderHook } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { MONEY_REFRESH_MS, useSteadyValue } from "@/hooks/useSteadyValue";

describe("a running cost on screen moves once a minute, not with every poll", () => {
  beforeEach(() => vi.useFakeTimers());
  afterEach(() => vi.useRealTimers());

  it("holds a live figure for a minute, then shows the latest one", () => {
    const { result, rerender } = renderHook(({ value }) => useSteadyValue(value), {
      initialProps: { value: 1.0 },
    });
    // Five-second polls bring new figures; none shows before the minute.
    for (let i = 1; i <= 11; i++) {
      act(() => vi.advanceTimersByTime(5_000));
      rerender({ value: 1.0 + i / 100 });
      expect(result.current).toBe(1.0);
    }
    act(() => vi.advanceTimersByTime(5_000));
    expect(result.current).toBe(1.11);
  });

  it("shows the first real figure at once, after loading", () => {
    const { result, rerender } = renderHook(
      ({ value }: { value: number | undefined }) => useSteadyValue(value),
      { initialProps: { value: undefined as number | undefined } },
    );
    rerender({ value: 4.2 });
    act(() => vi.advanceTimersByTime(0));
    expect(result.current).toBe(4.2);
  });

  it("shows the true figure at once when the run is no longer live", () => {
    const { result, rerender } = renderHook(
      ({ value, live }) => useSteadyValue(value, { live }),
      { initialProps: { value: 2.0, live: true } },
    );
    rerender({ value: 2.5, live: true });
    expect(result.current).toBe(2.0);
    rerender({ value: 2.6, live: false });
    expect(result.current).toBe(2.6);
  });

  it("uses one minute", () => {
    expect(MONEY_REFRESH_MS).toBe(60_000);
  });
});
