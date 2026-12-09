import { act, renderHook, waitFor } from "@testing-library/react";
import { describe, expect, it, vi, beforeEach } from "vitest";

/**
 * `/api/stream` sends every event with a name (`event: job_status`). A browser
 * hands a named event only to a listener registered for that name, never to
 * `onmessage`, so the hook has to subscribe by name or no live update arrives.
 */

class FakeEventSource {
  static last: FakeEventSource | null = null;
  onopen: (() => void) | null = null;
  onmessage: ((e: MessageEvent<string>) => void) | null = null;
  onerror: (() => void) | null = null;
  listeners = new Map<string, ((e: MessageEvent<string>) => void)[]>();
  closed = false;
  constructor() {
    FakeEventSource.last = this;
  }
  addEventListener(type: string, fn: (e: MessageEvent<string>) => void) {
    this.listeners.set(type, [...(this.listeners.get(type) ?? []), fn]);
  }
  close() {
    this.closed = true;
  }
  /** What the browser does with a frame: named ones go to their listeners only. */
  emit(name: string | null, data: unknown, id = "") {
    const e = { data: JSON.stringify(data), lastEventId: id } as MessageEvent<string>;
    if (name === null) this.onmessage?.(e);
    else for (const fn of this.listeners.get(name) ?? []) fn(e);
  }
}

vi.mock("@/lib/api", () => ({
  createEventSource: () => new FakeEventSource(),
  isEventStreamAvailable: () => Promise.resolve(true),
}));

import { useEventStream } from "@/hooks/useEventStream";

beforeEach(() => {
  FakeEventSource.last = null;
});

describe("the live-updates hook", () => {
  it("hears a named event it subscribed to, with the payload as sent", async () => {
    const onEvent = vi.fn();
    renderHook(() => useEventStream({ eventTypes: ["job_status"], onEvent }));
    await waitFor(() => expect(FakeEventSource.last).not.toBeNull());

    act(() => FakeEventSource.last!.emit("job_status", { job_id: "j1", status: "running" }));

    expect(onEvent).toHaveBeenCalledWith("job_status", { job_id: "j1", status: "running" });
  });

  it("does not hear a named event it did not subscribe to", async () => {
    const onEvent = vi.fn();
    renderHook(() => useEventStream({ eventTypes: ["job_status"], onEvent }));
    await waitFor(() => expect(FakeEventSource.last).not.toBeNull());

    act(() => FakeEventSource.last!.emit("host_update", { host_id: "h1" }));

    expect(onEvent).not.toHaveBeenCalled();
  });

  it("still hears an unnamed event whose envelope names a subscribed type", async () => {
    const onEvent = vi.fn();
    renderHook(() => useEventStream({ eventTypes: ["job_status"], onEvent }));
    await waitFor(() => expect(FakeEventSource.last).not.toBeNull());

    act(() => FakeEventSource.last!.emit(null, { event: "job_status", data: { job_id: "j2" } }));

    expect(onEvent).toHaveBeenCalledWith("job_status", { job_id: "j2" });
  });

  it("closes its connection when the page leaves", async () => {
    const { unmount } = renderHook(() => useEventStream({ eventTypes: ["job_status"] }));
    await waitFor(() => expect(FakeEventSource.last).not.toBeNull());
    const es = FakeEventSource.last!;

    unmount();

    expect(es.closed).toBe(true);
  });
});
