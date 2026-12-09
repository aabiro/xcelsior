import { act, renderHook, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";

/**
 * Every live listener in a tab (notifications, the messages badge, the page)
 * shares one connection to /api/stream, and still hears its own named events.
 */

class FakeEventSource {
  static opened: FakeEventSource[] = [];
  onopen: (() => void) | null = null;
  onmessage: ((e: MessageEvent<string>) => void) | null = null;
  onerror: (() => void) | null = null;
  listeners = new Map<string, ((e: MessageEvent<string>) => void)[]>();
  closed = false;
  constructor(public url: string) {
    FakeEventSource.opened.push(this);
  }
  addEventListener(type: string, fn: (e: MessageEvent<string>) => void) {
    this.listeners.set(type, [...(this.listeners.get(type) ?? []), fn]);
  }
  close() {
    this.closed = true;
  }
  emit(name: string, data: unknown) {
    const e = { data: JSON.stringify(data), lastEventId: "" } as MessageEvent<string>;
    for (const fn of this.listeners.get(name) ?? []) fn(e);
  }
}

vi.mock("@/lib/api", () => ({
  createEventSource: (url: string) => new FakeEventSource(url),
  isEventStreamAvailable: () => Promise.resolve(true),
}));

import { useEventStream } from "@/hooks/useEventStream";
import { useMessageEvents } from "@/features/messages/live";

beforeEach(() => {
  FakeEventSource.opened = [];
});

describe("the dashboard's live updates", () => {
  it("open one connection for every listener on the page", async () => {
    const jobs = vi.fn();
    const hosts = vi.fn();
    const dms = vi.fn();
    renderHook(() => {
      useEventStream({ eventTypes: ["job_status"], onEvent: jobs });
      useEventStream({ eventTypes: ["host_update"], onEvent: hosts });
      useMessageEvents(dms);
    });
    await waitFor(() => expect(FakeEventSource.opened).toHaveLength(1));
    const es = FakeEventSource.opened[0];

    act(() => {
      es.emit("job_status", { job_id: "j1" });
      es.emit("host_update", { host_id: "h1" });
      es.emit("dm.message", { conversation_id: "c1" });
    });

    expect(FakeEventSource.opened).toHaveLength(1);
    expect(jobs).toHaveBeenCalledWith("job_status", { job_id: "j1" });
    expect(jobs).toHaveBeenCalledTimes(1);
    expect(hosts).toHaveBeenCalledWith("host_update", { host_id: "h1" });
    expect(hosts).toHaveBeenCalledTimes(1);
    expect(dms).toHaveBeenCalledWith("dm.message", { conversation_id: "c1" });
  });

  it("keep the connection while any listener remains and close it with the last", async () => {
    const first = renderHook(() => useEventStream({ eventTypes: ["job_status"] }));
    const second = renderHook(() => useEventStream({ eventTypes: ["job_status"] }));
    await waitFor(() => expect(FakeEventSource.opened).toHaveLength(1));
    const es = FakeEventSource.opened[0];

    first.unmount();
    expect(es.closed).toBe(false);
    second.unmount();
    expect(es.closed).toBe(true);
  });

  it("report connected to a listener that joins an open connection", async () => {
    const first = renderHook(() => useEventStream({ eventTypes: ["job_status"] }));
    await waitFor(() => expect(FakeEventSource.opened).toHaveLength(1));
    act(() => FakeEventSource.opened[0].onopen?.());
    await waitFor(() => expect(first.result.current.status).toBe("connected"));

    const late = renderHook(() => useEventStream({ eventTypes: ["host_update"] }));
    expect(late.result.current.status).toBe("connected");
    expect(FakeEventSource.opened).toHaveLength(1);
  });
});
