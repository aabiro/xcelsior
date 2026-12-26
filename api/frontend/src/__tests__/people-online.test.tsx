import { act, cleanup, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { BEAT_MS, SitePresence } from "@/components/SitePresence";
import { PeopleOnline, PeopleOnlineChip, POLL_MS } from "@/components/admin/people-online";

const mocks = vi.hoisted(() => ({
  auth: { user: null as null | Record<string, unknown>, loading: false },
  fetchAdminOnline: vi.fn(),
}));
vi.mock("@/lib/auth", () => ({ useAuth: () => mocks.auth }));
vi.mock("@/lib/locale", () => ({ useLocale: () => ({ t: () => "People online" }) }));
vi.mock("@/lib/api", () => ({ fetchAdminOnline: mocks.fetchAdminOnline }));

let visibility: DocumentVisibilityState = "visible";
const fetchMock = vi.fn(async () => new Response(null, { status: 204 }));

beforeEach(() => {
  vi.useFakeTimers();
  visibility = "visible";
  Object.defineProperty(document, "visibilityState", { configurable: true, get: () => visibility });
  vi.stubGlobal("fetch", fetchMock);
  fetchMock.mockClear();
  mocks.fetchAdminOnline.mockReset();
  mocks.auth = { user: null, loading: false };
});
afterEach(() => {
  cleanup();
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

describe("an open page reports itself", () => {
  it("reports at once and then on the clock, for a signed-out visitor", () => {
    render(<SitePresence />);
    expect(fetchMock).toHaveBeenCalledWith("/api/presence/beat", { method: "POST", credentials: "include" });
    vi.advanceTimersByTime(BEAT_MS * 2);
    expect(fetchMock).toHaveBeenCalledTimes(3);
  });

  it("stops while the tab is hidden and starts again when it is shown", () => {
    render(<SitePresence />);
    visibility = "hidden";
    document.dispatchEvent(new Event("visibilitychange"));
    vi.advanceTimersByTime(BEAT_MS * 4);
    expect(fetchMock).toHaveBeenCalledTimes(1);
    visibility = "visible";
    document.dispatchEvent(new Event("visibilitychange"));
    expect(fetchMock).toHaveBeenCalledTimes(2);
  });

  it.each([
    [{ user: { is_admin: true }, loading: false }],
    [{ user: { role: "admin" }, loading: false }],
    [{ user: null, loading: true }],
  ])("stays silent for an admin, and until it knows who is there", (auth) => {
    mocks.auth = auth;
    render(<SitePresence />);
    vi.advanceTimersByTime(BEAT_MS * 2);
    expect(fetchMock).not.toHaveBeenCalled();
  });
});

describe("the admin figure", () => {
  const settle = (ms = 0) => act(async () => { await vi.advanceTimersByTimeAsync(ms); });

  it("follows the count without a refresh", async () => {
    mocks.fetchAdminOnline.mockResolvedValueOnce({ status: "ok", online: 3 });
    mocks.fetchAdminOnline.mockResolvedValue({ status: "ok", online: 7 });
    render(<PeopleOnline />);
    await settle();
    expect(screen.getByText("3")).toBeInTheDocument();
    await settle(POLL_MS);
    expect(screen.getByText("7")).toBeInTheDocument();
  });

  it("shows an empty site as 0 and an unreadable count as unavailable", async () => {
    mocks.fetchAdminOnline.mockResolvedValueOnce({ status: "ok", online: 0 });
    mocks.fetchAdminOnline.mockResolvedValue({ status: "unavailable", online: null });
    render(<PeopleOnline />);
    await settle();
    expect(screen.getByText("0")).toBeInTheDocument();
    await settle(POLL_MS);
    expect(screen.getByText("Unavailable")).toBeInTheDocument();
    expect(screen.queryByText("0")).toBeNull();
  });

  it("shows the same number in the top bar from one request", async () => {
    mocks.fetchAdminOnline.mockResolvedValue({ status: "ok", online: 4 });
    render(<><PeopleOnlineChip /><PeopleOnline /></>);
    await settle();
    expect(screen.getByRole("status", { name: "People online: 4" })).toBeInTheDocument();
    expect(screen.getAllByText("4")).toHaveLength(2);
    expect(mocks.fetchAdminOnline).toHaveBeenCalledTimes(1);
  });

  it("draws nothing for an address that is not on the whitelist", async () => {
    mocks.fetchAdminOnline.mockRejectedValue(Object.assign(new Error("Forbidden"), { status: 403 }));
    const { container } = render(<><PeopleOnlineChip /><PeopleOnline /></>);
    await settle();
    expect(container).toBeEmptyDOMElement();
  });
});
