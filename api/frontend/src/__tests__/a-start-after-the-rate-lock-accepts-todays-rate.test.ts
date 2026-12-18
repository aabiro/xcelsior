import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { ApiError, fetchStartQuote, rateNotAccepted, startInstance, type StartQuote } from "@/lib/api";

const quote: StartQuote = {
  job_id: "job-1",
  locked: false,
  lock_ends_at: "2026-12-25T14:00:00+00:00",
  rate_micros_per_gpu_hour: 600_000,
  gpu_count: 2,
  hourly_micros: 1_200_000,
  book_version: 9,
  requires_acceptance: true,
};
const fetchMock = vi.fn();
const json = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });

describe("a start after the 7-day rate lock", () => {
  beforeEach(() => {
    fetchMock.mockReset().mockImplementation(async () => json({ ok: true, quote }));
    vi.stubGlobal("fetch", fetchMock);
  });
  afterEach(() => vi.unstubAllGlobals());

  it("reads the quote before starting", async () => {
    expect(await fetchStartQuote("job-1")).toEqual(quote);
    expect(fetchMock.mock.calls[0][0]).toBe("/instances/job-1/start-quote");
  });

  it("sends the accepted rate with the start, and nothing for a locked start", async () => {
    await startInstance("job-1", 600_000);
    await startInstance("job-1");
    const [accepted, locked] = fetchMock.mock.calls.map(([, init]) => init as RequestInit);
    expect(accepted.method).toBe("POST");
    expect(JSON.parse(String(accepted.body))).toEqual({ accept_rate_micros: 600_000 });
    expect(locked.body).toBeUndefined();
  });

  it("recognises the refusal that carries today's quote, and only that one", () => {
    const refused = new ApiError(409, "lock ended", {
      ok: false,
      error: { code: "rate_not_accepted", message: "lock ended", quote },
    });
    expect(rateNotAccepted(refused)).toEqual(quote);
    expect(rateNotAccepted(new ApiError(409, "busy", { error: { code: "spend_cap_reached" } }))).toBeNull();
    expect(rateNotAccepted(new ApiError(402, "funds", {}))).toBeNull();
    expect(rateNotAccepted(new Error("network"))).toBeNull();
  });
});
