/**
 * An instance says why it stopped, or when it will.
 *
 * A user tried SSH on an instance that had already reached its 10-minute
 * limit, and found another stopped "with no sign of why". get_instance now
 * carries a `state` sentence built from status, stop_reason and stopped_at,
 * plus the spending-limit runway while it runs.
 */
import { describe, expect, it } from "vitest";
import { instanceStateSentence } from "../../src/lib/instance-state.js";

const STOPPED_AT = Date.UTC(2026, 11, 8, 4, 58) / 1000;

describe("instanceStateSentence", () => {
  it("names the spending limit as the reason, with the time, and warns that SSH is closed", () => {
    const s = instanceStateSentence({ job_id: "cb609aa473b7", status: "stopped", stop_reason: "spend_cap", stopped_at: STOPPED_AT });
    expect(s).toBe(
      "Instance cb609aa473b7 is stopped since 04:58 UTC, because it reached its spending limit and stopped itself, as approved. " +
        "Its SSH port and terminal are closed. Tell the user this before they try to connect.",
    );
  });

  it.each([
    ["low_balance", /the wallet ran too low/],
    ["preempted", /spot instance/],
    ["some_new_reason", /because of some new reason/],
  ])("explains %s", (reason, sentence) => {
    expect(instanceStateSentence({ job_id: "j", status: "stopped", stop_reason: reason })).toMatch(sentence);
  });

  it("falls back to the error, and otherwise says where to look", () => {
    expect(instanceStateSentence({ job_id: "j", status: "failed", error_message: "image pull failed" })).toMatch(/because of an error: image pull failed/);
    expect(instanceStateSentence({ job_id: "j", status: "failed" })).toMatch(/gives no reason; get_instance_timeline and get_instance_logs/);
  });

  it("while running, adds when it stops itself", () => {
    expect(instanceStateSentence({ job_id: "j", status: "running" }, "CA$0.05 left, about 38 minutes.")).toBe(
      "Instance j is running. CA$0.05 left, about 38 minutes.",
    );
  });
});
