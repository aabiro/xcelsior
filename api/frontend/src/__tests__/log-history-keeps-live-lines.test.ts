import { describe, expect, it } from "vitest";
import { mergeLogs } from "@/components/ui/log-viewer";

describe("log history", () => {
  it("keeps a live line that the history response does not contain", () => {
    const history = [{ timestamp: "1", level: "info", message: "booted" }];
    const live = [{ timestamp: "2", level: "info", message: "still running" }];
    expect(mergeLogs(history, live).map((line) => line.message)).toEqual(["booted", "still running"]);
  });
});
