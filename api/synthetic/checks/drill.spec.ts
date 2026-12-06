/**
 * drill — a check that fails on purpose, to prove the alert path end to end.
 *
 * Runs only when SYNTHETIC_DRILL is set (the workflow's manual `drill` input):
 * "fail" makes it fail, "pass" makes it pass. Two failing drill runs send one
 * DOWN alert; two passing ones send one RECOVERED. Scheduled runs never touch it.
 */
import { test, expect } from "@playwright/test";
import { settings } from "../lib/env";

test("the alert drill check", async () => {
  test.skip(!settings.drill, "not a drill run");
  expect(settings.drill, "deliberate failure: this is the alert drill, not an outage").toBe("pass");
});
