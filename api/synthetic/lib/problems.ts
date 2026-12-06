/**
 * Assert a check found nothing wrong, and name each thing it found in the
 * report as a `problem` annotation.
 *
 * The alerting (api/scripts/synthetic_alerts.py) reads them: a check that is
 * already down for one reason and then finds a new problem (a second route
 * open, a second page broken) sends a WORSE message, instead of the new
 * problem hiding behind the old one. So a problem should read the same from
 * run to run: the route, page or call, not a timing or a request id (the
 * alerting also blanks numbers of four digits or more, and timings).
 */
import { expect, test } from "@playwright/test";

const LIMIT = 50;

export function expectNone(problems: string[], message: string): void {
  for (const problem of problems.slice(0, LIMIT)) {
    test.info().annotations.push({ type: "problem", description: problem.slice(0, 300) });
  }
  expect(problems, message).toEqual([]);
}
