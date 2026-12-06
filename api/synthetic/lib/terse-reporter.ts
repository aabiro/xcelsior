/**
 * The console reporter for public CI logs: one line per test with its check
 * and outcome, and nothing from the failure itself. Error messages carry
 * response excerpts, ids and balances; they go to Telegram and the alert
 * ledger (private), never to a log anyone on the internet can read.
 */
import type { FullResult, Reporter, TestCase, TestResult } from "@playwright/test/reporter";
import { basename } from "node:path";

export default class TerseReporter implements Reporter {
  private counts: Record<string, number> = {};

  onTestEnd(test: TestCase, result: TestResult): void {
    const check = basename(test.location.file).replace(/\.(spec|setup)\.ts$/, "");
    const retry = result.retry ? ` (retry ${result.retry})` : "";
    this.counts[result.status] = (this.counts[result.status] ?? 0) + 1;
    console.log(`${result.status.padEnd(8)} ${check}: ${test.title}${retry} [${Math.round(result.duration / 1000)} s]`);
  }

  onEnd(result: FullResult): void {
    const summary = Object.entries(this.counts)
      .map(([status, n]) => `${n} ${status}`)
      .join(", ");
    console.log(`\n${result.status}: ${summary || "no tests ran"}. Details are in the private alert channels.`);
  }

  printsToStdio(): boolean {
    return true;
  }
}
