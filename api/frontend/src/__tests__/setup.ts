import "@testing-library/jest-dom/vitest";
import { afterEach } from "vitest";
import { forgetPages } from "@/lib/page-memory";

// Each test starts as a fresh page load: nothing a page remembered in an
// earlier test is painted in the next one.
afterEach(() => forgetPages());

// jsdom doesn't implement scrollIntoView
if (typeof Element !== "undefined") {
  Element.prototype.scrollIntoView = () => {};
}
