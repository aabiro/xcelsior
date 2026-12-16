import React from "react";
import { describe, it, expect, vi } from "vitest";
import { render, screen } from "@testing-library/react";

// framer-motion's in-view animation needs an IntersectionObserver, which jsdom
// does not have. The animation is not what this file checks.
vi.stubGlobal(
  "IntersectionObserver",
  class {
    observe() {}
    unobserve() {}
    disconnect() {}
    takeRecords() {
      return [];
    }
  },
);
import { PlatformPulseOverview } from "@/app/(dashboard)/dashboard/analytics/analytics-empty-states";

describe("the platform pulse", () => {
  it("shows the marketplace without a spot rate: every GPU has one published on-demand rate", () => {
    render(
      <PlatformPulseOverview
        marketplaceStats={{ total_offers: 3, total_gpus: 5, avg_price: 0.4 }}
        walletBalance={12.5}
        leaderboardCount={2}
        gpuModelsAvailable={2}
      />,
    );
    expect(screen.getByText("Platform pulse")).toBeInTheDocument();
    expect(screen.getByText("5")).toBeInTheDocument();
    expect(document.body.textContent).not.toMatch(/spot/i);
  });
});
