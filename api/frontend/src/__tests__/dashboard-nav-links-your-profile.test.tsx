import { describe, it, expect, vi } from "vitest";
import { render, screen } from "@testing-library/react";
import { DashboardNav } from "@/components/nav/dashboard-nav";

vi.mock("next/navigation", () => ({ usePathname: () => "/dashboard" }));
vi.mock("@/features/messages/MessagesNavIcon", () => ({ MessagesNavIcon: () => null }));

const nav = (profileHandle: string | null) => (
  <DashboardNav
    collapsed={false}
    mobile={false}
    showServerless
    canAccessRole={() => false}
    t={(key) => key}
    mode="rent"
    profileHandle={profileHandle}
  />
);

describe("the dashboard nav's profile link", () => {
  it("opens the person's public profile at /@handle", () => {
    render(nav("ada-gpu"));
    expect(screen.getByRole("link", { name: /dash\.settings\.tab_profile/ }).getAttribute("href")).toBe("/@ada-gpu");
  });

  it("sends someone without a handle to claim one, not to Settings", () => {
    render(nav(null));
    expect(screen.getByRole("link", { name: /dash\.settings\.tab_profile/ }).getAttribute("href")).toBe(
      "/onboarding/handle?redirect=%2Fdashboard",
    );
  });
});
