import { describe, it, expect, vi } from "vitest";
import { fireEvent, render, screen } from "@testing-library/react";
import { DashboardNav } from "@/components/nav/dashboard-nav";
import { canSeeHpcConsole, HPC_CONSOLE_USER_ID } from "@/lib/hpc-access";

vi.mock("next/navigation", () => ({ usePathname: () => "/dashboard" }));

function renderNav(showHpc: boolean) {
  return render(
    <DashboardNav
      collapsed={false}
      mobile={false}
      showServerless
      canAccessRole={() => true}
      t={(key) => key}
      mode="rent"
      showHpc={showHpc}
    />,
  );
}

function openCompute() {
  fireEvent.click(screen.getByRole("button", { name: "dash.nav.compute" }));
}

describe("the HPC / Slurm tab", () => {
  it("is allowed only for the owner account", () => {
    expect(canSeeHpcConsole({ user_id: HPC_CONSOLE_USER_ID })).toBe(true);
    expect(canSeeHpcConsole({ user_id: "user-someone-else" })).toBe(false);
    expect(canSeeHpcConsole(null)).toBe(false);
    expect(canSeeHpcConsole({})).toBe(false);
  });

  it("stays out of the sidebar for every other account, admin included", () => {
    renderNav(false);
    openCompute();
    expect(screen.queryByRole("link", { name: "dash.hpc" })).toBeNull();
  });

  it("shows in the sidebar for the owner account", () => {
    renderNav(true);
    openCompute();
    expect(screen.getByRole("link", { name: "dash.hpc" }).getAttribute("href")).toBe("/dashboard/hpc");
  });
});
