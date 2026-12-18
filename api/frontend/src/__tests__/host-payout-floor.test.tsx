import { describe, expect, it, vi, beforeEach } from "vitest";
import { render, screen, fireEvent, waitFor } from "@testing-library/react";

vi.mock("next/navigation", () => ({
  usePathname: () => "/dashboard/hosts/h1",
  useRouter: () => ({ push: vi.fn(), replace: vi.fn(), refresh: vi.fn() }),
  useSearchParams: () => new URLSearchParams(),
}));

const fetchHostPayoutFloor = vi.fn();
const setHostPayoutFloor = vi.fn();
vi.mock("@/lib/api", () => ({
  fetchHostPayoutFloor: (...args: unknown[]) => fetchHostPayoutFloor(...args),
  setHostPayoutFloor: (...args: unknown[]) => setHostPayoutFloor(...args),
}));

import { HostPayoutFloorCard, floorInputToMicros } from "@/components/hosts/host-payout-floor";
import { LocaleProvider } from "@/lib/locale";

const card = () => render(<LocaleProvider><HostPayoutFloorCard hostId="h1" /></LocaleProvider>);

const view = (over: Record<string, unknown> = {}) => ({
  ok: true,
  host_id: "h1",
  payout_floor_micros: null,
  payout_micros_per_gpu_hour: 392_000,
  offered: true,
  next_publish_at: "2026-12-19T14:00:00+00:00",
  ...over,
});

describe("a host's payout floor", () => {
  beforeEach(() => {
    fetchHostPayoutFloor.mockReset();
    setHostPayoutFloor.mockReset();
  });

  it("reads a floor in dollars and cents, and refuses anything finer", () => {
    expect(floorInputToMicros("")).toBeNull();
    expect(floorInputToMicros("0.45")).toBe(450_000);
    expect(floorInputToMicros("0,45")).toBe(450_000);
    expect(floorInputToMicros("2")).toBe(2_000_000);
    expect(floorInputToMicros("0.455")).toBeNaN();
    expect(floorInputToMicros("0")).toBeNaN();
    expect(floorInputToMicros("-1")).toBeNaN();
  });

  it("shows today's payout and saves the floor the owner enters", async () => {
    fetchHostPayoutFloor.mockResolvedValue(view());
    setHostPayoutFloor.mockResolvedValue(view({ payout_floor_micros: 450_000, offered: false }));
    card();

    expect(await screen.findByTestId("host-payout-today")).toHaveTextContent("$0.392/hr");
    expect(screen.getByTestId("host-floor-status")).toHaveTextContent("Offered to renters");

    fireEvent.change(screen.getByPlaceholderText("0.00"), { target: { value: "0.45" } });
    fireEvent.click(screen.getByRole("button", { name: "Save floor" }));
    await waitFor(() => expect(setHostPayoutFloor).toHaveBeenCalledWith("h1", 450_000));
    expect(await screen.findByText(/Not offered: today's payout is under your floor/)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Remove floor" })).toBeInTheDocument();
  });

  it("does not send a floor that is not whole cents", async () => {
    fetchHostPayoutFloor.mockResolvedValue(view());
    card();
    await screen.findByTestId("host-payout-today");
    fireEvent.change(screen.getByPlaceholderText("0.00"), { target: { value: "0.455" } });
    expect(screen.getByRole("button", { name: "Save floor" })).toBeDisabled();
    expect(setHostPayoutFloor).not.toHaveBeenCalled();
  });
});
