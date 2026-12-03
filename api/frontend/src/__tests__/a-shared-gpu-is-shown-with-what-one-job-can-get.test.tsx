import { render as rtlRender, screen } from "@testing-library/react";
import type { ReactElement } from "react";
import { describe, expect, it, vi } from "vitest";
import { LocaleProvider } from "@/lib/locale";
import en from "@/lib/i18n/en";
import { ListingCard } from "@/components/marketplace/listing-card";
import { deployGpuOptions } from "@/features/serverless/gpu-options";
import { deployGpuLabel } from "@/features/serverless/gpu-picker";
import type { MarketplaceListing } from "@/lib/api";

vi.mock("next/navigation", () => ({
  useRouter: () => ({ push: vi.fn(), replace: vi.fn() }),
  usePathname: () => "/dashboard/marketplace",
}));

// A host that shares its GPU with its own work (api/docs/shared-gpu-scheduler.md)
// grants one job at most placeable_vram_gb, and placement refuses a job that
// asks for more. Showing only the card's size sold 12 GB that no job could get.

function render(ui: ReactElement) {
  return rtlRender(ui, { wrapper: LocaleProvider });
}

function t(key: string, vars: Record<string, string | number> = {}) {
  return Object.entries(vars).reduce((s, [k, v]) => s.replace(`{${k}}`, String(v)), en[key] ?? key);
}

const listing = (extra: Partial<MarketplaceListing>): MarketplaceListing => ({
  host_id: "h",
  gpu_model: "RTX 3060",
  vram_gb: 12,
  price_per_hour_cad: 0.12,
  status: "active",
  region: "Ontario, Canada",
  ...extra,
});

describe("a shared GPU", () => {
  it("is listed with what one job can get, and not as an exclusive whole GPU", () => {
    render(<ListingCard listing={listing({ placeable_vram_gb: 4.6 })} onClick={() => {}} />);
    expect(screen.getByText(/4\.6 of 12 GB per job/)).toBeInTheDocument();
    expect(screen.getByText(/Shared with the host's own work: up to 4\.6 GB/)).toBeInTheDocument();
    expect(screen.queryByText(en["dash.gpu_contract.whole"])).toBeNull();
  });

  it("leaves a GPU its host does not share as a whole card", () => {
    render(<ListingCard listing={listing({ placeable_vram_gb: 12 })} onClick={() => {}} />);
    expect(screen.getByText(/12GB/)).toBeInTheDocument();
    expect(screen.getByText(en["dash.gpu_contract.whole"])).toBeInTheDocument();
  });

  it("is offered to a serverless deploy with what one job can get", () => {
    const [option] = deployGpuOptions({
      gpus: [],
      inventory: [
        {
          gpu_model: "RTX 3060",
          vram_gb: 12,
          placeable_vram_gb: 4.6,
          region: "ca-on",
          province: "ON",
          count_total: 1,
          count_available: 1,
          count_allocated: 0,
          count_held: 0,
          count_unavailable: 0,
        },
      ],
    });
    expect(option).toMatchObject({ vramGb: 12, placeableVramGb: 4.6 });
    expect(deployGpuLabel(option, t)).toBe("RTX 3060 · 4.6 of 12 GB per job · 1 free");
  });

  it("keeps the card size for an API that does not send placeable VRAM", () => {
    const [option] = deployGpuOptions({
      gpus: [
        { gpu_model: "RTX 2060", vram_gb: 6, region: "ca-on", province: "ON", count_available: 1, price_per_hour_cad: 0.08 },
      ],
    });
    expect(option.placeableVramGb).toBe(6);
    expect(deployGpuLabel(option, t)).toBe("RTX 2060 · 6 GB · 1 free");
  });
});
