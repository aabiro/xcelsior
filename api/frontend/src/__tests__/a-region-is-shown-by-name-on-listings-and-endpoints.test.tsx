import { render as rtlRender, screen } from "@testing-library/react";
import type { ReactElement } from "react";
import { describe, expect, it, vi } from "vitest";
import { LocaleProvider } from "@/lib/locale";
import type { MarketplaceListing, ServerlessEndpoint } from "@/lib/api";

// A region is stored as a code ("ca-on"). The marketplace card and the
// serverless endpoint views printed the code; renters read it by name.

vi.mock("next/navigation", () => ({
  useRouter: () => ({ push: vi.fn(), replace: vi.fn() }),
  usePathname: () => "/dashboard/marketplace",
}));

vi.mock("@/lib/api", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/lib/api")>()),
  apiFetch: vi.fn(async (path: string) => {
    const country = new URL(path, "https://x.test").searchParams.get("country");
    const names: Record<string, { code: string; name: string }[]> = {
      CA: [{ code: "ON", name: "Ontario" }],
      US: [{ code: "OR", name: "Oregon" }],
    };
    return { subdivisions: names[country ?? ""] ?? [] };
  }),
}));

import { ListingCard } from "@/components/marketplace/listing-card";
import { ServerlessOverview } from "@/features/serverless/serverless-overview";

function render(ui: ReactElement) {
  return rtlRender(ui, { wrapper: LocaleProvider });
}

describe("a region is shown by name", () => {
  it("on a marketplace card, never as its code", async () => {
    const listing = {
      host_id: "h", gpu_model: "RTX 3060", vram_gb: 12, price_per_hour_cad: 0.12, status: "active", region: "ca-on",
    } as MarketplaceListing;
    render(<ListingCard listing={listing} onClick={() => {}} />);
    expect(await screen.findByText("Ontario, Canada")).toBeInTheDocument();
    expect(screen.queryByText("ca-on")).toBeNull();
  });

  it("in a serverless endpoint's overview", async () => {
    const endpoint = {
      endpoint_id: "ep_1", name: "chat", region: "us-or", min_workers: 0, max_workers: 2, gpu_count: 1, gpu_type: "L4", status: "ready",
    } as unknown as ServerlessEndpoint;
    render(<ServerlessOverview endpoint={endpoint} metrics={null} />);
    expect(await screen.findByText("Oregon, United States")).toBeInTheDocument();
    expect(screen.queryByText("us-or")).toBeNull();
  });
});
