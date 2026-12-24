import { curatePricingGpus, type PricingCardRow } from "@/lib/marketing-gpu";

/**
 * The pricing page's rows, its share image and its metadata all read the
 * published rate card (`/api/pricing/reference`, the researched per-GPU rates):
 * one on-demand rate per GPU model, the same on every host. Nothing here is
 * invented, and when the card cannot be read the page says so instead of
 * showing a stand-in list.
 *
 * Reserved rentals are not on sale yet, so the card carries no reserved rate
 * and the page shows none.
 */

const BACKEND = process.env.NEXT_PUBLIC_API_URL || process.env.INTERNAL_API_URL || "https://xcelsior.ca";

interface RateCardEntry {
  vram_gb?: number;
  base_rate_cad: number;
}

interface FleetRow {
  gpu_model: string;
  vram_gb: number;
  count_total?: number;
  count_available: number;
}

export interface PricingData {
  rows: PricingCardRow[];
  /** Models with at least one listed GPU in the live fleet, and how many are free now. */
  fleet: Record<string, number>;
  /**
   * When these rates were read from the price book (ISO 8601), or null when
   * the card could not be read. Search and answer engines use it to tell a
   * current price from a stale one.
   */
  readAt: string | null;
}

async function fetchJson<T>(path: string, revalidate: number): Promise<T | null> {
  try {
    const res = await fetch(`${BACKEND}${path}`, { next: { revalidate }, signal: AbortSignal.timeout(5000) });
    return res.ok ? ((await res.json()) as T) : null;
  } catch {
    return null;
  }
}

export async function loadPricing(max = 10): Promise<PricingData> {
  const [card, available] = await Promise.all([
    fetchJson<{ pricing?: Record<string, RateCardEntry> }>("/api/pricing/reference", 3600),
    fetchJson<{ inventory?: FleetRow[]; gpus?: FleetRow[] }>("/api/v2/gpu/available", 300),
  ]);

  const fleet: Record<string, number> = {};
  for (const gpu of available?.inventory?.length ? available.inventory : available?.gpus || []) {
    if ((gpu.count_total ?? gpu.count_available) <= 0) continue;
    fleet[gpu.gpu_model] = (fleet[gpu.gpu_model] ?? 0) + Math.max(0, gpu.count_available);
  }

  const all: PricingCardRow[] = Object.entries(card?.pricing || {})
    // The table and calculator may quote only hardware someone actually lists,
    // including busy inventory. A published price is not fleet capacity.
    .filter(([model]) => Object.hasOwn(fleet, model))
    // A row needs its published rate and its memory; neither is guessed.
    .filter(([, rate]) => rate.base_rate_cad > 0 && (rate.vram_gb ?? 0) > 0)
    .map(([model, rate]) => ({
      model,
      vram: rate.vram_gb as number,
      onDemand: rate.base_rate_cad,
    }));

  // GPUs a renter can take today are always listed, whatever the marquee order.
  const rows = curatePricingGpus(all, max, Object.keys(fleet));
  const readAt = card?.pricing && Object.keys(card.pricing).length ? new Date().toISOString() : null;
  return { rows, fleet, readAt };
}
