"use client";

import { Cpu, MapPin, ArrowRight } from "lucide-react";
import type { MarketplaceListing } from "@/lib/api";
import { SpotSavingsPill } from "@/components/spot/spot-surface";
import { EvidenceSummary, VerificationChip } from "@/components/hosts/host-evidence";
import { useLocale } from "@/lib/locale";
import { regionLabel, useSubdivisionNames } from "@/features/serverless/region-names";

interface ListingCardProps {
  listing: MarketplaceListing;
  onClick: () => void;
  /** Live spot rate from unified pricing API (CAD/hr). */
  spotRateCad?: number;
}

export function ListingCard({ listing, onClick, spotRateCad }: ListingCardProps) {
  const { t, locale } = useLocale();
  const regionNames = useSubdivisionNames(listing.region ? [listing.region] : []);
  const price = listing.price_per_hour_cad ?? listing.price_per_hour ?? 0;
  const spot = spotRateCad ?? null;
  const savingsPct =
    spot != null && spot > 0 && price > spot
      ? Math.round((1 - spot / price) * 100)
      : null;
  // A region is a code ("ca-on"); renters read it by name, country first ("Canada, Ontario").
  const region = listing.region ? regionLabel(listing.region, locale, regionNames) : "Global";
  const model = listing.gpu_model || "GPU";
  const placeable = listing.placeable_vram_gb;
  // A host that shares the card with its own work grants a job less than the
  // card, and runs its work beside the renter's: the card is not exclusive.
  const shared = placeable != null && listing.vram_gb > 0 && placeable < listing.vram_gb;
  const vram = !listing.vram_gb
    ? null
    : shared
      ? t("dash.gpu_contract.placeable_of", { free: placeable, total: listing.vram_gb })
      : `${listing.vram_gb}GB`;

  return (
    <button
      type="button"
      role="button"
      onClick={onClick}
      aria-label={`Launch ${model} in ${region} for $${price.toFixed(2)} per hour`}
      className="group relative flex w-full flex-col gap-3 rounded-xl border border-border/60 bg-surface p-6 text-left transition-all duration-200 hover:border-ice-blue/40 hover:bg-surface-hover/40 hover:-translate-y-0.5 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ice-blue focus-visible:ring-offset-2 focus-visible:ring-offset-bg"
    >
      <div
        className="absolute inset-x-0 top-0 h-px rounded-t-xl opacity-0 group-hover:opacity-100 transition-opacity"
        style={{
          background:
            "linear-gradient(90deg, transparent 0%, var(--color-accent-cyan) 30%, var(--color-accent-violet) 60%, var(--color-accent-red) 90%, transparent 100%)",
        }}
      />

      <div className="flex items-start justify-between gap-3">
        <div className="flex items-center gap-2 min-w-0">
          <Cpu className="h-5 w-5 text-ice-blue shrink-0" />
          <div className="min-w-0">
            <h3 className="text-[18px] font-semibold leading-tight truncate">
              {model}
              {vram && <span className="ml-1.5 text-text-muted font-normal">· {vram}</span>}
            </h3>
            <p className="mt-1 text-xs text-text-muted">
              {shared ? t("dash.gpu_contract.shared", { free: placeable }) : t("dash.gpu_contract.whole")}
            </p>
          </div>
        </div>
        {/* The host's verification, not the listing's own status flag: every
            listing a renter sees is available, so that pill said nothing. */}
        <span className="shrink-0">
          <VerificationChip state={listing.evidence?.verification} />
        </span>
      </div>

      <div className="flex items-center gap-4 text-xs text-text-muted">
        <span className="inline-flex items-center gap-1">
          <MapPin className="h-3.5 w-3.5" />
          {region}
        </span>
        {listing.hostname && (
          <span className="truncate text-text-muted/70">{listing.hostname}</span>
        )}
      </div>

      <EvidenceSummary badge={listing.evidence} />

      <div className="mt-1 flex items-end justify-between gap-3">
        <div>
          <div className="flex items-baseline gap-1">
            <span className="text-2xl font-bold font-mono tracking-tight">
              ${price.toFixed(2)}
            </span>
            <span className="text-xs text-text-muted">/hr on-demand</span>
          </div>
          {spot != null && spot > 0 && (
            <div className="mt-1 flex items-center gap-2">
              <span className="text-[11px] font-mono font-semibold text-emerald tabular-nums">
                ${spot.toFixed(2)}/hr spot
              </span>
              {savingsPct != null && savingsPct > 0 && <SpotSavingsPill pct={savingsPct} />}
            </div>
          )}
        </div>
        <span className="inline-flex items-center gap-1 rounded-full border border-ice-blue/30 bg-ice-blue/5 px-2.5 py-1 text-[11px] font-medium text-ice-blue opacity-0 group-hover:opacity-100 transition-opacity">
          Launch <ArrowRight className="h-3 w-3" />
        </span>
      </div>
    </button>
  );
}
