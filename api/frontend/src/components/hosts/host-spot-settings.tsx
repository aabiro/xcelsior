"use client";

import { useEffect, useState } from "react";
import { Card } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Label, NumberInput } from "@/components/ui/input";
import { Check, Info, Loader2, TrendingDown, Zap } from "lucide-react";
import { fetchHostSpotPreview, updateHostSpotSettings } from "@/lib/api";
import type { Host, SpotRatePreview } from "@/lib/api";
import { toast } from "sonner";
import { cn } from "@/lib/utils";
import { useLocale } from "@/lib/locale";
import { SpotRateDisplay, SpotSurface } from "@/components/spot/spot-surface";

interface HostSpotSettingsProps {
  host: Host;
  onUpdated?: (host: Host) => void;
  compact?: boolean;
}

/**
 * Whether this machine takes spot jobs, and on how many GPUs.
 *
 * Hosts do not set prices: on-demand and spot rates both come from Xcelsior's
 * catalog for the GPU, so the card shows them rather than asking for one. The
 * per-host spot floor (`spot_min_cents`) is still accepted by the API but is
 * no longer offered here; the owner chose "always the typical rates"
 * (2026-12-08), and the floor confused hosts.
 */
export function HostSpotSettings({ host, onUpdated, compact }: HostSpotSettingsProps) {
  const { t } = useLocale();
  const gpuCount = Math.max(1, host.gpu_count ?? 1);
  const storedEnabled = host.spot_enabled !== false;
  const storedSlots = Math.min(gpuCount, host.spot_gpu_slots ?? gpuCount);
  const [spotEnabled, setSpotEnabled] = useState(storedEnabled);
  const [spotSlots, setSpotSlots] = useState(storedSlots);
  const [saved, setSaved] = useState({ spotEnabled: storedEnabled, spotSlots: storedSlots });
  const [preview, setPreview] = useState<SpotRatePreview | null>(null);
  const [loadingPreview, setLoadingPreview] = useState(false);
  const [saving, setSaving] = useState(false);
  const isDirty = spotEnabled !== saved.spotEnabled || spotSlots !== saved.spotSlots;

  useEffect(() => {
    if (!host.host_id || !host.gpu_model) return;
    let cancelled = false;
    setLoadingPreview(true);
    fetchHostSpotPreview(host.host_id, host.spot_min_cents ?? 0)
      .then((res) => { if (!cancelled) setPreview(res.spot_preview); })
      .catch(() => { if (!cancelled) setPreview(null); })
      .finally(() => { if (!cancelled) setLoadingPreview(false); });
    return () => { cancelled = true; };
  }, [host.host_id, host.gpu_model, host.spot_min_cents]);

  async function handleSave() {
    if (!host.host_id) return;
    setSaving(true);
    try {
      const res = await updateHostSpotSettings(host.host_id, {
        spot_enabled: spotEnabled,
        spot_gpu_slots: spotSlots,
      });
      setSaved({ spotEnabled, spotSlots });
      setPreview(res.spot_preview);
      onUpdated?.(res.host);
      toast.success("Spot settings saved");
    } catch (err) {
      toast.error(err instanceof Error ? err.message : "Failed to save spot settings");
    } finally {
      setSaving(false);
    }
  }

  return (
    <Card className={cn(compact ? "p-4" : "p-5", "brand-top-accent overflow-hidden")}>
      <div className="flex items-center gap-2 mb-4">
        <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-emerald/10 ring-1 ring-emerald/20">
          <TrendingDown className="h-4 w-4 text-emerald" />
        </div>
        <div>
          <h2 className="text-sm font-semibold">Spot jobs</h2>
          <p className="text-[10px] text-text-muted">Extra, lower-priced work for idle time</p>
        </div>
      </div>
      <p className="mb-4 text-xs text-text-muted">
        {t("dash.gpu_contract.whole")} · {t("dash.gpu_contract.reserved_from_spot", {
          count: spotEnabled ? gpuCount - spotSlots : gpuCount,
        })}
      </p>

      <button
        type="button"
        aria-pressed={spotEnabled}
        onClick={() => setSpotEnabled((prev) => !prev)}
        className={cn(
          "flex w-full items-center justify-between rounded-lg border p-3 text-left transition-colors mb-4",
          spotEnabled ? "border-emerald/40 bg-emerald/5" : "border-border hover:border-text-muted",
        )}
      >
        <div>
          <p className="text-sm font-medium">Take spot jobs</p>
          <p className="text-xs text-text-muted mt-0.5">
            Renters pay less for spot, and a spot job can be stopped when a full-price job wants
            this GPU. You are paid for the time it ran.
          </p>
        </div>
        <div
          className={cn(
            "h-5 w-9 rounded-full relative shrink-0 transition-colors",
            spotEnabled ? "bg-emerald" : "bg-border",
          )}
        >
          <div
            className={cn(
              "absolute top-0.5 h-4 w-4 rounded-full bg-white transition-transform shadow-sm",
              spotEnabled ? "translate-x-4" : "translate-x-0.5",
            )}
          />
        </div>
      </button>

      {spotEnabled && gpuCount > 1 && (
        <div className="mb-4 space-y-1.5">
          <Label className="text-xs">GPUs open to spot jobs</Label>
          <NumberInput
            min={0}
            max={gpuCount}
            value={spotSlots}
            step={1}
            onChange={(v) => setSpotSlots(Math.min(gpuCount, Math.max(0, Math.trunc(v))))}
          />
          <p className="text-[10px] text-text-muted">Up to {gpuCount}; the rest take full-price jobs only</p>
        </div>
      )}

      <SpotSurface className="p-3.5">
        <p className="text-xs text-text-muted mb-1.5 font-medium uppercase tracking-wide">Spot rate now</p>
        <SpotRateDisplay
          rateCad={preview?.effective_spot_cad}
          onDemandCad={preview?.on_demand_cad}
          savingsPct={preview?.savings_pct}
          loading={loadingPreview}
        />
        <p className="mt-2 flex items-start gap-1.5 text-[11px] text-text-muted" data-testid="spot-rates-note">
          <Info className="mt-0.5 h-3 w-3 shrink-0" />
          Xcelsior sets both rates for your GPU model. The spot rate moves with demand and never
          goes above the full price.
        </p>
      </SpotSurface>

      {host.host_id && (
        <Button
          className="w-full mt-4"
          size="sm"
          onClick={handleSave}
          disabled={saving || !isDirty}
        >
          {saving ? (
            <><Loader2 className="h-3.5 w-3.5 animate-spin" /> Saving…</>
          ) : isDirty ? (
            <><Zap className="h-3.5 w-3.5" /> Save spot settings</>
          ) : (
            <><Check className="h-3.5 w-3.5" /> Saved</>
          )}
        </Button>
      )}
    </Card>
  );
}
