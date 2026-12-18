"use client";

/**
 * The host's private payout floor: the lowest payout per GPU-hour it accepts.
 * Renters are offered the machine only while today's payout (the rate less
 * the take rate, plus any top-up) meets the floor. Only the owner sees it.
 */
import { useEffect, useState } from "react";
import { Banknote, Loader2 } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { fetchHostPayoutFloor, setHostPayoutFloor, type HostPayoutFloor } from "@/lib/api";
import { formatHourlyRate } from "@/lib/hourly-rate";
import { useLocale } from "@/lib/locale";

const MICROS_PER_CENT = 10_000;

/** "0.45" (or "0,45") → 450000 micros; null for a blank field; NaN for anything that is not whole cents. */
export function floorInputToMicros(text: string): number | null {
  const value = text.trim().replace(",", ".");
  if (!value) return null;
  if (!/^\d+(\.\d{1,2})?$/.test(value)) return Number.NaN;
  const [dollars, cents = ""] = value.split(".");
  const total = Number(dollars) * 100 + Number(cents.padEnd(2, "0"));
  return total > 0 ? total * MICROS_PER_CENT : Number.NaN;
}

function microsToInput(micros: number | null): string {
  return micros === null ? "" : (micros / 1_000_000).toFixed(2);
}

export function HostPayoutFloorCard({ hostId }: { hostId: string }) {
  const { t, locale } = useLocale();
  const [view, setView] = useState<HostPayoutFloor | null>(null);
  const [text, setText] = useState("");
  const [pending, setPending] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    let active = true;
    fetchHostPayoutFloor(hostId)
      .then((r) => {
        if (!active) return;
        setView(r);
        setText(microsToInput(r.payout_floor_micros));
      })
      .catch(() => { if (active) setError(t("dash.hosts.floor_load_error")); });
    return () => { active = false; };
  }, [hostId, t]);

  async function save(floor: number | null) {
    setPending(true); setError("");
    try {
      const r = await setHostPayoutFloor(hostId, floor);
      setView(r);
      setText(microsToInput(r.payout_floor_micros));
    } catch (e) {
      setError(e instanceof Error ? e.message : t("dash.hosts.floor_save_error"));
    } finally { setPending(false); }
  }

  const parsed = floorInputToMicros(text);
  const invalid = Number.isNaN(parsed);
  const payout = view?.payout_micros_per_gpu_hour ?? null;
  const next = view ? new Date(view.next_publish_at) : null;

  return (
    <Card>
      <div className="flex items-center gap-2 mb-3">
        <Banknote className="h-4 w-4 text-emerald" />
        <h2 className="text-sm font-semibold text-text-secondary">{t("dash.hosts.floor_title")}</h2>
      </div>
      {view === null ? (
        error ? <p role="alert" className="text-sm text-red-400">{error}</p>
          : <Loader2 className="h-4 w-4 animate-spin text-text-muted" />
      ) : (
        <div className="space-y-3">
          <p className="text-sm text-text-secondary" data-testid="host-payout-today">
            {payout === null
              ? t("dash.hosts.floor_unpriced")
              : t("dash.hosts.floor_payout_today", { amount: formatHourlyRate(payout / 1_000_000) })}
            {next && !Number.isNaN(next.getTime()) && (
              <span className="text-text-muted">
                {" "}{t("dash.hosts.floor_next_update", {
                  time: next.toLocaleString(locale === "fr" ? "fr-CA" : "en-CA", { dateStyle: "medium", timeStyle: "short" }),
                })}
              </span>
            )}
          </p>
          <p className="text-sm" data-testid="host-floor-status">
            {view.offered ? t("dash.hosts.floor_listed") : payout === null ? t("dash.hosts.floor_unpriced_hidden") : t("dash.hosts.floor_hidden")}
          </p>
          <form
            className="flex flex-wrap items-end gap-2"
            onSubmit={(e) => { e.preventDefault(); if (!invalid) void save(parsed); }}
          >
            <label className="flex flex-col gap-1 text-xs text-text-muted">
              {t("dash.hosts.floor_label")}
              <span className="flex items-center gap-1">
                <span className="text-sm text-text-secondary">$</span>
                <input
                  inputMode="decimal"
                  className="w-28 rounded-md border border-border bg-navy px-2 py-1 font-mono text-sm text-text-primary"
                  value={text}
                  onChange={(e) => setText(e.target.value)}
                  placeholder="0.00"
                  aria-invalid={invalid}
                  aria-describedby="host-floor-help"
                />
                <span className="text-sm text-text-secondary">{t("dash.hosts.floor_unit")}</span>
              </span>
            </label>
            <Button type="submit" size="sm" disabled={pending || invalid}>
              {pending ? <Loader2 className="h-4 w-4 animate-spin" /> : null}
              {t("dash.hosts.floor_save")}
            </Button>
            {view.payout_floor_micros !== null && (
              <Button type="button" variant="outline" size="sm" disabled={pending} onClick={() => void save(null)}>
                {t("dash.hosts.floor_clear")}
              </Button>
            )}
          </form>
          <p id="host-floor-help" className="text-xs text-text-muted">
            {invalid ? t("dash.hosts.floor_invalid") : t("dash.hosts.floor_help")}
          </p>
          {error && <p role="alert" className="text-sm text-red-400">{error}</p>}
        </div>
      )}
    </Card>
  );
}
