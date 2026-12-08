"use client";

import { useCallback, useEffect, useState, type FormEvent } from "react";
import { Loader2 } from "lucide-react";
import { toast } from "sonner";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { money } from "@/components/providers/balance-card";
import * as api from "@/lib/api";
import { errorMessage } from "@/lib/api-errors";

/**
 * What a platform admin decides about provider payouts: withdrawals held for
 * review, shares held until someone decides (a failed job's fault, a provider
 * renting their own machine, a renter paying with free credit), and
 * one provider's own withdrawal minimum (to test a real withdrawal with a
 * small balance). See billing/provider_payouts.py.
 */

const FAULT_TEXT: Record<string, string> = {
  host: "Host's fault: not paid unless you decide otherwise",
  unknown: "Unclear why it failed",
  own_job: "The provider rented their own machine: pay it only if they paid with their own money, not granted credit",
  free_credit:
    "The renter paid with free credit (a welcome bonus, seed or grant), not money: pay it only if the platform means to fund it",
};

function when(value: string | null | undefined): string {
  if (!value) return "";
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? "" : date.toLocaleString();
}

export function ProviderPayoutsAdminCard() {
  const [review, setReview] = useState<api.ProviderWithdrawal[]>([]);
  const [held, setHeld] = useState<api.HeldEarning[]>([]);
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState<string | null>(null);
  const [minProvider, setMinProvider] = useState("");
  const [minCad, setMinCad] = useState("");

  const load = useCallback(async () => {
    try {
      const [w, h] = await Promise.all([api.fetchAdminWithdrawals("review"), api.fetchAdminHeldEarnings()]);
      setReview(w.withdrawals);
      setHeld(h.held);
    } catch (err) {
      toast.error(errorMessage(err, "Provider payouts could not be loaded."));
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void load();
  }, [load]);

  const act = async (key: string, run: () => Promise<unknown>, done: string) => {
    setBusy(key);
    try {
      await run();
      toast.success(done);
      await load();
    } catch (err) {
      toast.error(errorMessage(err, "That did not work."));
    } finally {
      setBusy(null);
    }
  };

  const saveMinimum = (event: FormEvent) => {
    event.preventDefault();
    const provider = minProvider.trim();
    if (!provider) return;
    void act(
      "minimum",
      () => api.setProviderPayoutMinimum(provider, minCad.trim() || null),
      minCad.trim() ? `${provider} can withdraw from $${minCad.trim()}.` : `${provider} uses the platform minimum again.`,
    );
  };

  return (
    <Card data-testid="provider-payouts-admin">
      <CardHeader>
        <CardTitle>Provider payouts</CardTitle>
        <CardDescription>
          Withdrawals waiting for a review, and held earnings waiting for a decision.
        </CardDescription>
      </CardHeader>
      <CardContent className="space-y-5">
        {loading ? (
          <p className="flex items-center gap-2 text-sm text-text-muted">
            <Loader2 className="h-4 w-4 animate-spin" /> Loading…
          </p>
        ) : (
          <>
            <section className="space-y-2">
              <h3 className="text-sm font-semibold">Withdrawals in review</h3>
              {review.length === 0 ? (
                <p className="text-xs text-text-muted">None waiting.</p>
              ) : (
                review.map((w) => (
                  <div key={w.id} className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-border/60 px-3 py-2">
                    <div className="min-w-0 text-sm">
                      <p>
                        <span className="font-mono">{money(w.amount_micros)}</span> to {w.rail} for{" "}
                        <span className="font-mono text-xs">{w.provider_id}</span>
                      </p>
                      <p className="text-xs text-text-muted">{w.review_reason} · asked {when(w.created_at)}</p>
                    </div>
                    <div className="flex gap-2">
                      <Button
                        size="sm"
                        disabled={busy !== null}
                        onClick={() => act(`approve-${w.id}`, () => api.approveWithdrawal(w.id), "Withdrawal approved.")}
                      >
                        Approve
                      </Button>
                      <Button
                        size="sm"
                        variant="outline"
                        disabled={busy !== null}
                        onClick={() =>
                          act(
                            `reject-${w.id}`,
                            () => api.rejectWithdrawal(w.id, "Not approved after review"),
                            "Withdrawal rejected; the money is back in the provider's balance.",
                          )
                        }
                      >
                        Reject
                      </Button>
                    </div>
                  </div>
                ))
              )}
            </section>

            <section className="space-y-2">
              <h3 className="text-sm font-semibold">Held earnings</h3>
              {held.length === 0 ? (
                <p className="text-xs text-text-muted">None held.</p>
              ) : (
                held.map((h) => (
                  <div key={h.job_id} className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-border/60 px-3 py-2">
                    <div className="min-w-0 text-sm">
                      <p>
                        <span className="font-mono">{money(h.earnings_micros)}</span> of{" "}
                        <span className="font-mono">{money(h.charged_micros)}</span> charged ·{" "}
                        <span className="font-mono text-xs">{h.job_id}</span>
                      </p>
                      <p className="text-xs text-text-muted">
                        {FAULT_TEXT[h.fault] ?? h.fault} · provider {h.provider_id}
                      </p>
                    </div>
                    <div className="flex gap-2">
                      <Button
                        size="sm"
                        disabled={busy !== null}
                        onClick={() => act(`pay-${h.job_id}`, () => api.resolveHeldEarning(h.job_id, "pay"), "Paid into the provider's balance.")}
                      >
                        Pay provider
                      </Button>
                      <Button
                        size="sm"
                        variant="outline"
                        disabled={busy !== null}
                        onClick={() => act(`forfeit-${h.job_id}`, () => api.resolveHeldEarning(h.job_id, "forfeit"), "Forfeited.")}
                      >
                        Forfeit
                      </Button>
                    </div>
                  </div>
                ))
              )}
            </section>
          </>
        )}

        <form className="space-y-2" onSubmit={saveMinimum}>
          <h3 className="text-sm font-semibold">One provider&apos;s withdrawal minimum</h3>
          <p className="text-xs text-text-muted">
            For testing a real withdrawal with a small balance. Leave the amount empty to restore the
            platform minimum.
          </p>
          <div className="flex flex-wrap gap-2">
            <Input
              aria-label="Provider id"
              placeholder="Provider id (cust-…)"
              className="max-w-xs"
              value={minProvider}
              onChange={(e) => setMinProvider(e.target.value)}
            />
            <Input
              aria-label="Minimum in CAD"
              placeholder="CAD, e.g. 2"
              inputMode="decimal"
              className="max-w-[8rem]"
              value={minCad}
              onChange={(e) => setMinCad(e.target.value)}
            />
            <Button type="submit" size="sm" variant="outline" disabled={busy !== null || !minProvider.trim()}>
              Save minimum
            </Button>
          </div>
        </form>
      </CardContent>
    </Card>
  );
}
