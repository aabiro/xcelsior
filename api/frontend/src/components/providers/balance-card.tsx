"use client";

import { useCallback, useEffect, useState } from "react";
import Link from "next/link";
import { Clock, FileText, Loader2, ShieldCheck, Wallet, X } from "lucide-react";
import { toast } from "sonner";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Badge } from "@/components/ui/badge";
import { ConfirmDialog } from "@/components/ui/confirm-dialog";
import { StripeLogo, WiseLogo } from "@/components/ui/payment-logos";
import * as api from "@/lib/api";
import { errorMessage } from "@/lib/api-errors";
import { cn } from "@/lib/utils";

/**
 * A provider's balance and the Withdraw button.
 *
 * Earnings collect here as jobs finish and are billed. The provider withdraws
 * the whole balance to Stripe or Wise once it reaches the platform's minimum,
 * or turns on automatic withdrawals, made on its ladder tier's payout days. The
 * first withdrawal waits the hold the pricing config sets; one much larger than usual waits for a
 * review. Each withdrawal has a statement. See billing/provider_payouts.py.
 */

export function money(micros: number): string {
  const sign = micros < 0 ? "-" : "";
  return `${sign}$${(Math.abs(micros) / 1_000_000).toFixed(2)}`;
}

function day(value: string | null | undefined): string {
  if (!value) return "";
  const date = new Date(value);
  return Number.isNaN(date.getTime())
    ? ""
    : date.toLocaleDateString(undefined, { month: "short", day: "numeric", year: "numeric" });
}

const METHOD_LABEL: Record<api.PayoutMethod, string> = { stripe: "Stripe", wise: "Wise" };

/** The balance with the weekdays (Monday = 0) automatic withdrawals run on,
 *  which follow the provider's host-ladder tier (`hosts/ladder.py`). */
type BalanceWithDays = api.ProviderBalance & { auto_withdraw_days?: number[] };

const WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"];

/** "every Monday", "Mondays and Thursdays", "every day". */
function payoutDays(balance: api.ProviderBalance): string {
  const days = (balance as BalanceWithDays).auto_withdraw_days ?? [0];
  if (days.length >= 7) return "every day";
  if (days.length === 1) return `every ${WEEKDAYS[days[0]]}`;
  return days.map((d) => `${WEEKDAYS[d]}s`).join(" and ");
}

function capitalized(text: string): string {
  return text.charAt(0).toUpperCase() + text.slice(1);
}

const STATUS: Record<api.ProviderWithdrawal["status"], { label: string; className: string }> = {
  held: { label: "Held", className: "border-gold/30 bg-gold/10 text-gold" },
  review: { label: "In review", className: "border-gold/30 bg-gold/10 text-gold" },
  processing: { label: "Sending", className: "border-accent-cyan/30 bg-accent-cyan/10 text-accent-cyan" },
  paid: { label: "Paid", className: "border-emerald/30 bg-emerald/10 text-emerald" },
  cancelled: { label: "Cancelled", className: "border-border bg-surface text-text-muted" },
};

function openWithdrawalText(w: api.ProviderWithdrawal): string {
  const where = METHOD_LABEL[w.rail];
  if (w.status === "held") {
    return `Your first withdrawal is held until ${day(w.hold_until)}. After it, withdrawals are sent as soon as you ask.`;
  }
  if (w.status === "review") {
    return "It is larger than your earlier withdrawals, so Xcelsior checks it before sending. This usually takes a business day.";
  }
  if (w.rail === "wise") {
    return "Queued for the next Wise transfer to your bank.";
  }
  return w.error
    ? `Waiting to send to ${where}. We try again every hour.`
    : `Sending to ${where}.`;
}

export function BalanceCard({ providerId }: { providerId: string }) {
  const [balance, setBalance] = useState<api.ProviderBalance | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [method, setMethod] = useState<api.PayoutMethod | "">("");
  const [working, setWorking] = useState(false);
  const [confirmCancel, setConfirmCancel] = useState(false);

  const load = useCallback(async () => {
    if (!providerId) return;
    try {
      const res = await api.fetchProviderBalance(providerId);
      setBalance(res.balance);
      setLoadError(null);
      setMethod((current) => {
        if (current) return current;
        if (res.balance.payout_method) return res.balance.payout_method;
        if (res.balance.methods.stripe.ready) return "stripe";
        if (res.balance.methods.wise.ready) return "wise";
        return "";
      });
    } catch (err) {
      setLoadError(errorMessage(err, "Your balance could not be loaded."));
    } finally {
      setLoading(false);
    }
  }, [providerId]);

  useEffect(() => {
    void load();
  }, [load]);

  const withdraw = async () => {
    if (!method) return;
    setWorking(true);
    try {
      const res = await api.requestWithdrawal(providerId, method);
      const w = res.withdrawal;
      toast.success(
        w.status === "paid"
          ? `${money(w.amount_micros)} sent to ${METHOD_LABEL[w.rail]}.`
          : `Withdrawal of ${money(w.amount_micros)} started.`,
      );
      await load();
    } catch (err) {
      toast.error(errorMessage(err, "The withdrawal could not be started."));
    } finally {
      setWorking(false);
    }
  };

  const cancel = async (withdrawalId: number) => {
    setConfirmCancel(false);
    setWorking(true);
    try {
      await api.cancelWithdrawal(providerId, withdrawalId);
      toast.success("Withdrawal cancelled. The money is back in your balance.");
      await load();
    } catch (err) {
      toast.error(errorMessage(err, "The withdrawal could not be cancelled."));
    } finally {
      setWorking(false);
    }
  };

  const setAuto = async (on: boolean) => {
    setWorking(true);
    try {
      const res = await api.updatePayoutSettings(providerId, {
        auto_withdraw: on,
        ...(method ? { payout_method: method } : {}),
      });
      setBalance(res.balance);
      toast.success(
        on ? `Automatic withdrawals on: ${payoutDays(res.balance)}.` : "Automatic withdrawals off.",
      );
    } catch (err) {
      toast.error(errorMessage(err, "The setting could not be saved."));
    } finally {
      setWorking(false);
    }
  };

  if (loading) {
    return <div className="h-48 rounded-xl bg-surface skeleton-pulse" data-testid="balance-loading" />;
  }
  if (loadError || !balance) {
    return (
      <Card>
        <CardContent className="py-4 text-sm text-accent-red">
          {loadError ?? "Your balance could not be loaded."}
        </CardContent>
      </Card>
    );
  }

  const open = balance.open_withdrawal;
  const short = Math.max(0, balance.minimum_micros - balance.available_micros);
  const progress = Math.min(100, (Math.max(0, balance.available_micros) / balance.minimum_micros) * 100);
  const methodReady = method ? balance.methods[method].ready : false;
  const canWithdraw = balance.can_withdraw && methodReady && !working;
  const history = balance.withdrawals.filter((w) => w.status !== "cancelled");

  return (
    <Card className="brand-top-accent" data-testid="balance-card">
      <CardHeader className="pb-2">
        <CardTitle className="text-base flex items-center gap-2">
          <Wallet className="h-4 w-4 text-emerald" /> Balance
        </CardTitle>
        <CardDescription>
          Earnings collect here as your jobs finish and are billed. Withdraw them once you reach{" "}
          {money(balance.minimum_micros)}.
        </CardDescription>
      </CardHeader>
      <CardContent className="space-y-4">
        <div className="flex flex-wrap items-end justify-between gap-3">
          <div>
            <p className="text-3xl font-bold font-mono" data-testid="balance-available">
              {money(balance.available_micros)}
            </p>
            <p className="text-xs text-text-muted mt-0.5">
              Available from {balance.jobs} {balance.jobs === 1 ? "job" : "jobs"}
              {balance.deductions_micros < 0 &&
                `, after ${money(-balance.deductions_micros)} you owe from a dispute or refund`}
            </p>
          </div>
          <p className="text-xs text-text-muted">
            Paid out so far: <span className="font-mono text-text-secondary">{money(balance.paid_micros)}</span>
          </p>
        </div>

        {!open && short > 0 && (
          <div data-testid="balance-minimum">
            <div className="h-1.5 rounded-full bg-background overflow-hidden">
              <div className="h-full rounded-full bg-emerald transition-all" style={{ width: `${progress}%` }} />
            </div>
            <p className="mt-1.5 text-xs text-text-muted">
              {money(short)} more to reach the {money(balance.minimum_micros)} minimum.
            </p>
          </div>
        )}

        {balance.held_micros > 0 && (
          <p
            className="flex items-start gap-2 rounded-lg border border-border/60 bg-surface/40 px-3 py-2 text-xs text-text-secondary"
            data-testid="balance-held"
          >
            <ShieldCheck className="mt-0.5 h-3.5 w-3.5 shrink-0 text-text-muted" />
            <span>
              {money(balance.held_micros)} from {balance.held_jobs}{" "}
              {balance.held_jobs === 1 ? "job" : "jobs"} is held for review: a failed job until
              support knows whose fault the failure was, and a job you rented on your own machine
              until support checks how it was paid for. A failure on the renter&apos;s side is paid
              as usual.
            </span>
          </p>
        )}

        {open ? (
          <div
            className="rounded-lg border border-accent-cyan/25 bg-accent-cyan/5 px-3 py-3"
            data-testid="balance-open-withdrawal"
          >
            <div className="flex items-start gap-3">
              <Clock className="mt-0.5 h-4 w-4 shrink-0 text-accent-cyan" />
              <div className="min-w-0 flex-1">
                <p className="text-sm font-semibold">
                  {money(open.amount_micros)} to {METHOD_LABEL[open.rail]}
                </p>
                <p className="mt-0.5 text-xs text-text-secondary">{openWithdrawalText(open)}</p>
                {(open.status === "held" || open.status === "review") && (
                  <Button
                    variant="ghost"
                    size="sm"
                    className="mt-2 h-7 px-2 text-xs text-text-muted hover:text-accent-red hover:bg-accent-red/10"
                    onClick={() => setConfirmCancel(true)}
                    disabled={working}
                  >
                    <X className="h-3 w-3" /> Cancel withdrawal
                  </Button>
                )}
              </div>
            </div>
            <ConfirmDialog
              open={confirmCancel}
              title="Cancel this withdrawal?"
              description="The money goes back into your balance. You can withdraw again whenever you like."
              confirmLabel="Cancel withdrawal"
              variant="danger"
              onConfirm={() => cancel(open.id)}
              onCancel={() => setConfirmCancel(false)}
            />
          </div>
        ) : (
          <div className="space-y-3">
            <div role="radiogroup" aria-label="Withdraw to" className="grid grid-cols-2 gap-2">
              {(["stripe", "wise"] as const).map((m) => (
                <button
                  key={m}
                  type="button"
                  role="radio"
                  aria-checked={method === m}
                  aria-label={METHOD_LABEL[m]}
                  onClick={() => setMethod(m)}
                  className={cn(
                    "flex flex-col items-start gap-1 rounded-lg border px-3 py-2 text-left transition-colors",
                    method === m ? "border-emerald/50 bg-emerald/5" : "border-border hover:border-text-muted",
                  )}
                >
                  {m === "stripe" ? <StripeLogo className="text-sm" /> : <WiseLogo className="text-sm" />}
                  <span className="text-[11px] text-text-muted">
                    {balance.methods[m].ready ? "Ready" : "Not set up"}
                  </span>
                </button>
              ))}
            </div>
            {method && !methodReady && (
              <p className="text-xs text-text-muted">{balance.methods[method].note}</p>
            )}
            <Button className="w-full" onClick={withdraw} disabled={!canWithdraw}>
              {working ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Wallet className="h-3.5 w-3.5" />}
              {method
                ? `Withdraw ${money(Math.max(0, balance.available_micros))} to ${METHOD_LABEL[method]}`
                : "Choose where to be paid"}
            </Button>
          </div>
        )}

        <label className="flex items-center justify-between gap-3 rounded-lg border border-border/60 px-3 py-2.5">
          <span>
            <span className="block text-sm font-medium">Withdraw automatically</span>
            <span className="block text-xs text-text-muted">
              {capitalized(payoutDays(balance))}, when your balance is over the minimum
              {balance.auto_withdraw && balance.payout_method
                ? `, to ${METHOD_LABEL[balance.payout_method]}`
                : ""}
              .
            </span>
          </span>
          <input
            type="checkbox"
            role="switch"
            aria-label={`Withdraw automatically ${payoutDays(balance)}`}
            className="h-4 w-4 accent-emerald"
            checked={balance.auto_withdraw}
            disabled={working || (!balance.auto_withdraw && !method)}
            onChange={(e) => void setAuto(e.target.checked)}
          />
        </label>

        {history.length > 0 && (
          <div className="overflow-x-auto">
            <table className="w-full text-sm" data-testid="withdrawal-history">
              <thead>
                <tr className="border-b border-border text-left text-xs text-text-muted">
                  <th className="pb-2 pr-3 font-medium">Date</th>
                  <th className="pb-2 pr-3 font-medium">Amount</th>
                  <th className="pb-2 pr-3 font-medium">To</th>
                  <th className="pb-2 pr-3 font-medium">Status</th>
                  <th className="pb-2 font-medium sr-only">Statement</th>
                </tr>
              </thead>
              <tbody>
                {history.map((w) => (
                  <tr key={w.id} className="border-b border-border/50">
                    <td className="py-2 pr-3 text-text-muted">{day(w.paid_at || w.created_at)}</td>
                    <td className="py-2 pr-3 font-mono">{money(w.amount_micros)}</td>
                    <td className="py-2 pr-3">{METHOD_LABEL[w.rail]}</td>
                    <td className="py-2 pr-3">
                      <Badge className={cn("text-[10px]", STATUS[w.status].className)}>
                        {STATUS[w.status].label}
                      </Badge>
                    </td>
                    <td className="py-2 text-right">
                      <Link
                        href={`/dashboard/earnings/statements/${w.id}`}
                        className="inline-flex items-center gap-1 text-xs text-accent-cyan hover:underline"
                      >
                        <FileText className="h-3 w-3" /> Statement
                      </Link>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </CardContent>
    </Card>
  );
}
