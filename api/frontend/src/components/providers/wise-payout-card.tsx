"use client";

import { useCallback, useEffect, useState, type FormEvent } from "react";
import { CheckCircle, Clock, Landmark, Loader2, Unlink } from "lucide-react";
import { toast } from "sonner";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Badge } from "@/components/ui/badge";
import { Input } from "@/components/ui/input";
import { ConfirmDialog } from "@/components/ui/confirm-dialog";
import { WiseLogo } from "@/components/ui/payment-logos";
import { WiseBankDetailsForm } from "@/components/providers/wise-bank-details-form";
import * as api from "@/lib/api";
import { errorMessage } from "@/lib/api-errors";
import { CURRENCY } from "@/lib/currency";

/**
 * Wise bank-transfer payouts on the earnings page.
 *
 * Wise is paid in batches: a settled job is queued, and once the queue reaches
 * the minimum an admin approves one transfer. So this card shows where the
 * money goes, how much is waiting, and the last payout, not a per-job button.
 * The provider enters their bank details in a form Wise defines
 * (`WiseBankDetailsForm`); Wise keeps the details. Where that is switched off,
 * support links a recipient from the Wise account, or, if email destinations
 * are switched on, the provider enters the email of their own Wise account.
 */

const SUPPORT_EMAIL = "support@xcelsior.ca";

function cad(value: number): string {
  return `$${value.toFixed(2)}`;
}

function when(value: string | null | undefined): string {
  if (!value) return "";
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? "" : date.toLocaleString();
}

export function WisePayoutCard({ providerId }: { providerId: string }) {
  const [status, setStatus] = useState<api.ProviderWiseStatus | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [email, setEmail] = useState("");
  const [holder, setHolder] = useState("");
  const [currency, setCurrency] = useState(CURRENCY);
  const [saving, setSaving] = useState(false);
  const [formError, setFormError] = useState<string | null>(null);
  const [confirmDisconnect, setConfirmDisconnect] = useState(false);
  const [disconnecting, setDisconnecting] = useState(false);
  const [changing, setChanging] = useState(false);

  const load = useCallback(async () => {
    if (!providerId) return;
    try {
      const res = await api.fetchWiseProvider(providerId);
      setStatus(res.wise);
      setLoadError(null);
      const offered = res.wise.currencies ?? [];
      if (offered.length && !offered.includes(CURRENCY)) setCurrency(offered[0]);
    } catch (err) {
      setLoadError(errorMessage(err, "Wise payout status could not be loaded."));
    } finally {
      setLoading(false);
    }
  }, [providerId]);

  useEffect(() => {
    void load();
  }, [load]);

  const handleSave = async (event: FormEvent) => {
    event.preventDefault();
    setFormError(null);
    setSaving(true);
    try {
      await api.setWiseEmailRecipient(providerId, {
        email: email.trim(),
        currency,
        account_holder_name: holder.trim(),
      });
      toast.success("Wise destination saved. We emailed you to confirm the change.");
      setEmail("");
      await load();
    } catch (err) {
      setFormError(errorMessage(err, "The Wise destination could not be saved."));
    } finally {
      setSaving(false);
    }
  };

  const handleDisconnect = async () => {
    setConfirmDisconnect(false);
    setDisconnecting(true);
    try {
      await api.disconnectWiseProvider(providerId);
      toast.success("Wise payouts stopped. Queued earnings stay queued.");
      await load();
    } catch (err) {
      toast.error(errorMessage(err, "Wise payouts could not be stopped."));
    } finally {
      setDisconnecting(false);
    }
  };

  const recipient = status?.recipient ?? null;
  const currencies = status?.currencies.length ? status.currencies : [CURRENCY];
  const bankForm = status ? (
    <WiseBankDetailsForm
      providerId={providerId}
      currencies={currencies}
      initialCurrency={currencies.includes(CURRENCY) ? CURRENCY : currencies[0]}
      onSaved={async () => {
        setChanging(false);
        await load();
      }}
      onCancel={changing ? () => setChanging(false) : undefined}
    />
  ) : null;

  return (
    <Card
      data-testid="wise-payout-card"
      className={recipient?.payable ? "border-[#163300]/30 ring-1 ring-[#9FE870]/30" : "border-border/80"}
    >
      <CardHeader className="pb-2">
        <CardTitle className="text-base flex items-center gap-2.5">
          <WiseLogo className="text-base" />
          <span className="text-text-secondary font-normal text-sm">Bank transfer</span>
        </CardTitle>
        <CardDescription className="mt-1">
          Earnings queued for Wise go to your bank in one transfer once they reach the minimum
          {status ? ` (${cad(status.minimum_payout_cad)} ${CURRENCY})` : ""}.
        </CardDescription>
      </CardHeader>
      <CardContent className="space-y-3">
        {loading ? (
          <p className="flex items-center gap-2 text-xs text-text-muted">
            <Loader2 className="h-3.5 w-3.5 animate-spin" /> Checking Wise…
          </p>
        ) : loadError || !status ? (
          <p className="text-xs text-accent-red">{loadError ?? "Wise payout status could not be loaded."}</p>
        ) : (
          <>
            {!status.enabled && (
              <p className="rounded-lg border border-border/60 bg-surface/40 px-3 py-2 text-xs text-text-secondary">
                Wise transfers are paused on the platform right now. Earnings you queue stay queued
                and are sent when transfers resume.
              </p>
            )}

            {recipient && changing && status.bank_details ? (
              <div className="space-y-2">
                <p className="text-xs text-text-secondary">
                  A new bank account replaces {recipient.display_hint}. It waits a few days before its
                  first payout, and a payout not yet approved is put back in the queue.
                </p>
                {bankForm}
              </div>
            ) : recipient ? (
              <div className="rounded-lg border border-[#163300]/20 bg-[#9FE870]/10 px-3 py-3">
                <div className="flex items-start gap-3">
                  <div className="mt-0.5 flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-[#9FE870]/25">
                    {recipient.payable ? (
                      <CheckCircle className="h-4.5 w-4.5 text-[#163300] dark:text-[#9FE870]" />
                    ) : (
                      <Clock className="h-4.5 w-4.5 text-[#163300] dark:text-[#9FE870]" />
                    )}
                  </div>
                  <div className="min-w-0 flex-1">
                    <div className="flex flex-wrap items-center gap-2">
                      <p className="text-sm font-semibold text-text-primary" data-testid="wise-destination">
                        {recipient.display_hint}
                      </p>
                      <Badge className="border-current/20 bg-current/5 text-[10px] text-text-secondary">
                        {recipient.target_currency}
                      </Badge>
                    </div>
                    <p className="mt-0.5 text-xs text-text-secondary">
                      {recipient.payable
                        ? "Ready: Wise payouts go to this destination."
                        : `New destination: payouts to it start after ${when(recipient.payouts_enabled_after)}.`}
                    </p>
                    <div className="mt-2 flex flex-wrap gap-1">
                      {status.bank_details && (
                        <Button
                          variant="ghost"
                          size="sm"
                          className="h-7 px-2 text-xs text-text-muted"
                          onClick={() => setChanging(true)}
                          disabled={disconnecting}
                        >
                          <Landmark className="h-3 w-3" /> Change bank account
                        </Button>
                      )}
                      <Button
                        variant="ghost"
                        size="sm"
                        className="h-7 px-2 text-xs text-text-muted hover:text-accent-red hover:bg-accent-red/10"
                        onClick={() => setConfirmDisconnect(true)}
                        disabled={disconnecting}
                      >
                        {disconnecting ? (
                          <><Loader2 className="h-3 w-3 animate-spin" /> Stopping…</>
                        ) : (
                          <><Unlink className="h-3 w-3" /> Stop Wise payouts</>
                        )}
                      </Button>
                    </div>
                  </div>
                </div>
                <ConfirmDialog
                  open={confirmDisconnect}
                  title="Stop Wise payouts?"
                  description="Nothing more is sent to this destination. Earnings already queued for Wise stay queued until you set a destination again."
                  confirmLabel="Stop Wise payouts"
                  variant="danger"
                  onConfirm={handleDisconnect}
                  onCancel={() => setConfirmDisconnect(false)}
                />
              </div>
            ) : status.bank_details ? (
              bankForm
            ) : status.self_service ? (
              <form className="space-y-2" onSubmit={handleSave} data-testid="wise-email-form">
                <p className="text-xs text-text-secondary">
                  Enter the email address of your Wise account. New destinations wait a few days
                  before the first payout, and we email you about every change.
                </p>
                <Input
                  type="email"
                  required
                  autoComplete="email"
                  placeholder="Wise account email"
                  aria-label="Wise account email"
                  value={email}
                  onChange={(e) => setEmail(e.target.value)}
                />
                <Input
                  required
                  autoComplete="name"
                  placeholder="Account holder's full name"
                  aria-label="Account holder's full name"
                  value={holder}
                  onChange={(e) => setHolder(e.target.value)}
                />
                <select
                  aria-label="Payout currency"
                  className="h-9 w-full rounded-md border border-border bg-background px-3 text-sm text-text-primary"
                  value={currency}
                  onChange={(e) => setCurrency(e.target.value)}
                >
                  {(status.currencies.length ? status.currencies : [CURRENCY]).map((code) => (
                    <option key={code} value={code}>
                      {code}
                    </option>
                  ))}
                </select>
                {formError && <p className="text-xs text-accent-red">{formError}</p>}
                <Button type="submit" size="sm" className="w-full" disabled={saving}>
                  {saving ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : null}
                  Save Wise destination
                </Button>
              </form>
            ) : (
              <p className="text-xs text-text-secondary" data-testid="wise-support-setup">
                Wise destinations are set up by Xcelsior support for now. Email{" "}
                <span className="font-medium text-text-primary">{SUPPORT_EMAIL}</span> from your
                account email to be paid by Wise.
              </p>
            )}

            <div className="rounded-lg border border-border/50 bg-background/40 px-3 py-2.5 text-xs text-text-secondary">
              <p data-testid="wise-queued">
                Queued for Wise: <span className="font-semibold text-text-primary">{cad(status.queued_cad)} {CURRENCY}</span>
                {" "}from {status.queued_jobs} {status.queued_jobs === 1 ? "job" : "jobs"}
              </p>
              {status.latest_payout && (
                <p className="mt-1">
                  Last payout: {cad(status.latest_payout.amount_micros / 1_000_000)} {CURRENCY},{" "}
                  {status.latest_payout.status.replaceAll("_", " ")}
                  {status.latest_payout.sent_at ? `, sent ${when(status.latest_payout.sent_at)}` : ""}
                </p>
              )}
            </div>
          </>
        )}
      </CardContent>
    </Card>
  );
}
