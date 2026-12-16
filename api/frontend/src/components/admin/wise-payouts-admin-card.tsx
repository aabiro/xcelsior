"use client";

import { useCallback, useEffect, useState, type FormEvent } from "react";
import { AlertTriangle, CheckCircle, Layers, Link2, Loader2, RefreshCw } from "lucide-react";
import { toast } from "sonner";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { ConfirmDialog } from "@/components/ui/confirm-dialog";
import { WiseLogo } from "@/components/ui/payment-logos";
import { money } from "@/components/providers/balance-card";
import * as api from "@/lib/api";
import { errorMessage } from "@/lib/api-errors";
import { CURRENCY } from "@/lib/currency";

/**
 * The Wise payout rail for a platform admin: what is switched on, how much the
 * Wise balance needs, and each payout with the step it is waiting for.
 *
 * Switches and limits are server settings (`XCELSIOR_WISE_*`), shown here and
 * changed only in the server's environment. Approving a payout is a person's
 * decision: the routes refuse API keys, agents and connector tokens
 * (`routes/wise._require_wise_admin`). See billing/wise_payouts.py and the
 * runbook section "Wise payouts".
 */

const STATUS_TEXT: Record<string, string> = {
  pending_approval: "Waiting for approval",
  approved: "Approved: transfer is created on the next pass",
  creating: "Creating the transfer at Wise",
  unknown: "Wise did not answer: checking before retrying",
  awaiting_funding: "Transfer created: waiting for funds",
  funded: "Funded: Wise is sending it",
  sent: "Sent",
  needs_review: "Needs a person",
  rejected: "Rejected",
  released: "Released back to the queue",
};

const FILTERS: { value: string; label: string }[] = [
  { value: "", label: "All payouts" },
  { value: "pending_approval", label: "Waiting for approval" },
  { value: "awaiting_funding", label: "Waiting for funds" },
  { value: "needs_review", label: "Needs a person" },
  { value: "sent", label: "Sent" },
];

const SYNCABLE = new Set(["creating", "unknown", "awaiting_funding", "funded", "needs_review"]);

function dollars(value: number | undefined): string {
  return value == null ? "" : money(Math.round(value * 1_000_000));
}

function when(value: string | null | undefined): string {
  if (!value) return "";
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? "" : date.toLocaleString();
}

function Switch({ label, on, onText = "On", offText = "Off" }: { label: string; on: boolean; onText?: string; offText?: string }) {
  return (
    <div className="flex items-center justify-between gap-2 rounded-md border border-border/50 px-2.5 py-1.5 text-xs">
      <span className="text-text-secondary">{label}</span>
      <span className={on ? "font-medium text-emerald" : "font-medium text-text-muted"}>{on ? onText : offText}</span>
    </div>
  );
}

type Pending =
  | { kind: "approve"; payout: api.WisePayout }
  | { kind: "release"; payout: api.WisePayout }
  | null;

export function WisePayoutsAdminCard() {
  const [status, setStatus] = useState<api.WiseRailStatus | null>(null);
  const [payouts, setPayouts] = useState<api.WisePayout[]>([]);
  const [filter, setFilter] = useState("");
  const [loading, setLoading] = useState(true);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [pending, setPending] = useState<Pending>(null);
  const [linkProvider, setLinkProvider] = useState("");
  const [linkRecipient, setLinkRecipient] = useState("");

  const load = useCallback(async () => {
    try {
      const [s, p] = await Promise.all([api.fetchAdminWiseStatus(), api.fetchAdminWisePayouts(filter || undefined)]);
      setStatus(s.wise);
      setPayouts(p.payouts);
      setLoadError(null);
    } catch (err) {
      setLoadError(errorMessage(err, "Wise payouts could not be loaded."));
    } finally {
      setLoading(false);
    }
  }, [filter]);

  useEffect(() => {
    void load();
  }, [load]);

  const act = async (key: string, run: () => Promise<unknown>, done: string | ((result: unknown) => string)) => {
    setBusy(key);
    try {
      const result = await run();
      toast.success(typeof done === "function" ? done(result) : done);
      await load();
    } catch (err) {
      toast.error(errorMessage(err, "That did not work."));
    } finally {
      setBusy(null);
    }
  };

  const confirmPending = () => {
    const next = pending;
    setPending(null);
    if (!next) return;
    const { payout } = next;
    if (next.kind === "approve") {
      void act(`approve-${payout.id}`, () => api.approveAdminWisePayout(payout.id), `Payout #${payout.id} approved.`);
    } else {
      void act(
        `release-${payout.id}`,
        () => api.releaseAdminWisePayout(payout.id, payout.wise_transfer_id == null),
        `Payout #${payout.id} released; its earnings are queued again.`,
      );
    }
  };

  const link = (event: FormEvent) => {
    event.preventDefault();
    const provider = linkProvider.trim();
    const recipient = Number(linkRecipient.trim());
    if (!provider || !Number.isInteger(recipient) || recipient <= 0) {
      toast.error("Enter the provider id and the Wise recipient id (a whole number).");
      return;
    }
    void act(
      "link",
      () => api.linkAdminWiseRecipient(provider, recipient),
      (result) => {
        const r = (result as { recipient?: api.ProviderWiseRecipient; changed?: boolean }) ?? {};
        return r.changed === false
          ? "That recipient was already the destination; nothing changed."
          : `Linked ${r.recipient?.display_hint ?? "the recipient"}. The provider was emailed and the cool-off started.`;
      },
    );
  };

  const shortfall = status?.top_up_needed_cad ?? 0;
  const shortfallIfApproved = status?.top_up_needed_if_all_approved_cad ?? 0;

  return (
    <Card data-testid="wise-payouts-admin">
      <CardHeader className="flex flex-row items-start justify-between gap-3">
        <div>
          <CardTitle className="flex items-center gap-2.5">
            <WiseLogo />
            <span className="text-sm font-normal text-text-secondary">Payouts</span>
            {status && (
              <Badge className="border-current/20 bg-current/5 text-[10px] text-text-secondary">{status.environment}</Badge>
            )}
          </CardTitle>
          <CardDescription className="mt-1">
            Earnings queued for Wise become one payout per provider. Each payout waits for your approval,
            then Wise sends it from the {CURRENCY} balance.
          </CardDescription>
        </div>
        <Button variant="ghost" size="sm" aria-label="Refresh Wise payouts" onClick={() => void load()} disabled={busy !== null}>
          <RefreshCw className="h-4 w-4" />
        </Button>
      </CardHeader>
      <CardContent className="space-y-5">
        {loading ? (
          <p className="flex items-center gap-2 text-sm text-text-muted">
            <Loader2 className="h-4 w-4 animate-spin" /> Loading…
          </p>
        ) : loadError || !status ? (
          <p className="text-sm text-accent-red">{loadError ?? "Wise payouts could not be loaded."}</p>
        ) : !status.configured ? (
          <p className="text-sm text-text-secondary" data-testid="wise-not-configured">
            Wise is not configured on this server. Set the Wise API token and profile id in the server
            environment, as the runbook&apos;s Wise section describes.
          </p>
        ) : (
          <>
            <section className="grid gap-2 sm:grid-cols-2 lg:grid-cols-4" aria-label="Wise settings">
              <Switch label="Payouts" on={status.enabled} />
              <Switch label="Funding" on={status.auto_fund} onText="From balance" offText="Manual" />
              <Switch label="Bank details by providers" on={Boolean(status.bank_details)} />
              <Switch label="Email destinations" on={status.email_recipients} />
            </section>
            <p className="text-xs text-text-muted">
              Minimum {dollars(status.min_payout_cad)} · at most {dollars(status.max_payout_cad)} a payout and{" "}
              {dollars(status.daily_cap_cad)} a day · new destinations wait {status.cooloff_hours} h · pays out in{" "}
              {status.target_currencies.join(", ")}. Changed in the server environment.
            </p>

            <section className="space-y-2" data-testid="wise-funding">
              <h3 className="text-sm font-semibold">Wise balance</h3>
              {status.balance_error ? (
                <p className="flex items-center gap-2 text-xs text-accent-red">
                  <AlertTriangle className="h-3.5 w-3.5" /> The balance could not be read ({status.balance_error}).
                </p>
              ) : (
                <div className="grid gap-2 sm:grid-cols-3">
                  <div className="rounded-lg border border-border/60 px-3 py-2">
                    <p className="text-xs text-text-muted">In the {CURRENCY} balance</p>
                    <p className="font-mono text-sm">{dollars(status.balance_cad)}</p>
                  </div>
                  <div className="rounded-lg border border-border/60 px-3 py-2">
                    <p className="text-xs text-text-muted">Approved, not yet paid</p>
                    <p className="font-mono text-sm">{dollars(status.committed_cad)}</p>
                  </div>
                  <div
                    className={
                      shortfall > 0
                        ? "rounded-lg border border-accent-red/40 bg-accent-red/5 px-3 py-2"
                        : "rounded-lg border border-border/60 px-3 py-2"
                    }
                    data-testid="wise-top-up"
                  >
                    <p className="text-xs text-text-muted">Add to the balance</p>
                    {shortfall > 0 ? (
                      <p className="font-mono text-sm font-semibold text-accent-red">{dollars(shortfall)}</p>
                    ) : (
                      <p className="flex items-center gap-1 text-sm text-emerald">
                        <CheckCircle className="h-3.5 w-3.5" /> Nothing
                      </p>
                    )}
                    {shortfallIfApproved > shortfall && (
                      <p className="text-[11px] text-text-muted">
                        {dollars(shortfallIfApproved)} if everything waiting is approved
                      </p>
                    )}
                  </div>
                </div>
              )}
            </section>

            <section className="space-y-2">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h3 className="text-sm font-semibold">Payouts</h3>
                <div className="flex flex-wrap items-center gap-2">
                  <select
                    aria-label="Show payouts"
                    className="h-8 rounded-md border border-border bg-background px-2 text-xs text-text-primary"
                    value={filter}
                    onChange={(e) => setFilter(e.target.value)}
                  >
                    {FILTERS.map((f) => (
                      <option key={f.value} value={f.value}>
                        {f.label}
                      </option>
                    ))}
                  </select>
                  <Button
                    size="sm"
                    variant="outline"
                    disabled={busy !== null}
                    onClick={() =>
                      act(
                        "batch",
                        () => api.batchAdminWisePayouts(),
                        (result) => {
                          const r = result as { created?: number[]; skipped?: Record<string, string> };
                          const made = r.created?.length ?? 0;
                          const skipped = Object.keys(r.skipped ?? {}).length;
                          return `${made} payout${made === 1 ? "" : "s"} made for approval${skipped ? `, ${skipped} provider${skipped === 1 ? "" : "s"} skipped` : ""}.`;
                        },
                      )
                    }
                  >
                    {busy === "batch" ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Layers className="h-3.5 w-3.5" />}
                    Batch queued earnings now
                  </Button>
                </div>
              </div>
              {payouts.length === 0 ? (
                <p className="text-xs text-text-muted">No payouts{filter ? " in this state" : " yet"}.</p>
              ) : (
                payouts.map((p) => (
                  <div
                    key={p.id}
                    data-testid={`wise-payout-${p.id}`}
                    className="flex flex-col gap-2 rounded-lg border border-border/60 px-3 py-2 sm:flex-row sm:items-center sm:justify-between"
                  >
                    <div className="min-w-0 flex-1 text-sm">
                      <p>
                        <span className="text-text-muted">#{p.id}</span>{" "}
                        <span className="font-mono">{money(p.amount_micros)}</span> to{" "}
                        <span className="font-mono text-xs">{p.provider_id}</span> in {p.target_currency}
                        {p.split_count ? <span className="text-text-muted"> · {p.split_count} earnings</span> : null}
                      </p>
                      <p className="text-xs text-text-muted">
                        {STATUS_TEXT[p.status] ?? p.status}
                        {p.wise_state ? ` · Wise: ${p.wise_state.replaceAll("_", " ")}` : ""}
                        {p.fee_micros != null ? ` · fee ${money(p.fee_micros)}` : ""}
                        {p.approved_by ? ` · approved by ${p.approved_by}` : ""}
                        {` · ${when(p.sent_at ?? p.created_at)}`}
                      </p>
                      {p.error && <p className="text-xs text-accent-red">{p.error}</p>}
                    </div>
                    <div className="flex shrink-0 gap-2">
                      {p.status === "pending_approval" && (
                        <>
                          <Button size="sm" disabled={busy !== null} onClick={() => setPending({ kind: "approve", payout: p })}>
                            Approve
                          </Button>
                          <Button
                            size="sm"
                            variant="outline"
                            disabled={busy !== null}
                            onClick={() =>
                              act(
                                `reject-${p.id}`,
                                () => api.rejectAdminWisePayout(p.id, "Not approved after review"),
                                `Payout #${p.id} rejected; its earnings are queued again.`,
                              )
                            }
                          >
                            Reject
                          </Button>
                        </>
                      )}
                      {p.status === "needs_review" && (
                        <Button size="sm" variant="outline" disabled={busy !== null} onClick={() => setPending({ kind: "release", payout: p })}>
                          Release
                        </Button>
                      )}
                      {p.wise_transfer_id != null && SYNCABLE.has(p.status) && (
                        <Button
                          size="sm"
                          variant="ghost"
                          disabled={busy !== null}
                          onClick={() => act(`sync-${p.id}`, () => api.syncAdminWisePayout(p.id), `Payout #${p.id} checked with Wise.`)}
                        >
                          {busy === `sync-${p.id}` ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <RefreshCw className="h-3.5 w-3.5" />}
                          Check Wise
                        </Button>
                      )}
                    </div>
                  </div>
                ))
              )}
            </section>

            <form className="space-y-2" onSubmit={link} data-testid="wise-link-recipient">
              <h3 className="text-sm font-semibold">Link a recipient for a provider</h3>
              <p className="text-xs text-text-muted">
                For a provider support sets up: the recipient must already exist in the Wise account.
                Linking starts the cool-off and emails the provider.
              </p>
              <div className="flex flex-wrap gap-2">
                <Input
                  aria-label="Provider id"
                  placeholder="Provider id"
                  className="max-w-xs"
                  value={linkProvider}
                  onChange={(e) => setLinkProvider(e.target.value)}
                />
                <Input
                  aria-label="Wise recipient id"
                  placeholder="Wise recipient id"
                  inputMode="numeric"
                  className="max-w-[12rem]"
                  value={linkRecipient}
                  onChange={(e) => setLinkRecipient(e.target.value)}
                />
                <Button type="submit" size="sm" variant="outline" disabled={busy !== null}>
                  {busy === "link" ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Link2 className="h-3.5 w-3.5" />}
                  Link
                </Button>
              </div>
            </form>
          </>
        )}

        <ConfirmDialog
          open={pending !== null}
          title={
            pending?.kind === "approve"
              ? `Approve payout #${pending.payout.id}?`
              : `Release payout #${pending?.payout.id ?? ""}?`
          }
          description={
            !pending
              ? ""
              : pending.kind === "approve"
                ? `${money(pending.payout.amount_micros)} to ${pending.payout.provider_id} in ${pending.payout.target_currency}. Wise creates the transfer on the next pass${status?.auto_fund ? " and pays it from the balance" : "; you fund it in Wise"}.`
                : pending.payout.wise_transfer_id == null
                  ? `This payout has no transfer on record. Release it only if you looked in Wise and found no transfer with the reference XCL-${pending.payout.id}. Its earnings go back in the queue.`
                  : `Wise is asked again first; the release is refused unless Wise says transfer ${pending.payout.wise_transfer_id} was cancelled or refunded. Its earnings go back in the queue.`
          }
          confirmLabel={pending?.kind === "approve" ? "Approve payout" : "Release payout"}
          variant={pending?.kind === "release" ? "danger" : "default"}
          onConfirm={confirmPending}
          onCancel={() => setPending(null)}
        />
      </CardContent>
    </Card>
  );
}
