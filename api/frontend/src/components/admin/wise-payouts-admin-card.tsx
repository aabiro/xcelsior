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
import { useLocale } from "@/lib/locale";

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

const STATUS_KEYS: Record<string, string> = {
  pending_approval: "dash.wise_admin.status_pending_approval",
  approved: "dash.wise_admin.status_approved",
  creating: "dash.wise_admin.status_creating",
  unknown: "dash.wise_admin.status_unknown",
  awaiting_funding: "dash.wise_admin.status_awaiting_funding",
  funded: "dash.wise_admin.status_funded",
  sent: "dash.wise_admin.status_sent",
  needs_review: "dash.wise_admin.status_needs_review",
  rejected: "dash.wise_admin.status_rejected",
  released: "dash.wise_admin.status_released",
};

const FILTERS: { value: string; labelKey: string }[] = [
  { value: "", labelKey: "dash.wise_admin.filter_all" },
  { value: "pending_approval", labelKey: "dash.wise_admin.status_pending_approval" },
  { value: "awaiting_funding", labelKey: "dash.wise_admin.filter_awaiting_funding" },
  { value: "needs_review", labelKey: "dash.wise_admin.status_needs_review" },
  { value: "sent", labelKey: "dash.wise_admin.status_sent" },
];

const SYNCABLE = new Set(["creating", "unknown", "awaiting_funding", "funded", "needs_review"]);

function dollars(value: number | undefined): string {
  return value == null ? "" : money(Math.round(value * 1_000_000));
}

function when(value: string | null | undefined, locale: string): string {
  if (!value) return "";
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? "" : date.toLocaleString(locale === "fr" ? "fr-CA" : "en-CA");
}

function Switch({ label, on, onText, offText }: { label: string; on: boolean; onText: string; offText: string }) {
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
  const { t, displayLocale } = useLocale();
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
      // "" stands for the translated fallback, so a language switch does not reload.
      setLoadError(errorMessage(err, ""));
    } finally {
      setLoading(false);
    }
  }, [filter]);

  useEffect(() => {
    void load();
  }, [load]);

  const plural = (count: number, one: string, other: string) =>
    t(new Intl.PluralRules(displayLocale).select(count) === "one" ? one : other, { count });

  const act = async (key: string, run: () => Promise<unknown>, done: string | ((result: unknown) => string)) => {
    setBusy(key);
    try {
      const result = await run();
      toast.success(typeof done === "function" ? done(result) : done);
      await load();
    } catch (err) {
      toast.error(errorMessage(err, t("dash.wise_admin.action_failed")));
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
      void act(
        `approve-${payout.id}`,
        () => api.approveAdminWisePayout(payout.id),
        t("dash.wise_admin.approved", { id: payout.id }),
      );
    } else {
      void act(
        `release-${payout.id}`,
        () => api.releaseAdminWisePayout(payout.id, payout.wise_transfer_id == null),
        t("dash.wise_admin.released", { id: payout.id }),
      );
    }
  };

  const link = (event: FormEvent) => {
    event.preventDefault();
    const provider = linkProvider.trim();
    const recipient = Number(linkRecipient.trim());
    if (!provider || !Number.isInteger(recipient) || recipient <= 0) {
      toast.error(t("dash.wise_admin.link_invalid"));
      return;
    }
    void act(
      "link",
      () => api.linkAdminWiseRecipient(provider, recipient),
      (result) => {
        const r = (result as { recipient?: api.ProviderWiseRecipient; changed?: boolean }) ?? {};
        if (r.changed === false) return t("dash.wise_admin.link_unchanged");
        return r.recipient?.display_hint
          ? t("dash.wise_admin.linked", { recipient: r.recipient.display_hint })
          : t("dash.wise_admin.linked_plain");
      },
    );
  };

  const shortfall = status?.top_up_needed_cad ?? 0;
  const shortfallIfApproved = status?.top_up_needed_if_all_approved_cad ?? 0;
  const on = t("dash.wise_admin.on");
  const off = t("dash.wise_admin.off");

  const describe = (p: Exclude<Pending, null>): string => {
    const { payout } = p;
    if (p.kind === "approve") {
      const vars = { amount: money(payout.amount_micros), provider: payout.provider_id, currency: payout.target_currency };
      return status?.auto_fund
        ? t("dash.wise_admin.approve_desc_auto", vars)
        : t("dash.wise_admin.approve_desc_manual", vars);
    }
    return payout.wise_transfer_id == null
      ? t("dash.wise_admin.release_desc_no_transfer", { reference: `XCL-${payout.id}` })
      : t("dash.wise_admin.release_desc_transfer", { transfer: payout.wise_transfer_id });
  };

  return (
    <Card data-testid="wise-payouts-admin">
      <CardHeader className="flex flex-row items-start justify-between gap-3">
        <div>
          <CardTitle className="flex items-center gap-2.5">
            <WiseLogo />
            <span className="text-sm font-normal text-text-secondary">{t("dash.wise_admin.title")}</span>
            {status && (
              <Badge className="border-current/20 bg-current/5 text-[10px] text-text-secondary">{status.environment}</Badge>
            )}
          </CardTitle>
          <CardDescription className="mt-1">{t("dash.wise_admin.desc", { currency: CURRENCY })}</CardDescription>
        </div>
        <Button
          variant="ghost"
          size="sm"
          aria-label={t("dash.wise_admin.refresh")}
          onClick={() => void load()}
          disabled={busy !== null}
        >
          <RefreshCw className="h-4 w-4" />
        </Button>
      </CardHeader>
      <CardContent className="space-y-5">
        {loading ? (
          <p className="flex items-center gap-2 text-sm text-text-muted">
            <Loader2 className="h-4 w-4 animate-spin" /> {t("common.loading")}
          </p>
        ) : loadError !== null || !status ? (
          <p className="text-sm text-accent-red">{loadError || t("dash.wise_admin.load_error")}</p>
        ) : !status.configured ? (
          <p className="text-sm text-text-secondary" data-testid="wise-not-configured">
            {t("dash.wise_admin.not_configured")}
          </p>
        ) : (
          <>
            <section className="grid gap-2 sm:grid-cols-2 lg:grid-cols-4" aria-label={t("dash.wise_admin.settings")}>
              <Switch label={t("dash.wise_admin.title")} on={status.enabled} onText={on} offText={off} />
              <Switch
                label={t("dash.wise_admin.funding")}
                on={status.auto_fund}
                onText={t("dash.wise_admin.funding_auto")}
                offText={t("dash.wise_admin.funding_manual")}
              />
              <Switch label={t("dash.wise_admin.bank_details")} on={Boolean(status.bank_details)} onText={on} offText={off} />
              <Switch label={t("dash.wise_admin.email_destinations")} on={status.email_recipients} onText={on} offText={off} />
            </section>
            <p className="text-xs text-text-muted">
              {t("dash.wise_admin.limits", {
                min: dollars(status.min_payout_cad),
                max: dollars(status.max_payout_cad),
                daily: dollars(status.daily_cap_cad),
                hours: status.cooloff_hours,
                currencies: status.target_currencies.join(", "),
              })}
            </p>

            <section className="space-y-2" data-testid="wise-funding">
              <h3 className="text-sm font-semibold">{t("dash.wise_admin.balance_title")}</h3>
              {status.balance_error ? (
                <p className="flex items-center gap-2 text-xs text-accent-red">
                  <AlertTriangle className="h-3.5 w-3.5" />{" "}
                  {t("dash.wise_admin.balance_error", { error: status.balance_error })}
                </p>
              ) : (
                <div className="grid gap-2 sm:grid-cols-3">
                  <div className="rounded-lg border border-border/60 px-3 py-2">
                    <p className="text-xs text-text-muted">{t("dash.wise_admin.in_balance", { currency: CURRENCY })}</p>
                    <p className="font-mono text-sm">{dollars(status.balance_cad)}</p>
                  </div>
                  <div className="rounded-lg border border-border/60 px-3 py-2">
                    <p className="text-xs text-text-muted">{t("dash.wise_admin.committed")}</p>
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
                    <p className="text-xs text-text-muted">{t("dash.wise_admin.add_to_balance")}</p>
                    {shortfall > 0 ? (
                      <p className="font-mono text-sm font-semibold text-accent-red">{dollars(shortfall)}</p>
                    ) : (
                      <p className="flex items-center gap-1 text-sm text-emerald">
                        <CheckCircle className="h-3.5 w-3.5" /> {t("dash.wise_admin.nothing")}
                      </p>
                    )}
                    {shortfallIfApproved > shortfall && (
                      <p className="text-[11px] text-text-muted">
                        {t("dash.wise_admin.if_all_approved", { amount: dollars(shortfallIfApproved) })}
                      </p>
                    )}
                  </div>
                </div>
              )}
            </section>

            <section className="space-y-2">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h3 className="text-sm font-semibold">{t("dash.wise_admin.title")}</h3>
                <div className="flex flex-wrap items-center gap-2">
                  <select
                    aria-label={t("dash.wise_admin.show")}
                    className="h-8 rounded-md border border-border bg-background px-2 text-xs text-text-primary"
                    value={filter}
                    onChange={(e) => setFilter(e.target.value)}
                  >
                    {FILTERS.map((f) => (
                      <option key={f.value} value={f.value}>
                        {t(f.labelKey)}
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
                          const madeText = plural(made, "dash.wise_admin.batch_made_one", "dash.wise_admin.batch_made_other");
                          const skippedText = skipped
                            ? plural(skipped, "dash.wise_admin.batch_skipped_one", "dash.wise_admin.batch_skipped_other")
                            : "";
                          return `${madeText}${skippedText}.`;
                        },
                      )
                    }
                  >
                    {busy === "batch" ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Layers className="h-3.5 w-3.5" />}
                    {t("dash.wise_admin.batch")}
                  </Button>
                </div>
              </div>
              {payouts.length === 0 ? (
                <p className="text-xs text-text-muted">
                  {filter ? t("dash.wise_admin.none_in_state") : t("dash.wise_admin.none_yet")}
                </p>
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
                        <span className="font-mono">{money(p.amount_micros)}</span> {t("dash.wise_admin.row_to")}{" "}
                        <span className="font-mono text-xs">{p.provider_id}</span>{" "}
                        {t("dash.wise_admin.row_in", { currency: p.target_currency })}
                        {p.split_count ? (
                          <span className="text-text-muted">
                            {" · "}
                            {t("dash.wise_admin.row_earnings", { count: p.split_count })}
                          </span>
                        ) : null}
                      </p>
                      <p className="text-xs text-text-muted">
                        {STATUS_KEYS[p.status] ? t(STATUS_KEYS[p.status]) : p.status}
                        {p.wise_state ? ` · Wise: ${p.wise_state.replaceAll("_", " ")}` : ""}
                        {p.fee_micros != null ? ` · ${t("dash.wise_admin.row_fee", { fee: money(p.fee_micros) })}` : ""}
                        {p.approved_by ? ` · ${t("dash.wise_admin.row_approved_by", { who: p.approved_by })}` : ""}
                        {` · ${when(p.sent_at ?? p.created_at, displayLocale)}`}
                      </p>
                      {p.error && <p className="text-xs text-accent-red">{p.error}</p>}
                    </div>
                    <div className="flex shrink-0 gap-2">
                      {p.status === "pending_approval" && (
                        <>
                          <Button size="sm" disabled={busy !== null} onClick={() => setPending({ kind: "approve", payout: p })}>
                            {t("dash.wise_admin.approve")}
                          </Button>
                          <Button
                            size="sm"
                            variant="outline"
                            disabled={busy !== null}
                            onClick={() =>
                              act(
                                `reject-${p.id}`,
                                // Stored with the payout for the audit trail, so it stays in one language.
                                () => api.rejectAdminWisePayout(p.id, "Not approved after review"),
                                t("dash.wise_admin.rejected", { id: p.id }),
                              )
                            }
                          >
                            {t("dash.wise_admin.reject")}
                          </Button>
                        </>
                      )}
                      {p.status === "needs_review" && (
                        <Button size="sm" variant="outline" disabled={busy !== null} onClick={() => setPending({ kind: "release", payout: p })}>
                          {t("dash.wise_admin.release")}
                        </Button>
                      )}
                      {p.wise_transfer_id != null && SYNCABLE.has(p.status) && (
                        <Button
                          size="sm"
                          variant="ghost"
                          disabled={busy !== null}
                          onClick={() =>
                            act(`sync-${p.id}`, () => api.syncAdminWisePayout(p.id), t("dash.wise_admin.checked", { id: p.id }))
                          }
                        >
                          {busy === `sync-${p.id}` ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <RefreshCw className="h-3.5 w-3.5" />}
                          {t("dash.wise_admin.check")}
                        </Button>
                      )}
                    </div>
                  </div>
                ))
              )}
            </section>

            <form className="space-y-2" onSubmit={link} data-testid="wise-link-recipient">
              <h3 className="text-sm font-semibold">{t("dash.wise_admin.link_title")}</h3>
              <p className="text-xs text-text-muted">{t("dash.wise_admin.link_help")}</p>
              <div className="flex flex-wrap gap-2">
                <Input
                  aria-label={t("dash.wise_admin.provider_id")}
                  placeholder={t("dash.wise_admin.provider_id")}
                  className="max-w-xs"
                  value={linkProvider}
                  onChange={(e) => setLinkProvider(e.target.value)}
                />
                <Input
                  aria-label={t("dash.wise_admin.recipient_id")}
                  placeholder={t("dash.wise_admin.recipient_id")}
                  inputMode="numeric"
                  className="max-w-[12rem]"
                  value={linkRecipient}
                  onChange={(e) => setLinkRecipient(e.target.value)}
                />
                <Button type="submit" size="sm" variant="outline" disabled={busy !== null}>
                  {busy === "link" ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Link2 className="h-3.5 w-3.5" />}
                  {t("dash.wise_admin.link")}
                </Button>
              </div>
            </form>
          </>
        )}

        <ConfirmDialog
          open={pending !== null}
          title={
            pending?.kind === "approve"
              ? t("dash.wise_admin.approve_title", { id: pending.payout.id })
              : t("dash.wise_admin.release_title", { id: pending?.payout.id ?? "" })
          }
          description={pending ? describe(pending) : ""}
          confirmLabel={pending?.kind === "approve" ? t("dash.wise_admin.approve_confirm") : t("dash.wise_admin.release_confirm")}
          cancelLabel={t("common.cancel")}
          variant={pending?.kind === "release" ? "danger" : "default"}
          onConfirm={confirmPending}
          onCancel={() => setPending(null)}
        />
      </CardContent>
    </Card>
  );
}
