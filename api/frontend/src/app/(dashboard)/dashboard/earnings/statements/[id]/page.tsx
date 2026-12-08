"use client";

import { useEffect, useState } from "react";
import Link from "next/link";
import { useParams } from "next/navigation";
import { ArrowLeft, Loader2, Printer } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Card, CardContent } from "@/components/ui/card";
import { money } from "@/components/providers/balance-card";
import { useAuth } from "@/lib/auth";
import * as api from "@/lib/api";
import { errorMessage } from "@/lib/api-errors";

/**
 * A payout statement: what one withdrawal paid for, job by job.
 *
 * Each job shows what the renter was charged, Xcelsior's fee and the
 * provider's share; deductions (a dispute, a refund for a host's fault) are
 * listed after them. Printable, so it can serve as the provider's receipt.
 */

const STATUS_TEXT: Record<api.ProviderWithdrawal["status"], string> = {
  held: "Held (first withdrawal)",
  review: "In review",
  processing: "Sending",
  paid: "Paid",
  cancelled: "Cancelled",
};

const REASON_TEXT: Record<string, string> = {
  dispute: "Renter dispute",
  host_fault_refund: "Refund for a failure on the host",
  correction: "Correction",
};

function when(value: string | null | undefined): string {
  if (!value) return "";
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? "" : date.toLocaleDateString();
}

export default function WithdrawalStatementPage() {
  const params = useParams<{ id: string }>();
  const { user } = useAuth();
  const providerId = user?.provider_id || user?.customer_id || user?.user_id || "";
  const withdrawalId = Number(params?.id);
  const [statement, setStatement] = useState<api.WithdrawalStatement | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!providerId || !Number.isFinite(withdrawalId)) return;
    let cancelled = false;
    api
      .fetchWithdrawalStatement(providerId, withdrawalId)
      .then((res) => { if (!cancelled) setStatement(res.statement); })
      .catch((err) => { if (!cancelled) setError(errorMessage(err, "The statement could not be loaded.")); });
    return () => { cancelled = true; };
  }, [providerId, withdrawalId]);

  if (error) {
    return <p className="text-sm text-accent-red">{error}</p>;
  }
  if (!statement) {
    return (
      <p className="flex items-center gap-2 text-sm text-text-muted">
        <Loader2 className="h-4 w-4 animate-spin" /> Loading statement…
      </p>
    );
  }

  const w = statement.withdrawal;
  const { totals } = statement;
  return (
    <div className="space-y-6 max-w-4xl">
      <div className="flex flex-wrap items-center justify-between gap-3 print:hidden">
        <Link
          href="/dashboard/earnings"
          className="inline-flex items-center gap-1.5 text-sm text-text-muted hover:text-text-primary"
        >
          <ArrowLeft className="h-4 w-4" /> Earnings
        </Link>
        <Button variant="outline" size="sm" onClick={() => window.print()}>
          <Printer className="h-3.5 w-3.5" /> Print
        </Button>
      </div>

      <Card>
        <CardContent className="space-y-6 pt-6">
          <div className="flex flex-wrap items-start justify-between gap-4">
            <div>
              <h1 className="text-xl font-bold">Payout statement</h1>
              <p className="text-sm text-text-muted">Withdrawal #{w.id}</p>
            </div>
            <div className="text-right text-sm">
              <p className="font-semibold">Xcelsior</p>
              <p className="text-text-muted">support@xcelsior.ca</p>
            </div>
          </div>

          <dl className="grid grid-cols-1 gap-x-8 gap-y-2 text-sm sm:grid-cols-2">
            <div>
              <dt className="text-xs text-text-muted">Paid to</dt>
              <dd>{statement.provider.legal_name || statement.provider.email}</dd>
              {statement.provider.gst_hst_number && (
                <dd className="text-xs text-text-muted">GST/HST {statement.provider.gst_hst_number}</dd>
              )}
            </div>
            <div>
              <dt className="text-xs text-text-muted">Status</dt>
              <dd data-testid="statement-status">
                {STATUS_TEXT[w.status]}
                {w.paid_at ? `, ${when(w.paid_at)}` : ""}
              </dd>
            </div>
            <div>
              <dt className="text-xs text-text-muted">Method</dt>
              <dd>{statement.method === "wise" ? "Wise bank transfer" : "Stripe transfer"}</dd>
            </div>
            <div>
              <dt className="text-xs text-text-muted">Reference</dt>
              <dd className="font-mono text-xs break-all">{statement.reference || "Not sent yet"}</dd>
            </div>
            <div>
              <dt className="text-xs text-text-muted">Requested</dt>
              <dd>{when(w.created_at)}</dd>
            </div>
          </dl>

          <div className="overflow-x-auto">
            <table className="w-full text-sm" data-testid="statement-jobs">
              <thead>
                <tr className="border-b border-border text-left text-xs text-text-muted">
                  <th className="pb-2 pr-3 font-medium">Job</th>
                  <th className="pb-2 pr-3 font-medium">Billed</th>
                  <th className="pb-2 pr-3 text-right font-medium">Renter paid</th>
                  <th className="pb-2 pr-3 text-right font-medium">Xcelsior fee</th>
                  <th className="pb-2 text-right font-medium">Your earnings</th>
                </tr>
              </thead>
              <tbody>
                {statement.jobs.map((job, i) => (
                  <tr key={`${job.job_id}-${i}`} className="border-b border-border/50">
                    <td className="py-2 pr-3">
                      <span className="block">{job.job_name || job.job_id}</span>
                      {job.job_name && <span className="block font-mono text-[11px] text-text-muted">{job.job_id}</span>}
                    </td>
                    <td className="py-2 pr-3 text-text-muted">{when(job.earned_at)}</td>
                    <td className="py-2 pr-3 text-right font-mono">{money(job.charged_micros)}</td>
                    <td className="py-2 pr-3 text-right font-mono text-text-muted">
                      {money(job.platform_fee_micros)}
                      <span className="ml-1 text-[11px]">({job.platform_fee_pct}%)</span>
                    </td>
                    <td className="py-2 text-right font-mono">{money(job.earnings_micros)}</td>
                  </tr>
                ))}
                {statement.deductions.map((d, i) => (
                  <tr key={`deduction-${i}`} className="border-b border-border/50">
                    <td className="py-2 pr-3" colSpan={2}>
                      {REASON_TEXT[d.reason] ?? d.reason}
                      {d.job_id ? <span className="ml-1 font-mono text-[11px] text-text-muted">{d.job_id}</span> : null}
                      {d.note ? <span className="block text-xs text-text-muted">{d.note}</span> : null}
                    </td>
                    <td className="py-2 pr-3" colSpan={2} />
                    <td className="py-2 text-right font-mono text-accent-red">{money(d.amount_micros)}</td>
                  </tr>
                ))}
              </tbody>
              <tfoot className="text-sm">
                <tr>
                  <td className="pt-3 pr-3 font-medium" colSpan={2}>Totals</td>
                  <td className="pt-3 pr-3 text-right font-mono">{money(totals.charged_micros)}</td>
                  <td className="pt-3 pr-3 text-right font-mono text-text-muted">{money(totals.platform_fee_micros)}</td>
                  <td className="pt-3 text-right font-mono">{money(totals.earnings_micros)}</td>
                </tr>
                {totals.deductions_micros !== 0 && (
                  <tr>
                    <td className="pt-1 pr-3 text-text-muted" colSpan={4}>Deductions</td>
                    <td className="pt-1 text-right font-mono text-accent-red">{money(totals.deductions_micros)}</td>
                  </tr>
                )}
                <tr>
                  <td className="pt-2 pr-3 text-base font-semibold" colSpan={4}>Paid to you (CAD)</td>
                  <td className="pt-2 text-right font-mono text-base font-semibold" data-testid="statement-paid">
                    {money(totals.paid_micros)}
                  </td>
                </tr>
              </tfoot>
            </table>
          </div>

          <p className="text-xs text-text-muted">
            Amounts are in Canadian dollars. Xcelsior&apos;s fee is its share of what the renter paid
            for your GPU time; the rest is yours. Keep this statement with your records for tax.
          </p>
        </CardContent>
      </Card>
    </div>
  );
}
