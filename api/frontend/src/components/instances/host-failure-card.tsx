"use client";

import { useState } from "react";
import Link from "next/link";
import { ArrowRight, Loader2, ServerCrash } from "lucide-react";
import { toast } from "sonner";
import { Card } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { relaunchInstance, type Instance } from "@/lib/api";
import { formatMicros } from "@/lib/format-units";
import { useLocale } from "@/lib/locale";

/**
 * What a host failure did to this rental, and the front of the line on another machine.
 *
 * Shown only on a rental whose machine failed mid-run (`instance.host_failure`,
 * billing/host_failures.py): why the run ended, that nothing after the machine
 * stopped running it was billed, the failure credit, and the relaunch, which is
 * offered until it expires or was created at once if the renter chose that at
 * launch.
 */
export function HostFailureCard({
  instance,
  onRelaunched,
}: {
  instance: Instance;
  onRelaunched?: (jobId: string) => void;
}) {
  const { t } = useLocale();
  const [busy, setBusy] = useState(false);
  const [createdJobId, setCreatedJobId] = useState<string | null>(null);
  const failure = instance.host_failure;
  if (!failure) return null;
  const gpu = failure.gpu_model || instance.gpu_model || "GPU";
  const relaunch = failure.relaunch;
  const newJobId = createdJobId || relaunch.job_id || null;
  const offerOpen = !newJobId && relaunch.state === "offered" && relaunch.expires_at * 1000 > Date.now();

  async function onRelaunch() {
    setBusy(true);
    try {
      const res = await relaunchInstance(instance.job_id);
      setCreatedJobId(res.job_id);
      toast.success(t("dash.instances.host_failure_relaunched", { gpu }));
      onRelaunched?.(res.job_id);
    } catch (err) {
      toast.error(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  }

  const lines = [t(`dash.instances.host_failure_${failure.cause}`), t("dash.instances.host_failure_not_billed")];
  if (failure.credit_micros > 0) {
    lines.push(t("dash.instances.host_failure_credit", { amount: formatMicros(failure.credit_micros, { exact: true }) }));
  } else if (failure.credit_withheld === "limit_reached") {
    lines.push(
      t("dash.instances.host_failure_credit_limit", {
        limit: failure.credit_limit ?? 0,
        days: failure.credit_window_days ?? 0,
      }),
    );
  }
  if (createdJobId) lines.push(t("dash.instances.host_failure_relaunched", { gpu }));
  else if (relaunch.state === "started") lines.push(t("dash.instances.host_failure_started", { gpu }));
  else if (relaunch.state === "starting") lines.push(t("dash.instances.host_failure_starting", { gpu }));
  else if (offerOpen) {
    const time = new Date(relaunch.expires_at * 1000).toLocaleTimeString([], { hour: "numeric", minute: "2-digit" });
    lines.push(t("dash.instances.host_failure_offer", { gpu, time }));
  } else lines.push(t("dash.instances.host_failure_expired"));

  return (
    <Card className="flex items-start gap-3" data-testid="host-failure">
      <ServerCrash className="h-4 w-4 mt-0.5 shrink-0 text-accent-gold" aria-hidden />
      <div className="text-sm flex-1 min-w-0">
        <p className="font-semibold text-text-secondary">{t("dash.instances.host_failure_title")}</p>
        <p className="text-text-muted mt-0.5">{lines.join(" ")}</p>
        {(offerOpen || newJobId) && (
          <div className="mt-3">
            {newJobId ? (
              <Link
                href={`/dashboard/instances/${encodeURIComponent(newJobId)}`}
                className="inline-flex items-center gap-1.5 text-ice-blue hover:underline"
              >
                {t("dash.instances.host_failure_open_new")}
                <ArrowRight className="h-3.5 w-3.5" aria-hidden />
              </Link>
            ) : (
              <Button size="sm" onClick={onRelaunch} disabled={busy}>
                {busy && <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden />}
                {t("dash.instances.host_failure_relaunch", { gpu })}
              </Button>
            )}
          </div>
        )}
      </div>
    </Card>
  );
}
