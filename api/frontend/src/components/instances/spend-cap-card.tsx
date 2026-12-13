"use client";

/**
 * An instance's spending limit: how much of it is used, how long the rest lasts
 * at the instance's rate, and a way for a person to raise it.
 *
 * A launch can carry a limit (`max_spend_micros`) that the billing loop
 * enforces by stopping the instance just before reaching it. The approval page
 * shows the limit being approved; this card shows it being used, so the person
 * who approved "ten minutes" can see the ten minutes run out and add more.
 *
 * Raising the limit from here applies immediately: it is a signed-in person
 * acting, not an agent, so there is no separate approval step. An instance with
 * no limit gets one line saying so and nothing to raise.
 */
import { useCallback, useEffect, useId, useState, type FormEvent } from "react";
import Link from "next/link";
import { AlertTriangle, CirclePlus, Gauge, Infinity as InfinityIcon, Loader2 } from "lucide-react";
import { toast } from "sonner";
import { Card } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Input, Label } from "@/components/ui/input";
import {
  ApiError,
  extendInstanceSpendCap,
  fetchInstanceSpendCap,
  type InstanceSpendCap,
  type SpendCapExtension,
} from "@/lib/api";
import { formatDuration, formatMicros } from "@/lib/format-units";
import { useLocale } from "@/lib/locale";
import { cn } from "@/lib/utils";
import { MONEY_REFRESH_MS } from "@/hooks/useSteadyValue";

/** The instance page polls the instance every 5 s while it is live; this follows it. */
// Spend figures move once a minute, like every running cost on screen.
const REFRESH_EVERY_MS = MONEY_REFRESH_MS;

type Unit = "minutes" | "amount";

interface ExtendProblem {
  message: string;
  addFunds: boolean;
}

const money = (micros: number | null | undefined) => formatMicros(micros, { exact: true });

function problemCode(err: ApiError): string | undefined {
  const body = err.body;
  if (!body || typeof body !== "object") return undefined;
  const code = (body as { code?: unknown }).code;
  return typeof code === "string" ? code : undefined;
}

function Figure({ label, value, detail }: { label: string; value: string; detail?: string | null }) {
  return (
    <div>
      <p className="text-xs text-text-muted">{label}</p>
      <p className="mt-0.5 font-mono text-lg font-medium text-text-primary">{value}</p>
      {detail && <p className="mt-0.5 text-xs text-text-muted">{detail}</p>}
    </div>
  );
}

export interface SpendCapCardProps {
  jobId: string;
  /** The instance is queued or running: keep the figures current. */
  live: boolean;
  /** The instance has ended for good: nothing left to raise. */
  terminal: boolean;
  /** Team viewers see the limit but cannot change it. */
  readOnly: boolean;
  /** The instance's status; a change re-reads the limit even when not live. */
  status?: string;
}

export function SpendCapCard({ jobId, live, terminal, readOnly, status }: SpendCapCardProps) {
  const { t } = useLocale();
  const inputId = useId();
  const [cap, setCap] = useState<InstanceSpendCap | null>(null);
  const [unit, setUnit] = useState<Unit>("minutes");
  const [value, setValue] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [problem, setProblem] = useState<ExtendProblem | null>(null);

  const load = useCallback(async () => {
    try {
      const next = await fetchInstanceSpendCap(jobId);
      if (next && next.ok !== false) setCap(next);
    } catch {
      // Keep the last reading: one missed poll is not news. Before the first
      // reading (an older instance, or not the viewer's) the card stays out.
    }
  }, [jobId]);

  useEffect(() => {
    void load();
    if (!live) return;
    const visible = () => typeof document === "undefined" || !document.hidden;
    const timer = setInterval(() => {
      if (visible()) void load();
    }, REFRESH_EVERY_MS);
    return () => clearInterval(timer);
  }, [live, load, status]);

  if (!cap) return null;

  if (!cap.capped) {
    // A finished instance with no limit has nothing to say about one.
    if (terminal) return null;
    return (
      <Card data-testid="spend-cap-none" className="flex items-start gap-3 p-4">
        <InfinityIcon className="mt-0.5 h-4 w-4 shrink-0 text-text-muted" aria-hidden />
        <div className="text-sm">
          <p className="font-medium text-text-primary">{t("dash.spend_cap.none_title")}</p>
          <p className="text-text-secondary">{t("dash.spend_cap.none_body")}</p>
        </div>
      </Card>
    );
  }

  const rate = cap.hourly_burn_micros && cap.hourly_burn_micros > 0 ? cap.hourly_burn_micros : null;
  const capMicros = cap.cap_micros ?? 0;
  const spentMicros = cap.spent_micros ?? 0;
  const usedPercent = capMicros > 0 ? Math.min(100, Math.max(0, (spentMicros / capMicros) * 100)) : 0;
  const extensions = cap.extensions_micros ?? 0;
  const canExtend = !readOnly && !terminal;

  // What the typed number adds, before it is sent: an amount for minutes, a
  // duration for an amount, both at the instance's current rate.
  const parsed = Number(value);
  const minutesValid = unit === "minutes" && Number.isInteger(parsed) && parsed > 0;
  const amountMicros = unit === "amount" && Number.isFinite(parsed) && parsed > 0
    ? Math.round(parsed * 1_000_000)
    : 0;
  const preview = !rate || !value
    ? null
    : minutesValid
      ? t("dash.spend_cap.minutes_preview", {
          amount: money(Math.ceil((rate * parsed) / 60)),
          rate: money(rate),
        })
      : amountMicros > 0
        ? t("dash.spend_cap.amount_preview", {
            duration: formatDuration((amountMicros * 3600) / rate),
            rate: money(rate),
          })
        : null;

  async function submit(event: FormEvent) {
    event.preventDefault();
    const extension: SpendCapExtension | null = minutesValid
      ? { add_minutes: parsed }
      : amountMicros > 0
        ? { add_micros: amountMicros }
        : null;
    if (!extension) {
      setProblem({ message: t("dash.spend_cap.invalid"), addFunds: false });
      return;
    }
    setSubmitting(true);
    setProblem(null);
    try {
      const result = await extendInstanceSpendCap(jobId, extension);
      if (result.spend_cap) setCap(result.spend_cap);
      else await load();
      setValue("");
      toast.success(
        t("dash.spend_cap.added", { limit: money(result.spend_cap?.cap_micros ?? null) }),
      );
    } catch (err) {
      if (err instanceof ApiError && err.status === 402) {
        setProblem({ message: t("dash.spend_cap.error_funds"), addFunds: true });
      } else if (err instanceof ApiError && problemCode(err) === "instance_not_capped") {
        setProblem({ message: t("dash.spend_cap.error_not_capped"), addFunds: false });
        void load();
      } else {
        const detail = err instanceof Error && err.message ? err.message : "";
        setProblem({
          message: detail ? `${t("dash.spend_cap.error_generic")} ${detail}` : t("dash.spend_cap.error_generic"),
          addFunds: false,
        });
      }
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <Card data-testid="spend-cap-card">
      <div className="mb-3 flex items-center gap-2">
        <Gauge className="h-4 w-4 text-accent-cyan" aria-hidden />
        <h2 className="text-sm font-semibold text-text-secondary">{t("dash.spend_cap.title")}</h2>
      </div>

      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <Figure
          label={t("dash.spend_cap.limit")}
          value={money(cap.cap_micros)}
          detail={
            extensions > 0
              ? t("dash.spend_cap.limit_breakdown", {
                  launch: money(cap.launch_cap_micros),
                  added: money(extensions),
                })
              : null
          }
        />
        <Figure label={t("dash.spend_cap.spent")} value={money(cap.spent_micros)} />
        <Figure label={t("dash.spend_cap.remaining")} value={money(cap.remaining_micros)} />
        <Figure
          label={t("dash.spend_cap.time_left")}
          value={
            typeof cap.remaining_seconds === "number"
              ? t("dash.spend_cap.time_left_value", { duration: formatDuration(cap.remaining_seconds) })
              : "—"
          }
          detail={rate ? t("dash.spend_cap.at_rate", { rate: money(rate) }) : null}
        />
      </div>

      <div
        className="mt-4 h-1.5 rounded-full bg-border/60"
        role="meter"
        aria-label={t("dash.spend_cap.spent")}
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={Math.round(usedPercent)}
      >
        <div
          className={cn("h-1.5 rounded-full", usedPercent >= 80 ? "bg-amber-400" : "bg-accent-cyan")}
          style={{ width: `${usedPercent}%` }}
        />
      </div>

      <p className="mt-3 text-xs text-text-muted">
        {t("dash.spend_cap.stops_note", { seconds: cap.stop_margin_seconds ?? 0 })}
      </p>

      {cap.stopped_at_cap && (
        <div className="mt-3 flex items-start gap-2 rounded-lg border border-amber-500/30 bg-amber-500/10 p-3 text-sm">
          <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-400" aria-hidden />
          <p className="text-text-secondary">
            {t("dash.spend_cap.stopped_at_cap")}
            {canExtend && <> {t("dash.spend_cap.stopped_at_cap_resume")}</>}
          </p>
        </div>
      )}

      {canExtend && (
        <form onSubmit={submit} className="mt-4 space-y-2 border-t border-border/60 pt-4" noValidate>
          <p className="text-sm font-medium text-text-secondary">{t("dash.spend_cap.add_title")}</p>
          <div className="flex flex-wrap items-end gap-2">
            <div className="inline-flex rounded-lg border border-border p-0.5" role="group">
              {(["minutes", "amount"] as const).map((option) => (
                <button
                  key={option}
                  type="button"
                  aria-pressed={unit === option}
                  onClick={() => {
                    setUnit(option);
                    setValue("");
                    setProblem(null);
                  }}
                  className={cn(
                    "rounded-md px-3 py-1.5 text-xs font-medium transition-colors",
                    unit === option ? "bg-navy-light text-text-primary" : "text-text-muted hover:text-text-primary",
                  )}
                >
                  {option === "minutes" ? t("dash.spend_cap.by_minutes") : t("dash.spend_cap.by_amount")}
                </button>
              ))}
            </div>
            <div className="min-w-[8rem] flex-1 space-y-1">
              <Label htmlFor={inputId} className="text-xs">
                {unit === "minutes" ? t("dash.spend_cap.minutes_label") : t("dash.spend_cap.amount_label")}
              </Label>
              <Input
                id={inputId}
                type="number"
                inputMode={unit === "minutes" ? "numeric" : "decimal"}
                min={unit === "minutes" ? 1 : 0.01}
                step={unit === "minutes" ? 1 : 0.01}
                value={value}
                onChange={(e) => {
                  setValue(e.target.value);
                  setProblem(null);
                }}
              />
            </div>
            <Button type="submit" disabled={submitting || !value} className="gap-2">
              {submitting ? <Loader2 className="h-4 w-4 animate-spin" /> : <CirclePlus className="h-4 w-4" />}
              {t("dash.spend_cap.add_button")}
            </Button>
          </div>
          {preview && <p className="text-xs text-text-muted">{preview}</p>}
          {problem && (
            <p role="alert" className="text-sm text-accent-red">
              {problem.message}
              {problem.addFunds && (
                <>
                  {" "}
                  <Link href="/dashboard/billing?topup=true" className="text-ice-blue underline">
                    {t("dash.spend_cap.add_funds")}
                  </Link>
                </>
              )}
            </p>
          )}
        </form>
      )}
    </Card>
  );
}
