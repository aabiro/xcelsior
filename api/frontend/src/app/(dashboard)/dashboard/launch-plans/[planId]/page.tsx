"use client";

import { useCallback, useEffect, useState } from "react";
import Link from "next/link";
import { useParams } from "next/navigation";
import {
  AlertTriangle,
  ArrowLeft,
  CheckCircle2,
  ChevronDown,
  CirclePlus,
  Clock3,
  Cpu,
  Gauge,
  Infinity as InfinityIcon,
  Loader2,
  ShieldCheck,
  XCircle,
} from "lucide-react";
import { Button } from "@/components/ui/button";
import { BackToChat } from "@/components/launch-plans/back-to-chat";
import { PlanInAnotherAccount } from "@/components/launch-plans/plan-in-another-account";
import { ApprovingAs } from "@/components/launch-plans/approving-as";
import { InstanceStartupSteps } from "@/components/launch-plans/instance-startup-steps";
import {
  ApiError,
  approveLaunchPlan,
  fetchLaunchPlan,
  fetchPipeline,
  revokeLaunchPlan,
  type LaunchPlanApprovalView,
  type PipelineView,
} from "@/lib/api";
import { PipelineGraph } from "@/components/pipelines/pipeline-graph";
import { countryName, regionParts, useSubdivisionNames } from "@/features/serverless/region-names";
import {
  CAD_MICROS,
  formatPlanMicros as formatMicrosIn,
  planRunway,
  positiveMicros,
} from "@/features/launch-plans/plan-money";
import { useLocale } from "@/lib/locale";
import { CURRENCY } from "@/lib/currency";

const CAD = new Intl.NumberFormat("en-CA", {
  style: "currency",
  currency: CURRENCY,
  minimumFractionDigits: 2,
});

/** How often an open page re-reads a plan that is still moving. */
const LIVE_REFRESH_MS = 3_000;

/** `{ ubuntu: "22.04", cuda: "12.4" }` for an NVIDIA CUDA image. */
function cudaImage(image: unknown): { ubuntu: string; cuda: string } | null {
  if (typeof image !== "string") return null;
  const match = /^(?:docker\.io\/)?nvidia\/cuda:(\d+\.\d+)(?:\.\d+)?-[a-z]+-ubuntu(\d+\.\d+)$/.exec(image.trim());
  return match ? { cuda: match[1], ubuntu: match[2] } : null;
}

function displayValue(value: unknown): string {
  if (Array.isArray(value)) return value.join(", ");
  if (value && typeof value === "object") return JSON.stringify(value);
  return String(value ?? "—");
}

// Load failures the page words itself, in the reader's language.
const NOT_FOUND = "dash.launch_plan.not_found";
const LOAD_FAILED = "dash.launch_plan.load_failed";

export default function LaunchPlanApprovalPage() {
  const { locale, t } = useLocale();
  const params = useParams<{ planId: string }>();
  const planId = String(params.planId || "");
  const [data, setData] = useState<LaunchPlanApprovalView | null>(null);
  const inferredRegion = data?.plan.canonical_spec?.region;
  const subdivisions = useSubdivisionNames(typeof inferredRegion === "string" ? [inferredRegion] : []);
  const [loading, setLoading] = useState(true);
  const [approving, setApproving] = useState(false);
  const [declining, setDeclining] = useState(false);
  const [error, setError] = useState("");
  // Live stage state, once there is a run to have state. Kept separate from
  // `data` because the plan and the run answer different questions: the plan is
  // what was approved and never changes, the run is what is happening now.
  const [pipeline, setPipeline] = useState<PipelineView | null>(null);

  const refresh = useCallback(async () => {
    setLoading(true);
    setError("");
    try {
      setData(await fetchLaunchPlan(planId, true));
    } catch (cause) {
      // A link that names no plan of this account (mistyped, cut short, or
      // from another account) gets a plain answer, not the API's wording.
      const missing = cause instanceof ApiError && (cause.status === 400 || cause.status === 404);
      setError(missing ? NOT_FOUND : cause instanceof Error ? cause.message : LOAD_FAILED);
    } finally {
      setLoading(false);
    }
  }, [planId]);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  // Keep the page true while the plan is still moving: waiting for the
  // person, approved and waiting for the agent to start it, or starting. A
  // person who approved here sees the agent pick it up without reloading.
  const liveStatus = data?.plan.status;
  useEffect(() => {
    if (!planId || !liveStatus || approving || declining) return;
    if (!["quoted", "awaiting_approval", "approved", "executing"].includes(liveStatus)) return;
    let active = true;
    const timer = setInterval(() => {
      fetchLaunchPlan(planId, true).then((view) => {
        if (active) setData((old) => old && old.plan.version > view.plan.version ? old : view);
      }).catch(() => undefined);
    }, LIVE_REFRESH_MS);
    return () => { active = false; clearInterval(timer); };
  }, [planId, liveStatus, approving, declining]);

  // Poll stage state while a pipeline is actually running.
  //
  // Only for `run_pipeline`, and it stops the moment the run reaches a terminal
  // state — a page left open on a finished pipeline should not keep a request
  // every three seconds going forever. A 404 here is the normal pre-execution
  // answer (the plan exists, the stages do not yet), so it clears rather than
  // raising: an approval screen must not show "error" for a pipeline whose only
  // fault is not having been started.
  const isPipeline = data?.plan.action_type === "run_pipeline";
  useEffect(() => {
    if (!isPipeline || !planId) return;
    let cancelled = false;
    let timer: ReturnType<typeof setTimeout> | undefined;

    const tick = async () => {
      try {
        const next = await fetchPipeline(planId);
        if (cancelled) return;
        setPipeline(next);
        if (next.finished) return;
      } catch {
        if (cancelled) return;
        setPipeline(null);
      }
      if (!cancelled) timer = setTimeout(() => void tick(), 3000);
    };

    void tick();
    return () => {
      cancelled = true;
      if (timer) clearTimeout(timer);
    };
  }, [isPipeline, planId]);

  const approve = async (event: React.FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    const form = event.currentTarget;
    if (!data || data.plan.plan_id !== planId || approving || declining) return;
    setApproving(true);
    setError("");
    try {
      // Re-read the plan instead of rendering the approve response. That
      // response used to be a short plan with no canonical_spec, and drawing
      // it crashed the dashboard after a successful approval.
      if (data.plan.passphrase_required) {
        const phrase = String(new FormData(form).get("passphrase") || "");
        const revision = data.plan.launch_revision;
        form.reset();
        if (!phrase || !revision) return;
        await approveLaunchPlan(planId, data.plan.version, { passphrase: phrase, revision });
      } else {
        await approveLaunchPlan(planId, data.plan.version);
      }
      await refresh();
    } catch (cause) {
      await refresh();
      const code = cause instanceof ApiError ? (cause.body as { code?: string } | null)?.code : null;
      if (data.plan.passphrase_required && cause instanceof ApiError &&
          (code === "launch_passphrase_invalid" || code === "launch_passphrase_limited")) {
        setError(t(cause.status === 429 ? "dash.launch_protection.limited" : "dash.launch_protection.invalid"));
      } else {
        setError(cause instanceof Error ? cause.message : "Approval failed.");
      }
    } finally {
      setApproving(false);
    }
  };

  const decline = async () => {
    if (!data) return;
    setDeclining(true);
    setError("");
    try {
      await revokeLaunchPlan(planId, "Declined on the approval page");
      await refresh();
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Declining failed.");
      await refresh();
    } finally {
      setDeclining(false);
    }
  };

  if (loading && !data) {
    return (
      <div className="flex min-h-[60vh] items-center justify-center text-text-muted">
        <Loader2 className="mr-2 h-5 w-5 animate-spin" /> Loading server-bound plan…
      </div>
    );
  }

  if (!data && (!error || error === NOT_FOUND)) {
    // Mistyped, cut short, or (most often) opened in another of the person's
    // accounts: say which account this is and offer to switch.
    return (
      <div className="mx-auto max-w-xl py-16">
        <PlanInAnotherAccount planId={planId} />
      </div>
    );
  }

  if (!data) {
    return (
      <div className="mx-auto max-w-xl py-16">
        <div className="rounded-2xl border border-red-500/30 bg-red-500/5 p-6">
          <AlertTriangle className="mb-3 h-6 w-6 text-red-400" />
          <h1 className="text-xl font-semibold">{t("dash.launch_plan.unavailable_title")}</h1>
          <p className="mt-2 text-sm text-text-secondary" data-testid="plan-unavailable">{error === LOAD_FAILED ? t("dash.launch_plan.load_failed") : error}</p>
          <Link
            href="/dashboard/mcp"
            className="mt-5 inline-flex h-10 items-center rounded-md border border-border px-4 text-sm font-medium"
          >
            <ArrowLeft className="mr-2 h-4 w-4" />{t("dash.launch_plan.back_to_mcp")}
          </Link>
        </div>
      </div>
    );
  }

  const { plan } = data;
  const isEviction = plan.action_type === "evict_host_workloads";
  const isInference = plan.action_type === "run_serverless_job";
  const isServerlessEndpoint = plan.action_type === "create_serverless_endpoint";
  const modelCache = plan.model_cache_storage;
  // The declared graph, straight off the plan the user is approving — not off
  // the run. `canonical_spec` is the hash-bound copy, so what is rendered here
  // is exactly what editing would invalidate. A plan with no spec must still
  // render: reading `.stages` on a missing spec crashed the dashboard.
  const spec =
    plan.canonical_spec && typeof plan.canonical_spec === "object"
      ? (plan.canonical_spec as Record<string, unknown>)
      : {};
  const declaredStages = Array.isArray(spec.stages)
    ? (spec.stages as Array<Record<string, unknown>>).map((stage, index) => ({
        index,
        name: String(stage.name ?? `stage ${index + 1}`),
        action_type: String(stage.action_type ?? "—"),
        on_failure: (stage.on_failure ?? "halt") as "halt" | "continue" | "retry",
        max_attempts: Number(stage.max_attempts ?? 1),
        estimate_micros: Number(stage.estimate_micros ?? 0),
      }))
    : [];
  const inferenceFields = ["endpoint_name", "model_ref", "model_revision", "gpu_model", "gpu_count", "region"];
  const specEntries = Object.entries(spec).filter(([key]) => !isInference || inferenceFields.includes(key));
  // Stage rows once a run exists, otherwise the declared graph with no state.
  // The declared graph is the fallback rather than an empty list, so a pipeline
  // that has not started still shows what it will do.
  const graphStages =
    pipeline?.stages && pipeline.stages.length > 0 ? pipeline.stages : declaredStages;
  const expired = Date.parse(plan.expires_at) <= Date.now() && !["succeeded", "executing", "revoked"].includes(plan.status);
  const awaitingApproval = ["quoted", "awaiting_approval"].includes(plan.status) && !expired;
  const canReview = !isInference || Boolean(plan.inference_request);
  const approvable = awaitingApproval && canReview;
  const approved = (plan.status === "approved" && !expired) || plan.status === "executing" || plan.status === "succeeded";
  const started = plan.status === "succeeded";
  const submitted = plan.passphrase_required && (started || plan.status === "executing") &&
    (plan.action_type === "create_instance" || plan.action_type === "create_image_sweep");
  const sweep = plan.sweep_result;
  const cannotUnlock = plan.passphrase_required && (isPipeline || !plan.launch_revision);
  // Whether the agent read this plan in the last half minute (the API says so
  // on the person's read). Unknown from an older API: the plain line then.
  const agentListening = (data as LaunchPlanApprovalView & { agent_listening?: boolean }).agent_listening;
  const declined = plan.status === "revoked";
  const statusLabel = declined
    ? t("dash.launch_plan.status_declined")
    : expired
      ? t("dash.launch_plan.status_expired")
      : submitted || started
        ? t(submitted ? "dash.launch_protection.submitted" : "dash.launch_plan.status_started")
        : approved
          ? t("dash.launch_plan.status_approved")
          : awaitingApproval
            ? t("dash.launch_plan.status_waiting")
            : plan.status.replaceAll("_", " ");
  const regionName = typeof inferredRegion === "string" && inferredRegion
    ? [countryName(regionParts(inferredRegion).country, locale), subdivisions[inferredRegion.toLowerCase()]]
        .filter(Boolean).join(", ") || t("dash.serverless.region_other")
    : t("dash.launch_plan.any_region");

  // Instance launches and budget increases say what the figure *is*, instead
  // of the generic "Maximum authorized": an uncapped launch's estimate is one
  // hour of use and nothing stops the instance there, so calling it a maximum
  // told people they were approving a ceiling that did not exist.
  const isInstanceLaunch = plan.action_type === "create_instance";
  const isExtendSpendCap = plan.action_type === "extend_spend_cap";
  // A sweep with a limit may spend its estimate and no more: each instance
  // stops at its own limit. Without one the estimate is an hour of each, the
  // same "first hour" figure as an endpoint's, not a maximum.
  const isSweep = plan.action_type === "create_image_sweep";
  const formatPlanMicros = (micros: number) => formatMicrosIn(micros, locale);
  const estimateMicros = Number(plan.estimate_micros || 0);
  const spendCap = plan.spend_cap ?? null;
  const capMicros = positiveMicros(spendCap?.max_spend_micros) ?? positiveMicros(spec.max_spend_micros);
  const runway = planRunway(spendCap, locale);
  const runwayLine = runway ? t("dash.launch_plan.spend_limit_runway", runway) : null;
  const extendJobId =
    typeof spec.job_id === "string" && spec.job_id ? spec.job_id : (plan.job_id ?? "");
  const extendInstanceName = typeof spec.instance_name === "string" ? spec.instance_name : "";
  const extendAddMicros = positiveMicros(spec.add_micros) ?? estimateMicros;
  // The question, in the words the agent used to ask it.
  const gpuCount = Number(spec.num_gpus ?? 1) || 1;
  const hardware =
    typeof spec.gpu_model === "string" && spec.gpu_model
      ? `${gpuCount} × ${spec.gpu_model}`
      : t("dash.launch_plan.any_gpu");
  const runwayMinutes = Number(spendCap?.runway_minutes ?? NaN);
  const duration = Number.isFinite(runwayMinutes) && runwayMinutes > 0
    ? runwayMinutes >= 120
      ? t("dash.launch_plan.hours", { hours: String(Math.round(runwayMinutes / 6) / 10) })
      : t("dash.launch_plan.minutes", { minutes: String(Math.round(runwayMinutes)) })
    : null;
  const cuda = cudaImage(spec.image);
  const imageName = cuda
    ? t("dash.launch_plan.cuda_image", cuda)
    : typeof spec.image === "string" && spec.image
      ? spec.image
      : null;
  const expiresAt = new Date(plan.expires_at);
  const minutesLeft = Math.max(0, Math.round((expiresAt.getTime() - Date.now()) / 60_000));

  return (
    <div className="mx-auto max-w-3xl space-y-6 py-8">
      <Link
        href="/dashboard/mcp"
        className="inline-flex items-center text-sm text-text-muted hover:text-text-primary"
      >
        <ArrowLeft className="mr-2 h-4 w-4" /> Back to MCP
      </Link>

      <div className="rounded-2xl border border-border/70 bg-surface/50 p-6 shadow-xl shadow-black/10 sm:p-8">
        <div className="flex flex-col gap-3 sm:flex-row sm:items-start sm:justify-between sm:gap-4">
          <div className="min-w-0 w-full">
            <div className="mb-2 flex items-center gap-2 text-sm text-accent-cyan">
              <ShieldCheck className="h-4 w-4" /> {t(plan.passphrase_required ? "dash.launch_protection.heading" : "dash.launch_plan.agent_asks")}
            </div>
            <h1 className="text-2xl font-semibold sm:text-3xl">
              {plan.passphrase_required && isInstanceLaunch
                ? [hardware, duration].filter(Boolean).join(" · ")
                : isEviction
                ? "Review destructive host eviction"
                : isPipeline
                  ? "Review pipeline"
                  : isInference
                    ? t("dash.launch_plan.inference_title")
                    : isServerlessEndpoint
                      ? t("dash.launch_plan.serverless_endpoint_title")
                      : isExtendSpendCap
                        ? t("dash.launch_plan.extend_title")
                        : isInstanceLaunch
                          ? duration
                            ? t("dash.launch_plan.start_title", { hardware, duration })
                            : t("dash.launch_plan.start_title_open", { hardware })
                          : "Review compute launch"}
            </h1>
            {isInstanceLaunch && imageName && (
              <p className="mt-2 flex items-center gap-2 text-base text-text-secondary">
                <Cpu className="h-4 w-4" aria-hidden /> {imageName}
              </p>
            )}
            <p className="mt-2 text-sm text-text-secondary">
              {plan.passphrase_required
                ? (approvable && !cannotUnlock ? t("dash.launch_protection.review") : null)
                : t("dash.launch_plan.intro")}
              {isEviction ? " Eviction removes running workloads and requires the dedicated hosts:evict scope." : ""}
            </p>
          </div>
          <span
            data-testid="plan-status"
            className={`shrink-0 rounded-full border px-3 py-1 text-xs font-medium ${
              approved
                ? "border-emerald-500/40 text-emerald-400"
                : declined || expired
                  ? "border-border text-text-muted"
                  : "border-accent-cyan/50 text-accent-cyan"
            }`}
          >
            {statusLabel}
          </span>
        </div>

        {isInstanceLaunch && (capMicros ? (
          <div
            data-testid="plan-spend-limit"
            className="mt-6 rounded-xl border border-accent-cyan/40 bg-accent-cyan/5 p-4"
          >
            <p className="flex items-center gap-2 text-xs uppercase tracking-wide text-text-muted">
              <Gauge className="h-4 w-4 text-accent-cyan" aria-hidden />
              {t("dash.launch_plan.spend_limit")}
            </p>
            <p className="mt-1 text-2xl font-semibold">{formatPlanMicros(capMicros)}</p>
            {runwayLine && <p className="mt-1 text-sm text-text-secondary">{runwayLine}</p>}
            <p className="mt-2 text-sm text-text-secondary">{t("dash.launch_plan.spend_limit_stops")}</p>
            <p className="mt-1 text-sm text-text-secondary">{t("dash.launch_plan.spend_limit_volumes")}</p>
          </div>
        ) : (
          <div
            data-testid="plan-no-spend-limit"
            className="mt-6 rounded-xl border border-amber-500/40 bg-amber-500/5 p-4"
          >
            <p className="flex items-center gap-2 text-sm font-medium">
              <InfinityIcon className="h-4 w-4 text-amber-400" aria-hidden />
              {t("dash.launch_plan.no_spend_limit_title")}
            </p>
            <p className="mt-3 text-xs uppercase tracking-wide text-text-muted">
              {t("dash.launch_plan.one_hour_of_use")}
            </p>
            <p className="mt-1 text-xl font-semibold">{formatPlanMicros(estimateMicros)}</p>
            <p className="mt-2 text-sm text-text-secondary">{t("dash.launch_plan.no_spend_limit_body")}</p>
          </div>
        ))}

        {isExtendSpendCap && (
          <div
            data-testid="plan-spend-limit-extension"
            className="mt-6 rounded-xl border border-accent-cyan/40 bg-accent-cyan/5 p-4"
          >
            <p className="flex items-center gap-2 text-xs uppercase tracking-wide text-text-muted">
              <CirclePlus className="h-4 w-4 text-accent-cyan" aria-hidden />
              {t("dash.launch_plan.extend_amount")}
            </p>
            <p className="mt-1 text-2xl font-semibold">{formatPlanMicros(extendAddMicros)}</p>
            <p className="mt-2 text-sm text-text-secondary">{t("dash.launch_plan.extend_note")}</p>
          </div>
        )}

        <div className="mt-6 grid gap-4 sm:grid-cols-3">
          {/* For a pipeline the ceiling belongs with the graph it covers —
              showing it here as well would state the same number twice, in two
              different framings, which invites the reader to wonder whether
              they are two different numbers. Instance launches and budget
              increases state their figure in the panel above, for the same
              reason. */}
          {!isPipeline && !isInstanceLaunch && !isExtendSpendCap && (
            <div className="rounded-xl border border-border/60 p-4">
              <p className="text-xs uppercase tracking-wide text-text-muted">
                {isServerlessEndpoint || (isSweep && !capMicros)
                  ? t("dash.launch_plan.first_hour_gpu_estimate")
                  : "Maximum authorized"}
              </p>
              <p className="mt-1 text-xl font-semibold">
                {(isInference ? CAD_MICROS : CAD).format(Number(plan.estimate_micros || 0) / 1_000_000)}
              </p>
              {isSweep && capMicros && spendCap?.total_max_spend_micros ? (
                <p data-testid="plan-sweep-limit" className="mt-1 text-xs text-text-secondary">
                  {t("dash.launch_plans.sweep_limit", {
                    amount: formatPlanMicros(capMicros),
                    members: String(spendCap.members ?? 1),
                    total: formatPlanMicros(spendCap.total_max_spend_micros),
                  })}
                </p>
              ) : null}
            </div>
          )}
          {awaitingApproval && (
            <div className="rounded-xl border border-border/60 p-4">
              <p className="text-xs uppercase tracking-wide text-text-muted">{t("dash.launch_plan.approve_by")}</p>
              <p className="mt-1 flex items-center gap-2 text-sm">
                <Clock3 className="h-4 w-4" />
                {expiresAt.toLocaleTimeString(locale === "fr" ? "fr-CA" : "en-CA", { hour: "numeric", minute: "2-digit" })}
              </p>
              <p className="mt-1 text-xs text-text-muted">
                {t("dash.launch_plan.minutes_left", { minutes: String(minutesLeft) })}
              </p>
            </div>
          )}
        </div>

        {modelCache && (
          <div className="mt-4 rounded-xl border border-border/60 p-4">
            <h2 className="text-sm font-medium">{t("dash.launch_plan.model_cache_title")}</h2>
            <p className="mt-1 text-sm text-text-secondary">
              {t("dash.launch_plan.model_cache_storage", {
                count: modelCache.max_new_volumes,
                size: modelCache.volume_size_gb,
                rate: new Intl.NumberFormat(locale === "fr" ? "fr-CA" : "en-CA", {
                  style: "currency",
                  currency: CURRENCY,
                  maximumFractionDigits: 6,
                }).format(modelCache.monthly_micros_per_volume / 1_000_000),
              })}
            </p>
          </div>
        )}

        {isPipeline && graphStages.length > 0 ? (
          <div className="mt-6">
            {/* Gate P4: the graph, which stage is live, and one ceiling
                covering all of it — instead of the stages serialised into a
                single cell of the table below, where `on_failure` was present
                and unreadable. */}
            <PipelineGraph
              stages={graphStages}
              approvedMaxMicros={
                pipeline?.approved_max_micros ?? Number(plan.estimate_micros || 0)
              }
              spentMicros={pipeline?.spent_micros}
              approved={approved}
            />
          </div>
        ) : isExtendSpendCap ? (
          <div className="mt-6 overflow-hidden rounded-xl border border-border/60">
            <div className="border-b border-border/60 bg-background/30 px-4 py-3 text-sm font-medium">
              {t("dash.launch_plan.extend_details")}
            </div>
            <dl className="divide-y divide-border/50">
              <div className="grid grid-cols-[minmax(9rem,1fr)_2fr] gap-4 px-4 py-3 text-sm">
                <dt className="text-text-muted">{t("dash.launch_plan.extend_instance_name")}</dt>
                <dd className="break-words">{extendInstanceName || "—"}</dd>
              </div>
              <div className="grid grid-cols-[minmax(9rem,1fr)_2fr] gap-4 px-4 py-3 text-sm">
                <dt className="text-text-muted">{t("dash.launch_plan.extend_instance_id")}</dt>
                <dd className="break-words font-mono text-xs">
                  {extendJobId ? (
                    <Link
                      href={`/dashboard/instances/${encodeURIComponent(extendJobId)}`}
                      className="text-accent-cyan hover:underline"
                    >
                      {extendJobId}
                    </Link>
                  ) : (
                    "—"
                  )}
                </dd>
              </div>
            </dl>
          </div>
        ) : !isInference ? (
          <details data-testid="plan-technical-details" className="group mt-6 overflow-hidden rounded-xl border border-border/60">
            <summary className="flex cursor-pointer list-none items-center justify-between bg-background/30 px-4 py-3 text-sm font-medium">
              {t("dash.launch_plan.technical_details")}
              <ChevronDown className="h-4 w-4 transition-transform group-open:rotate-180" aria-hidden />
            </summary>
            <dl className="divide-y divide-border/50 border-t border-border/60">
              <div className="grid grid-cols-[minmax(9rem,1fr)_2fr] gap-4 px-4 py-3 text-sm">
                <dt className="text-text-muted">{t("dash.launch_plan.plan_id")}</dt>
                <dd className="break-words font-mono text-xs">{plan.plan_id} · v{plan.version}</dd>
              </div>
              {specEntries.map(([key, value]) => (
                <div key={key} className="grid grid-cols-[minmax(9rem,1fr)_2fr] gap-4 px-4 py-3 text-sm">
                  <dt className="text-text-muted">{key.replaceAll("_", " ")}</dt>
                  <dd className="break-words font-mono text-xs">{displayValue(value)}</dd>
                </div>
              ))}
            </dl>
          </details>
        ) : (
          <div className="mt-6 overflow-hidden rounded-xl border border-border/60">
            <div className="border-b border-border/60 bg-background/30 px-4 py-3 text-sm font-medium">
              {t("dash.launch_plan.inference_details")}
            </div>
            <dl className="divide-y divide-border/50">
              {specEntries.map(([key, value]) => (
                <div key={key} className="grid grid-cols-[minmax(9rem,1fr)_2fr] gap-4 px-4 py-3 text-sm">
                  <dt className="text-text-muted">{key.replaceAll("_", " ")}</dt>
                  <dd className="break-words font-mono text-xs">{isInference && key === "region" ? regionName : displayValue(value)}</dd>
                </div>
              ))}
              {isInference && typeof spec.rate_per_gpu_micros === "number" && (
                <div className="grid grid-cols-[minmax(9rem,1fr)_2fr] gap-4 px-4 py-3 text-sm">
                  <dt className="text-text-muted">{t("dash.launch_plan.gpu_hour_rate")}</dt>
                  <dd className="font-mono text-xs">{CAD_MICROS.format(spec.rate_per_gpu_micros / 1_000_000)}</dd>
                </div>
              )}
            </dl>
          </div>
        )}

        {plan.inference_request && (
          <div className="mt-6 space-y-2">
            <h2 className="text-sm font-medium">{t("dash.launch_plan.inference_request")}</h2>
            <pre className="max-h-96 overflow-auto rounded-xl border border-border/60 p-4 text-xs">{JSON.stringify(plan.inference_request, null, 2)}</pre>
          </div>
        )}

        {error && (
          <p role="alert" className="mt-4 rounded-lg border border-red-500/30 bg-red-500/5 p-3 text-sm text-red-300">
            {error}
          </p>
        )}

        {approvable && (
          <div className="mt-8">
            <ApprovingAs returnTo={`/dashboard/launch-plans/${encodeURIComponent(planId)}`} />
          </div>
        )}

        {approvable && (
          <form key={plan.launch_revision ?? plan.plan_id} onSubmit={approve} className="ph-no-capture mt-3 space-y-4" data-ph-no-capture>
            {cannotUnlock && (
              <p role="status">{t("dash.launch_protection.cannot_start")}</p>
            )}
            {plan.passphrase_required && !cannotUnlock && (
              <div className="rounded-xl border border-white/10 bg-white/[0.03] p-4">
                <label htmlFor="launch-passphrase" className="block text-sm font-semibold">
                  {t("dash.launch_protection.title")}
                </label>
                <input type="password" name="passphrase" id="launch-passphrase" autoComplete="off"
                  aria-describedby="launch-passphrase-hint" disabled={approving || declining} required
                  className="mt-2 w-full rounded-lg border border-white/20 bg-black/20 px-3 py-2 focus:ring-2 focus:ring-cyan-400" />
                <p className="mt-2 text-sm text-text-muted" id="launch-passphrase-hint">
                  {t("dash.launch_protection.hint")}
                </p>
              </div>
            )}
            <div className="flex flex-col gap-3 sm:flex-row">
              {!cannotUnlock && <Button
                type="submit"
                disabled={approving || declining}
                className="h-12 flex-1 gap-2 text-base font-semibold"
              >
                {approving ? <Loader2 className="h-5 w-5 animate-spin" /> : <CheckCircle2 className="h-5 w-5" />}
                {t(plan.passphrase_required ? "dash.launch_protection.unlock" : "dash.launch_plan.approve")}
              </Button>}
              <Button
                variant="outline"
                type="button"
                onClick={decline}
                disabled={approving || declining}
                className="h-12 gap-2 px-8 text-base"
              >
                {declining ? <Loader2 className="h-5 w-5 animate-spin" /> : <XCircle className="h-5 w-5" />}
                {t("dash.launch_plan.decline")}
              </Button>
            </div>
          </form>
        )}

        {approved && (
          <div
            data-testid="plan-approved"
            role="status"
            className="mt-8 rounded-2xl border border-emerald-500/40 bg-emerald-500/10 p-6 text-center sm:p-8"
          >
            <CheckCircle2 className="mx-auto h-14 w-14 text-emerald-400" aria-hidden />
            <p className="mt-3 text-3xl font-semibold text-emerald-300">{t(submitted ? "dash.launch_protection.submitted" : "dash.launch_plan.approved_title")}</p>
            <p className="mt-2 text-lg" data-testid="plan-approved-next">
              {sweep?.launched_count != null && sweep.requested_count != null
                ? t("dash.launch_protection.members", { launched: sweep.launched_count, total: sweep.requested_count })
                : submitted ? t("dash.launch_protection.progress") : t(
                agentListening === true
                  ? "dash.launch_plan.approved_body_listening"
                  : agentListening === false
                    ? "dash.launch_plan.approved_body_tell"
                    : "dash.launch_plan.approved_body",
              )}
            </p>
            {started && plan.job_id && plan.action_type === "create_instance" ? (
              <InstanceStartupSteps jobId={plan.job_id} />
            ) : submitted ? null : (
            <p className="mt-4 inline-flex items-center gap-2 text-sm text-text-secondary">
              {started ? (
                <>
                  <CheckCircle2 className="h-4 w-4 text-emerald-400" aria-hidden />
                  {t("dash.launch_plan.started")}
                  {plan.job_id && (
                    <Link
                      href={`/dashboard/instances/${encodeURIComponent(plan.job_id)}`}
                      className="font-medium text-accent-cyan hover:underline"
                    >
                      {t("dash.launch_plan.open_instance")}
                    </Link>
                  )}
                </>
              ) : (
                <>
                  <Loader2 className="h-4 w-4 animate-spin" aria-hidden />
                  {t("dash.launch_plan.waiting_for_agent")}
                </>
              )}
            </p>
            )}
            {!(started && plan.job_id && plan.action_type === "create_instance") && (
              <div className="mx-auto mt-5 max-w-xs">
                <BackToChat />
              </div>
            )}
          </div>
        )}

        {declined && (
          <div data-testid="plan-declined" role="status" className="mt-8 rounded-2xl border border-border/70 p-6 text-center">
            <XCircle className="mx-auto h-10 w-10 text-text-muted" aria-hidden />
            <p className="mt-3 text-2xl font-semibold">{t("dash.launch_plan.declined_title")}</p>
            <p className="mt-2 text-text-secondary">{t("dash.launch_plan.declined_body")}</p>
          </div>
        )}

        {expired && !declined && (
          <div data-testid="plan-expired" role="status" className="mt-8 rounded-2xl border border-border/70 p-6 text-center">
            <Clock3 className="mx-auto h-10 w-10 text-text-muted" aria-hidden />
            <p className="mt-3 text-2xl font-semibold">{t("dash.launch_plan.expired_title")}</p>
            <p className="mt-2 text-text-secondary">{t("dash.launch_plan.expired_body")}</p>
          </div>
        )}

        {awaitingApproval && !canReview && (
          <p className="mt-6 text-sm text-text-muted">
            {t("dash.launch_plan.inference_review_access")}
          </p>
        )}
      </div>
    </div>
  );
}
