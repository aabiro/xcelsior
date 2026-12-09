"use client";

/**
 * Launching the one GPU a visitor picked on the rack. They choose an image
 * from the published templates, on-demand or spot at the card's published
 * rate, and when it stops itself; the panel shows the most that can cost.
 * Then it follows the instance's own status (placing, pulling the image,
 * starting) until the worker reports it running, and hands over the terminal.
 */
import { useCallback, useEffect, useState } from "react";
import Link from "next/link";
import { ArrowRight, Check, LoaderCircle, ShieldCheck, Terminal } from "lucide-react";
import { fetchImageTemplates, fetchInstance, launchInstance, type ImageTemplate, type LaunchInstanceParams } from "@/lib/api";
import type { PodGpu } from "@/lib/profile-api";
import { formatMicrosAmount } from "../format";
import { tf, type Translate } from "../text";
import { launchFix, launchProblem, rateText, type LaunchProblem } from "./copy";
import { STOP_HOURS, launchPhase, maxCostMicros } from "./rack";

/** How often a starting instance is read, and how long before the panel stops waiting on it. */
const POLL_MS = 2_500;
const PATIENCE_MS = 10 * 60_000;

type Mode = "on_demand" | "spot";

/** `POST /instance` fields for one exact GPU with a time limit (see `JobIn` in api/routes/instances.py). */
type PinnedLaunch = LaunchInstanceParams & { gpu_device_id: string; max_runtime_minutes: number };

let templatesRead: Promise<ImageTemplate[]> | null = null;

function readTemplates(): Promise<ImageTemplate[]> {
  if (!templatesRead) {
    templatesRead = fetchImageTemplates().then((r) => r.templates ?? []);
    templatesRead.catch(() => {
      templatesRead = null;
    });
  }
  return templatesRead;
}

/** The request a launch from the rack sends: this card, its host, its own model and VRAM, so the quote is the rate shown. */
export function pinnedLaunch(
  gpu: Pick<PodGpu, "gpu_device_id" | "host_id" | "model" | "vram_gb">,
  opts: { handle: string; template: Pick<ImageTemplate, "id" | "image">; mode: Mode; hours: number },
): PinnedLaunch {
  return {
    name: `${gpu.model} on @${opts.handle}`.slice(0, 128),
    image: opts.template.image,
    launch_template_id: opts.template.id,
    vram_needed_gb: gpu.vram_gb,
    num_gpus: 1,
    host_id: gpu.host_id,
    gpu_device_id: gpu.gpu_device_id,
    gpu_model: gpu.model,
    pricing_mode: opts.mode,
    max_runtime_minutes: Math.round(opts.hours * 60),
    interactive: true,
  };
}

export interface LaunchPanelProps {
  gpu: PodGpu;
  slot: string;
  handle: string;
  /** The host as the page names it: the display name, or the handle when there is none. */
  name: string;
  t: Translate;
  locale: string;
  signedIn: boolean;
  loginHref: string;
  /** Back from choosing: the card stays selected. */
  onClose: () => void;
  /** Back to the rack once the launch is over. */
  onDone: () => void;
  /** True while a launch is under way, so the rack keeps the panel open. */
  onRunChange: (running: boolean) => void;
  /** The instance exists: the rack should read the pod again. */
  onStarted: (instanceId: string) => void;
  /** The worker reports it running. */
  onRunning: (instanceId: string) => void;
}

type Step =
  | { kind: "pick"; problem: LaunchProblem | null }
  | { kind: "run"; id: string | null; phase: 0 | 1 | 2; since: number }
  | { kind: "done"; id: string }
  | { kind: "ended"; id: string }
  | { kind: "slow"; id: string };

export default function LaunchPanel(props: LaunchPanelProps) {
  const { gpu, slot, handle, name, t, locale, signedIn, loginHref } = props;
  const [templates, setTemplates] = useState<ImageTemplate[] | null>(null);
  const [templatesFailed, setTemplatesFailed] = useState(false);
  const [image, setImage] = useState<string | null>(null);
  const [mode, setMode] = useState<Mode>(gpu.rate_micros_per_hour.on_demand !== null ? "on_demand" : "spot");
  const [hours, setHours] = useState<number>(4);
  const [step, setStep] = useState<Step>({ kind: "pick", problem: null });

  const takeTemplates = useCallback(
    () =>
      readTemplates().then(
        (list) => {
          setTemplates(list);
          setImage((cur) => cur ?? (list.find((x) => x.id === "pytorch") ?? list[0])?.id ?? null);
        },
        () => setTemplatesFailed(true),
      ),
    [],
  );

  useEffect(() => {
    void takeTemplates();
  }, [takeTemplates]);

  const retryTemplates = () => {
    setTemplatesFailed(false);
    void takeTemplates();
  };

  const runId = step.kind === "run" ? step.id : null;
  const runSince = step.kind === "run" ? step.since : 0;
  const running = step.kind === "run";
  const { onRunning, onRunChange } = props;

  useEffect(() => {
    onRunChange(running);
  }, [running, onRunChange]);

  // Follow the instance until the worker reports it running, or it ends.
  useEffect(() => {
    if (!runId) return;
    let live = true;
    let timer: ReturnType<typeof setTimeout> | null = null;
    const tick = () => {
      fetchInstance(runId).then(
        (res) => {
          if (!live) return;
          const phase = res.instance ? launchPhase(res.instance) : 0;
          if (phase === "running") {
            setStep({ kind: "done", id: runId });
            onRunning(runId);
            return;
          }
          if (phase === "ended") {
            setStep({ kind: "ended", id: runId });
            return;
          }
          if (Date.now() - runSince > PATIENCE_MS) {
            setStep({ kind: "slow", id: runId });
            return;
          }
          setStep((s) => (s.kind === "run" && s.phase !== phase ? { ...s, phase } : s));
          timer = setTimeout(tick, POLL_MS);
        },
        () => {
          if (live) timer = setTimeout(tick, POLL_MS * 2);
        },
      );
    };
    timer = setTimeout(tick, POLL_MS);
    return () => {
      live = false;
      if (timer) clearTimeout(timer);
    };
  }, [runId, runSince, onRunning]);

  const template = templates?.find((x) => x.id === image) ?? null;
  const rates = gpu.rate_micros_per_hour;
  const rate = mode === "spot" ? rates.spot : rates.on_demand;
  const taken = step.kind === "pick" && gpu.state !== "idle";
  const ready = !!template && rate !== null && !taken;

  const go = () => {
    if (!template || rate === null) return;
    // The wait is timed from when the instance exists, so there is no clock to start yet.
    setStep({ kind: "run", id: null, phase: 0, since: 0 });
    launchInstance(pinnedLaunch(gpu, { handle, template, mode, hours })).then(
      (res) => {
        const id = res.instance?.job_id;
        if (!id) {
          setStep({ kind: "pick", problem: "other" });
          return;
        }
        setStep({ kind: "run", id, phase: 0, since: Date.now() });
        props.onStarted(id);
      },
      (err) => setStep({ kind: "pick", problem: launchProblem(err) }),
    );
  };

  const modeLabel = t(mode === "spot" ? "profile.pod.launch.mode_spot" : "profile.pod.launch.mode_on_demand");
  const imageLabel = template?.label ?? "";

  return (
    <div className="pf-lx pf-fa" data-testid="launch-panel">
      <div>
        <span className="pf-lx__kicker pf-mono">
          {tf(t, "profile.pod.launch.kicker", { slot, host: gpu.host_name, vram: gpu.vram_gb })}
        </span>
        <h3 className="pf-lx__title">
          {gpu.model} <span className="pf-gt pf-clip">{tf(t, "profile.pod.launch.on", { name })}</span>
        </h3>
      </div>

      {step.kind === "pick" ? (
        <div className="pf-lx__pick">
          <div className="pf-lx__group">
            <div className="pf-lx__k pf-mono" id={`lx-img-${gpu.gpu_device_id}`}>
              {t("profile.pod.launch.image")}
            </div>
            {templates ? (
              <div role="radiogroup" aria-labelledby={`lx-img-${gpu.gpu_device_id}`} className="pf-lx__opts">
                {templates.map((x) => (
                  <button
                    key={x.id}
                    type="button"
                    role="radio"
                    aria-checked={image === x.id}
                    title={x.description}
                    className="pf-opt pf-mono"
                    onClick={() => setImage(x.id)}
                  >
                    {x.label}
                  </button>
                ))}
              </div>
            ) : templatesFailed ? (
              <p className="pf-lx__err" role="alert">
                {t("profile.pod.launch.images_failed")}{" "}
                <button type="button" className="pf-link-btn" onClick={retryTemplates}>
                  {t("profile.pod.retry")}
                </button>
              </p>
            ) : (
              <div className="pf-lx__opts" aria-busy="true">
                <span className="pf-opt pf-opt--ghost" />
                <span className="pf-opt pf-opt--ghost" />
                <span className="pf-opt pf-opt--ghost" />
              </div>
            )}
          </div>

          <div className="pf-lx__group">
            <div className="pf-lx__k pf-mono" id={`lx-price-${gpu.gpu_device_id}`}>
              {t("profile.pod.launch.price")}
            </div>
            <div role="radiogroup" aria-labelledby={`lx-price-${gpu.gpu_device_id}`} className="pf-lx__opts">
              <button
                type="button"
                role="radio"
                aria-checked={mode === "on_demand"}
                disabled={rates.on_demand === null}
                className="pf-opt pf-mono"
                onClick={() => setMode("on_demand")}
              >
                {tf(t, "profile.pod.launch.on_demand", { price: rateText(t, rates.on_demand, locale) ?? "—" })}
              </button>
              <button
                type="button"
                role="radio"
                aria-checked={mode === "spot"}
                disabled={rates.spot === null}
                className="pf-opt pf-mono"
                data-testid="launch-spot"
                onClick={() => setMode("spot")}
              >
                {rates.spot === null
                  ? t("profile.pod.launch.spot_none")
                  : tf(t, "profile.pod.launch.spot", { price: rateText(t, rates.spot, locale) ?? "" })}
              </button>
            </div>
          </div>

          <div className="pf-lx__group">
            <div className="pf-lx__k pf-mono" id={`lx-stop-${gpu.gpu_device_id}`}>
              {t("profile.pod.launch.stop")}
            </div>
            <div role="radiogroup" aria-labelledby={`lx-stop-${gpu.gpu_device_id}`} className="pf-lx__opts">
              {STOP_HOURS.map((h) => (
                <button key={h} type="button" role="radio" aria-checked={hours === h} className="pf-opt pf-mono" onClick={() => setHours(h)}>
                  {tf(t, "profile.pod.launch.hours", { n: h })}
                </button>
              ))}
            </div>
          </div>

          <div className="pf-lx__total">
            <div>
              <div className="pf-lx__k pf-mono">{t("profile.pod.launch.at_most")}</div>
              <div className="pf-lx__max" data-testid="launch-max">
                {rate !== null ? formatMicrosAmount(maxCostMicros(rate, hours), locale) : "—"}
              </div>
              <div className="pf-lx__note pf-mono">{tf(t, "profile.pod.launch.max_note", { n: hours })}</div>
            </div>
            <div className="pf-lx__btns">
              <button type="button" className="pf-btn pf-btn--sec" onClick={props.onClose}>
                {t("profile.pod.launch.back")}
              </button>
              {signedIn ? (
                <button type="button" className="pf-btn pf-btn--pri" disabled={!ready} onClick={go} data-testid="launch-go">
                  {t("profile.pod.launch.go")}
                </button>
              ) : (
                <Link href={loginHref} className="pf-btn pf-btn--pri" data-testid="launch-sign-in">
                  {t("profile.pod.launch.sign_in")}
                </Link>
              )}
            </div>
          </div>

          {taken ? (
            <p className="pf-lx__err" role="status">
              {t("profile.pod.launch.taken")}
            </p>
          ) : null}
          {step.problem ? <Problem problem={step.problem} t={t} loginHref={loginHref} /> : null}

          <a href="#protection" className="pf-lx__safe pf-mono">
            <ShieldCheck size={13} aria-hidden="true" />
            {t("profile.pod.launch.safe")}
          </a>
        </div>
      ) : null}

      {step.kind === "run" ? (
        <ol className="pf-lx__steps" aria-live="polite">
          {[
            tf(t, "profile.pod.launch.step_place", { name, model: gpu.model }),
            tf(t, "profile.pod.launch.step_pull", { image: imageLabel }),
            t("profile.pod.launch.step_start"),
          ].map((text, i) => {
            const done = step.phase > i;
            const now = step.phase === i;
            return (
              <li key={i} className={done ? "is-done" : now ? "is-now" : "is-next"}>
                <span className="pf-lx__dot" aria-hidden="true">
                  {done ? <Check size={15} strokeWidth={2.6} /> : now ? <LoaderCircle size={15} strokeWidth={2.6} className="pf-spin" /> : null}
                </span>
                <span>{text}</span>
              </li>
            );
          })}
        </ol>
      ) : null}

      {step.kind === "done" ? (
        <div className="pf-lx__end">
          <div className="pf-lx__ok" role="status">
            <span className="pf-lx__okdot" aria-hidden="true">
              <Check size={18} strokeWidth={2.6} />
            </span>
            <span>
              <strong>{t("profile.pod.launch.done")}</strong>
              <span className="pf-mono">{tf(t, "profile.pod.launch.done_note", { image: imageLabel, mode: modeLabel, n: hours })}</span>
            </span>
          </div>
          <div className="pf-lx__btns">
            <Link href={`/dashboard/instances/${encodeURIComponent(step.id)}`} className="pf-btn pf-btn--pri">
              <Terminal size={15} aria-hidden="true" />
              {t("profile.pod.launch.open_terminal")}
            </Link>
            <button type="button" className="pf-btn pf-btn--sec" onClick={props.onDone}>
              {t("profile.pod.launch.back_to_rack")}
            </button>
          </div>
        </div>
      ) : null}

      {step.kind === "ended" || step.kind === "slow" ? (
        <div className="pf-lx__end">
          <p className="pf-lx__err" role="status">
            {t(step.kind === "ended" ? "profile.pod.launch.ended" : "profile.pod.launch.slow")}
          </p>
          <div className="pf-lx__btns">
            <Link href={`/dashboard/instances/${encodeURIComponent(step.id)}`} className="pf-btn pf-btn--pri">
              {t("profile.pod.launch.view")}
              <ArrowRight size={14} aria-hidden="true" />
            </Link>
            <button type="button" className="pf-btn pf-btn--sec" onClick={props.onDone}>
              {t("profile.pod.launch.back_to_rack")}
            </button>
          </div>
        </div>
      ) : null}
    </div>
  );
}

function Problem({ problem, t, loginHref }: { problem: LaunchProblem; t: Translate; loginHref: string }) {
  const fix = launchFix(problem, loginHref);
  return (
    <p className="pf-lx__err" role="alert" data-testid="launch-problem">
      {t(`profile.pod.launch.err.${problem}`)}
      {fix ? (
        <>
          {" "}
          <Link href={fix.href} className="pf-link">
            {t(fix.key)}
          </Link>
        </>
      ) : null}
    </p>
  );
}
