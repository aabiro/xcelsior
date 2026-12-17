"use client";

/**
 * 03 GPUs: one card per GPU the worker reports (a visitor sees the racked
 * ones), and the selected card's benchmark: measured specs, its xcelsior-bench
 * figures against the median of the same model on Xcelsior, and the system
 * line the worker reported. A card still running its checks has no benchmark
 * yet. The owner's "Add a GPU" card says where new cards come from: the worker
 * finds them, and the Hosting page shows them.
 */
import { useId, useState } from "react";
import Link from "next/link";
import { CircleX, LoaderCircle, Plus } from "lucide-react";
import type { GpuBench, Pod, PodGpu, PublicProfile } from "@/lib/profile-api";
import { useLocale } from "@/lib/locale";
import { SEAL_D } from "../badge-catalog";
import { formatDay, numberLocale } from "../format";
import SectionLabel from "../SectionLabel";
import { tf, type Translate } from "../text";
import { stateLabel } from "../pod/copy";
import { useLivePod } from "../pod/store";
import { GpuMini } from "./GpuMini";
import GpuCarousel, { stepBetween, type CarouselGpu, type Step } from "./GpuCarousel";
import { MEDIAN_AT, deltaSign, perfBar } from "./bench";
import { HostHardware, hostParts } from "./HostHardware";
import { useBench } from "./useBench";
import "../pod/pod.css";
import "./gpus.css";

export const HOSTING_PATH = "/dashboard/hosting";

export default function GpusSection({ profile, code = "03" }: { profile: PublicProfile; code?: string }) {
  if (!profile.host) return null;
  return <GpusView profile={profile} code={code} />;
}

export { GpusSection };

/** The cards in view: the rack's order, then (for the owner) the tray. */
export function shownGpus(pod: Pick<Pod, "bays" | "tray" | "gpus">, isOwner: boolean): string[] {
  const racked = pod.bays.filter((id): id is string => !!id && !!pod.gpus[id]);
  return isOwner ? [...racked, ...pod.tray.filter((id) => !!pod.gpus[id] && !racked.includes(id))] : racked;
}

function num(v: number, locale: string, digits: number): string {
  const d = Number.isInteger(v) ? 0 : digits;
  return v.toLocaleString(numberLocale(locale), { minimumFractionDigits: d, maximumFractionDigits: d });
}

function Seal({ uid, label }: { uid: string; label: string }) {
  return (
    <svg width="22" height="22" viewBox="-1 -1 26 26" role="img" aria-label={label}>
      <defs>
        <linearGradient id={`${uid}-seal`} x1="0" y1="0" x2="1" y2="1">
          <stop offset="0" stopColor="#38dbff" />
          <stop offset="1" stopColor="#9b6dff" />
        </linearGradient>
      </defs>
      <path d={SEAL_D} fill={`url(#${uid}-seal)`} />
      <path d="M7.6 12.3l3 3 5.8-6.2" fill="none" stroke="#ffffff" strokeWidth={2.3} strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  );
}

function GpusView({ profile, code }: { profile: PublicProfile; code: string }) {
  const { t, displayLocale } = useLocale();
  const locale = displayLocale;
  const handle = profile.handle;
  const isOwner = profile.is_owner;
  const uid = `pfgpus${useId().replace(/[^a-zA-Z0-9_-]/g, "")}`;
  const { pod, failed, reload } = useLivePod(handle);
  const [pick, setPick] = useState<string | null>(null);
  // Which way the drawing last moved, so the next one floats in from that side.
  const [navStep, setNavStep] = useState<Step>(1);

  const shown = pod ? shownGpus(pod, isOwner) : [];
  const benchId = pick && shown.includes(pick) ? pick : (shown[0] ?? null);
  const gpu = pod && benchId ? pod.gpus[benchId] : null;
  const choose = (id: string, step?: Step) => {
    const from = benchId ? shown.indexOf(benchId) : 0;
    setNavStep(step ?? stepBetween(from, shown.indexOf(id), shown.length));
    setPick(id);
  };
  const verifying = gpu?.state === "verify";
  const read = useBench(handle, gpu && !verifying ? gpu.gpu_device_id : null, gpu?.benched_at ?? null);

  return (
    <section id="gpus" className="pf-gpus" aria-labelledby={`${uid}-h`}>
      <SectionLabel code={code} id={`${uid}-h`}>
        {t("profile.gpus.label")}
      </SectionLabel>

      <div className="pf-gpus__cards" data-tour="gpus">
        {pod
          ? shown.map((id) => {
              const g = pod.gpus[id];
              const bay = pod.bays.indexOf(id);
              const on = id === benchId;
              const label = stateLabel(t, g.state);
              return (
                <button
                  key={id}
                  type="button"
                  className={`pf-gcard pf-st--${g.state}${on ? " is-on" : ""}`}
                  aria-pressed={on}
                  aria-label={tf(t, "profile.gpus.card_aria", { model: g.model, state: label.toLowerCase() })}
                  data-testid={`gpu-card-${id}`}
                  onClick={() => choose(id)}
                >
                  <span className="pf-gcard__in">
                    <span className="pf-gcard__top">
                      <span className="pf-gcard__slot pf-mono">
                        <span className={`pf-led${g.state === "verify" ? " pf-blink2" : ""}`} aria-hidden="true" />
                        {bay >= 0 ? tf(t, "profile.pod.bay", { n: bay + 1 }) : t("profile.pod.tray_slot")}
                      </span>
                      {g.state === "verify" ? (
                        <LoaderCircle size={18} strokeWidth={2.6} className="pf-spin pf-gcard__spin" role="img" aria-label={t("profile.gpus.verifying")} />
                      ) : g.verified_at ? (
                        <Seal uid={`${uid}-${id}`} label={t("profile.gpus.verified_seal")} />
                      ) : null}
                    </span>
                    <GpuMini gpu={g} />
                    <span className="pf-gcard__b">
                      <span className="pf-gcard__model">{g.model}</span>
                      <span className="pf-gcard__sub pf-mono">{tf(t, "profile.pod.gpu_sub", { vram: g.vram_gb, host: g.host_name })}</span>
                      <span className="pf-gcard__stat pf-mono">
                        {label}
                        {g.state === "verify" ? ` · ${g.checks_passed ?? 0}/${g.checks_total}` : ""}
                      </span>
                    </span>
                  </span>
                </button>
              );
            })
          : null}
        {isOwner ? (
          <Link href={HOSTING_PATH} className="pf-gcard pf-gcard--add" data-testid="add-gpu">
            <Plus size={26} strokeWidth={2} aria-hidden="true" />
            <span className="pf-gcard__addt">{t("profile.gpus.add")}</span>
            <span className="pf-gcard__addh pf-mono">{t("profile.gpus.add_hint")}</span>
          </Link>
        ) : null}
      </div>

      {!pod ? (
        <p className="pf-gpus__empty pf-mono" role={failed ? "alert" : undefined} aria-busy={!failed}>
          {failed ? (
            <>
              {t("profile.pod.err.load")}{" "}
              <button type="button" className="pf-link-btn" onClick={() => void reload()}>
                {t("profile.pod.retry")}
              </button>
            </>
          ) : (
            t("profile.pod.loading")
          )}
        </p>
      ) : !gpu ? (
        <p className="pf-gpus__empty pf-mono">{t(isOwner ? "profile.gpus.empty_owner" : "profile.gpus.empty")}</p>
      ) : (
        <BenchView
          gpu={gpu}
          bench={read.bench}
          failed={read.failed}
          loading={read.loading}
          uid={uid}
          t={t}
          locale={locale}
          nav={{
            items: shown.map((id) => ({ key: id, model: pod.gpus[id].model, state: pod.gpus[id].state })),
            index: Math.max(0, shown.indexOf(gpu.gpu_device_id)),
            onIndexChange: (next, step) => choose(shown[next], step),
            enterFrom: navStep,
          }}
        />
      )}
    </section>
  );
}

function BenchView({
  gpu,
  bench,
  failed,
  loading,
  uid,
  t,
  locale,
  nav,
}: {
  gpu: PodGpu;
  bench: GpuBench | null;
  failed: boolean;
  loading: boolean;
  uid: string;
  t: Translate;
  locale: string;
  /** The section's GPUs, so the drawing's arrows flip through them as the cards above do. */
  nav: { items: CarouselGpu[]; index: number; onIndexChange: (next: number, step: Step) => void; enterFrom: Step };
}) {
  const verifying = gpu.state === "verify";
  const shown = verifying ? null : bench;
  const benched = !!shown?.ran_at;
  // A run that failed under load reports no figures: it reads as failed, not as blanks.
  const failedRun = benched && shown?.verdict === "fail";
  const dash = "—";
  const title = shown?.title || gpu.model;
  const parts = hostParts(shown?.system, t, locale);
  const loadedWith = benched && shown?.concurrent_gpus ? shown.concurrent_gpus : null;

  const specs: { key: string; value: string; unit: string }[] = [
    {
      key: "vram",
      value: shown?.allocatable_vram_gb != null ? num(shown.allocatable_vram_gb, locale, 1) : dash,
      unit: shown?.allocatable_vram_gb != null ? t("profile.gpus.unit_gb") : "",
    },
    {
      key: "clock",
      value: shown?.sustained_clock_mhz != null ? num(Math.round(shown.sustained_clock_mhz), locale, 0) : dash,
      unit: shown?.sustained_clock_mhz != null ? t("profile.gpus.unit_mhz") : "",
    },
    {
      key: "temp",
      value: shown?.peak_temp_c != null ? num(Math.round(shown.peak_temp_c), locale, 0) : dash,
      unit: shown?.peak_temp_c != null ? t("profile.gpus.unit_c") : "",
    },
    {
      key: "throttle",
      value: shown?.thermal_throttle_pct != null ? num(shown.thermal_throttle_pct, locale, 1) : dash,
      unit: shown?.thermal_throttle_pct != null ? t("profile.gpus.unit_pct") : "",
    },
  ];

  const perf =
    shown && !failedRun
      ? ([
          ["fp16", shown.perf.fp16_tflops, 1],
          ["bw", shown.perf.memory_bandwidth_gbps, 0],
          ["h2d", shown.perf.pcie_h2d_gbps, 1],
        ] as const)
      : [];
  const anyMedian = perf.some(([, f]) => f.median !== null);

  const note = verifying
    ? t("profile.gpus.bench_pending")
    : failed
      ? t("profile.gpus.bench_failed")
      : loading || !shown
        ? ""
        : !benched
          ? t("profile.gpus.bench_none")
          : failedRun
            ? tf(t, "profile.gpus.bench_fail_note", { version: shown.bench_version, date: formatDay(shown.ran_at, locale) })
            : tf(t, anyMedian ? "profile.gpus.bench_note" : "profile.gpus.bench_note_alone", {
                model: gpu.model,
                version: shown.bench_version,
                date: formatDay(shown.ran_at, locale),
              });

  const line = verifying
    ? tf(t, "profile.gpus.checking_line", { n: gpu.checks_passed ?? 0, total: gpu.checks_total })
    : gpu.verified_at
      ? tf(t, "profile.gpus.verified_line", { date: formatDay(gpu.verified_at, locale) })
      : t("profile.gpus.unverified_line");

  return (
    <div className="pf-bench" data-testid="bench">
      {/* Each GPU gets fresh text and figures; the carousel stays mounted so the last drawing can drift out. */}
      <div key={`head-${gpu.gpu_device_id}`} className="pf-bench__head">
        <h2 className="pf-bench__title">{title}</h2>
        {gpu.verified_at && !verifying ? (
          <span className="pf-bench__seal pf-tipw" tabIndex={0}>
            <Seal uid={`${uid}-big`} label={t("profile.gpus.verified_seal")} />
            <span className="pf-tip" role="tooltip">
              {tf(t, "profile.gpus.seal_tip", { n: gpu.checks_total })}
            </span>
          </span>
        ) : null}
      </div>
      <div key={`meta-${gpu.gpu_device_id}`} className="pf-bench__meta pf-mono">
        <span className={verifying ? "is-checking" : gpu.verified_at ? "is-verified" : undefined} data-testid="bench-line">
          {line}
        </span>
        {loadedWith ? (
          <span data-testid="bench-loaded">
            {tf(t, loadedWith === 1 ? "profile.gpus.loaded_one" : "profile.gpus.loaded", { n: loadedWith })}
          </span>
        ) : null}
        {parts.length ? <span data-testid="bench-system">{parts.map((part) => part.detail).join(" · ")}</span> : null}
      </div>

      <div className="pf-bench__rig">
        <div className="pf-bench__art">
          <GpuCarousel
            uid={`${uid}-art`}
            items={nav.items}
            index={nav.index}
            onIndexChange={nav.onIndexChange}
            enterFrom={nav.enterFrom}
            label={t("profile.gpus.showcase_aria")}
            artLabel={(g) => tf(t, g.state === "busy" ? "profile.gpus.art_busy" : "profile.gpus.art", { model: g.model })}
            t={t}
          />
          <HostHardware key={`parts-${gpu.gpu_device_id}`} parts={parts} t={t} />
        </div>
        <div key={`figs-${gpu.gpu_device_id}`} className="pf-bench__figs">
          {failedRun ? (
            <div className="pf-bench__fail" data-testid="bench-fail">
              <CircleX size={22} strokeWidth={2} aria-hidden="true" />
              <span>{t("profile.gpus.bench_fail")}</span>
            </div>
          ) : (
            <div className="pf-specs">
              {specs.map((s) => (
                <div key={s.key} className={`pf-spec pf-spec--${s.key}`}>
                  <div className="pf-spec__v pf-clip" data-testid={`spec-${s.key}`}>
                    {s.value}
                    {s.unit ? <span className="pf-spec__u">{s.unit}</span> : null}
                  </div>
                  <div className="pf-spec__k pf-mono">{t(`profile.gpus.spec_${s.key}`)}</div>
                </div>
              ))}
            </div>
          )}
          {perf.length ? (
            <div className="pf-perf">
              {perf.map(([key, fig, digits]) => {
                const bar = perfBar(fig.value, fig.median);
                return (
                  <div key={key} className={`pf-perf__row pf-perf__row--${key}`} data-testid={`perf-${key}`}>
                    <div className="pf-perf__top">
                      <span className="pf-perf__t">
                        {t(`profile.gpus.perf_${key}`)} <span className="pf-perf__s pf-mono">{t(`profile.gpus.perf_${key}_unit`)}</span>
                      </span>
                      <span className="pf-perf__vals">
                        {bar.delta !== null ? (
                          <span className={`pf-perf__d pf-mono${bar.delta < 0 ? " is-below" : ""}`} data-testid={`perf-${key}-delta`}>
                            {deltaSign(bar.delta)}
                            {tf(t, "profile.pct", { n: Math.abs(bar.delta) })}
                          </span>
                        ) : null}
                        <span className="pf-perf__v">{fig.value !== null ? num(fig.value, locale, digits) : dash}</span>
                      </span>
                    </div>
                    <span className="pf-perf__track">
                      {bar.fill !== null ? (
                        <>
                          <span className="pf-perf__fill pf-bar__fill" style={{ width: `${bar.fill}%` }} data-testid={`perf-${key}-fill`} />
                          <span className="pf-perf__med" style={{ left: `${MEDIAN_AT.toFixed(1)}%` }} />
                        </>
                      ) : null}
                    </span>
                  </div>
                );
              })}
            </div>
          ) : null}
          {note ? (
            <div className="pf-perf__note pf-mono">
              {benched && anyMedian ? <span className="pf-perf__key" aria-hidden="true" /> : null}
              {note}
            </div>
          ) : null}
        </div>
      </div>
    </div>
  );
}
