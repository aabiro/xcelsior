"use client";

/**
 * The card a click on a GPU opens beside the rack: what it is doing, three
 * facts (VRAM, measured FP16, the on-demand rate), and what the viewer can do
 * with it. The owner pauses, offers again, or moves it; a visitor launches a
 * free one, opens their own, or asks to hear when a busy one is free.
 */
import Link from "next/link";
import { Bell, BellRing, X } from "lucide-react";
import type { Pod, PodGpu } from "@/lib/profile-api";
import { formatDay, numberLocale } from "../format";
import { tf, type Translate } from "../text";
import { GpuInspector } from "../gpus/GpuMini";
import { HostHardware, hostParts } from "../gpus/HostHardware";
import { useBench } from "../gpus/useBench";
import { rateText, runningFor, stateLabel } from "./copy";
import { ownerActions, visitorActions, type Layout, type OwnerAction } from "./rack";

export interface SelectedCardProps {
  pod: Pod;
  gpu: PodGpu;
  handle: string;
  t: Translate;
  locale: string;
  now: number | null;
  isOwner: boolean;
  signedIn: boolean;
  loginHref: string;
  /** The GPU has a write in flight: its buttons wait. */
  pending: boolean;
  /** The instance this viewer launched on it from this page, when known. */
  launchedId: string | null;
  onClose: () => void;
  onOwner: (action: OwnerAction, id: string) => void;
  onLaunch: (id: string) => void;
  onNotify: (id: string) => void;
}

function ownerNote(gpu: PodGpu, layout: Layout): string {
  if (gpu.state === "busy" && gpu.pause_pending) return "pauses_when_done";
  if (gpu.state === "host") return "host";
  if (gpu.state === "verify") return "verify_owner";
  if (gpu.state === "hold") return "hold";
  if (gpu.state === "off") return "off";
  return layout.bays.includes(gpu.gpu_device_id) ? "reorder" : "tray";
}

function visitorNote(gpu: PodGpu, launchable: boolean): string | null {
  if (gpu.state === "idle") return launchable ? "billed" : "no_rate";
  if (gpu.state === "busy" && gpu.mine) return "yours";
  if (gpu.state === "verify") return "verify";
  return gpu.notify_requested ? "notify_on" : null;
}

export default function SelectedCard(props: SelectedCardProps) {
  const { pod, gpu, handle, t, locale, now, isOwner, signedIn, pending } = props;
  const layout: Layout = { bays: pod.bays, tray: pod.tray };
  const bay = pod.bays.indexOf(gpu.gpu_device_id);
  const { bench } = useBench(handle, gpu.state === "verify" ? null : gpu.gpu_device_id, gpu.benched_at);
  const fp16 = gpu.state !== "verify" ? (bench?.perf.fp16_tflops.value ?? null) : null;
  const rate = rateText(t, gpu.rate_micros_per_hour.on_demand, locale);
  const time = gpu.state === "busy" ? runningFor(gpu, now) : "";
  const slot = bay >= 0 ? tf(t, "profile.pod.bay", { n: bay + 1 }) : t("profile.pod.tray_slot");
  const verified = gpu.verified_at ? tf(t, "profile.pod.verified_on", { date: formatDay(gpu.verified_at, locale) }) : null;
  const sub = [slot, gpu.host_name, verified].filter(Boolean).join(" · ");

  const owner = isOwner ? ownerActions(gpu, layout) : [];
  const visitor = isOwner ? [] : visitorActions(gpu, { signedIn });
  const noteKey = isOwner ? ownerNote(gpu, layout) : visitorNote(gpu, visitor.includes("launch"));
  const note = noteKey ? tf(t, `profile.pod.note.${noteKey}`, { total: gpu.checks_total }) : null;
  const firstEmpty = layout.bays.indexOf(null);
  const rackInto = firstEmpty >= 0 ? firstEmpty : layout.bays.length;

  return (
    <div className={`pf-sel pf-st--${gpu.state} pf-fa`} data-testid="selected-gpu">
      <div className="pf-sel__top">
        <div className="pf-sel__id">
          <span className="pf-sel__stat pf-mono">
            <span className="pf-led" aria-hidden="true" />
            {stateLabel(t, gpu.state)}
            {time ? ` · ${time}` : ""}
          </span>
          <span className="pf-sel__model">{gpu.model}</span>
          <span className="pf-sel__sub pf-mono">{sub}</span>
        </div>
        <button type="button" className="pf-icon-btn" onClick={props.onClose} aria-label={t("profile.pod.close")}>
          <X size={14} strokeWidth={2.4} aria-hidden="true" />
        </button>
      </div>
      <GpuInspector key={`art-${gpu.gpu_device_id}`} gpu={gpu} t={t} owner={isOwner} />
      <HostHardware key={gpu.gpu_device_id} parts={hostParts(bench?.system, t, locale)} t={t} />
      <dl className="pf-sel__facts">
        <div>
          <dd>{tf(t, "profile.pod.gb", { n: gpu.vram_gb })}</dd>
          <dt className="pf-mono">{t("profile.pod.fact_vram")}</dt>
        </div>
        <div>
          <dd>{fp16 !== null ? tf(t, "profile.pod.tf", { n: fp16.toLocaleString(numberLocale(locale), { maximumFractionDigits: 1 }) }) : "—"}</dd>
          <dt className="pf-mono">{t("profile.pod.fact_fp16")}</dt>
        </div>
        <div>
          <dd>{rate ?? "—"}</dd>
          <dt className="pf-mono">{t("profile.pod.fact_rate")}</dt>
        </div>
      </dl>
      {owner.length || visitor.length ? (
        <div className="pf-sel__acts">
          {owner.map(({ key, disabled }) => (
            <button
              key={key}
              type="button"
              className={`pf-btn ${key === "resume" ? "pf-btn--pri" : "pf-btn--sec"} pf-btn--sm`}
              disabled={disabled || pending}
              onClick={() => props.onOwner(key, gpu.gpu_device_id)}
            >
              {key === "rack" ? tf(t, "profile.pod.act.rack", { n: rackInto + 1 }) : t(`profile.pod.act.${key}`)}
            </button>
          ))}
          {visitor.map((key) => {
            if (key === "launch")
              return (
                <button key={key} type="button" className="pf-btn pf-btn--pri pf-btn--sm" onClick={() => props.onLaunch(gpu.gpu_device_id)}>
                  {t("profile.pod.act.launch")}
                </button>
              );
            if (key === "open_terminal")
              return (
                <Link
                  key={key}
                  href={props.launchedId ? `/dashboard/instances/${encodeURIComponent(props.launchedId)}` : "/dashboard/instances"}
                  className="pf-btn pf-btn--pri pf-btn--sm"
                >
                  {t("profile.pod.act.open_terminal")}
                </Link>
              );
            if (key === "sign_in_to_notify")
              return (
                <Link key={key} href={props.loginHref} className="pf-btn pf-btn--sec pf-btn--sm">
                  <Bell size={14} aria-hidden="true" />
                  {t("profile.pod.act.sign_in_to_notify")}
                </Link>
              );
            return (
              <button
                key={key}
                type="button"
                className={`pf-btn ${gpu.notify_requested ? "pf-btn--pri" : "pf-btn--sec"} pf-btn--sm`}
                aria-pressed={gpu.notify_requested}
                disabled={pending}
                onClick={() => props.onNotify(gpu.gpu_device_id)}
              >
                {gpu.notify_requested ? <BellRing size={14} aria-hidden="true" /> : <Bell size={14} aria-hidden="true" />}
                {t(gpu.notify_requested ? "profile.pod.act.notify_on" : "profile.pod.act.notify")}
              </button>
            );
          })}
        </div>
      ) : null}
      {note ? <div className="pf-sel__note pf-mono">{note}</div> : null}
    </div>
  );
}
