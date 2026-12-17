"use client";

import { useRef, useState, useSyncExternalStore, type CSSProperties } from "react";
import { RotateCcw } from "lucide-react";
import type { PodGpu } from "@/lib/profile-api";
import type { Translate } from "../text";
import { gpuArtKind } from "./GpuArtCards";
import "./mini.css";

export const finishes = [
  "Glacier", "Eclipse", "Forge", "Orbit", "Halo", "Hazard", "Pearl", "Stealth",
  "Mocha", "Tide", "Bullion", "Redline", "Circuit", "Cobalt", "Quad", "Prism",
] as const;
type Finish = (typeof finishes)[number];
type Card = Pick<PodGpu, "model" | "gpu_device_id"> & Partial<Pick<PodGpu, "state">>;

// The finish is only an illustration. Its name never goes into a layout or launch.
export function defaultFinish(gpu: Card): Finish {
  switch (gpuArtKind(gpu.model)) {
    case "rtx2060": return "Glacier";
    case "rtx3060": return "Eclipse";
    case "rtx4090": return "Cobalt";
    case "rtx5090": return "Quad";
    case "h100":
    case "a100":
    case "b200":
    case "l40s": return "Bullion";
  }
  let seed = 0;
  for (const c of gpu.gpu_device_id) seed = Math.imul(31, seed) + c.charCodeAt(0);
  return finishes[(seed >>> 0) % finishes.length];
}

const eventName = "xcelsior:gpu-illustration";
const keyFor = (gpu: Card) => `xcelsior.gpu-illustration.${gpu.gpu_device_id}`;
const session = new Map<string, Finish>();
function subscribe(onChange: () => void) {
  window.addEventListener(eventName, onChange);
  window.addEventListener("storage", onChange);
  return () => {
    window.removeEventListener(eventName, onChange);
    window.removeEventListener("storage", onChange);
  };
}
function readFinish(gpu: Card) {
  const key = keyFor(gpu);
  try {
    const saved = localStorage.getItem(key);
    return session.get(key) ?? finishes.find((f) => f === saved) ?? defaultFinish(gpu);
  } catch {
    return session.get(key) ?? defaultFinish(gpu);
  }
}
function changeFinish(gpu: Card, value: string) {
  const finish = finishes.find((f) => f === value);
  if (!finish) return;
  const key = keyFor(gpu);
  try {
    localStorage.setItem(key, finish);
    session.delete(key);
  } catch {
    session.set(key, finish);
  }
  window.dispatchEvent(new Event(eventName));
}
function useFinish(gpu: Card) {
  return useSyncExternalStore(subscribe, () => readFinish(gpu), () => defaultFinish(gpu));
}

/** One six-face SVG per design. Rack thumbnails only mount the front. */
export function GpuMini({ gpu, solid = false }: { gpu: Card; solid?: boolean }) {
  const finish = useFinish(gpu);
  const motion = gpu.state === "busy" || gpu.state === "idle" ? `#${gpu.state}` : "";
  const style = { "--pf-skin": `url("/profile/gpu/${finish.toLowerCase()}.svg${motion}")` } as CSSProperties;
  return (
    <span aria-hidden="true" className="pf-mini" data-finish={finish} style={style}>
      <span className="pf-mini__body">
        <span className="pf-mini__front" />
        {solid ? <>
          <span className="pf-mini__back" />
          <span className="pf-mini__top" />
          <span className="pf-mini__bottom" />
          <span className="pf-mini__left" />
          <span className="pf-mini__right" />
        </> : null}
      </span>
    </span>
  );
}

const initial = { x: -16, y: -17 };
export function GpuInspector({ gpu, t, owner }: { gpu: Card; t: Translate; owner: boolean }) {
  const finish = useFinish(gpu);
  const [view, setView] = useState(initial);
  const drag = useRef<{ id: number; x: number; y: number } | null>(null);
  return (
    <div className="pf-inspector">
      <div
        className="pf-inspector__stage"
        role="group"
        tabIndex={0}
        aria-label={t("profile.gpus.rotate")}
        style={{ "--pf-rx": `${view.x}deg`, "--pf-ry": `${view.y}deg` } as CSSProperties}
        onPointerDown={(e) => {
          if (!e.isPrimary || e.button !== 0) return;
          e.currentTarget.setPointerCapture(e.pointerId);
          drag.current = { id: e.pointerId, x: e.clientX - view.y, y: e.clientY + view.x };
        }}
        onPointerMove={(e) => {
          const d = drag.current;
          if (d?.id === e.pointerId) setView({ x: d.y - e.clientY, y: e.clientX - d.x });
        }}
        onLostPointerCapture={() => { drag.current = null; }}
        onDoubleClick={() => setView(initial)}
        onKeyDown={(e) => {
          const { x, y } = view;
          switch (e.key) {
            case "ArrowUp": setView({ x: x + 15, y }); break;
            case "ArrowDown": setView({ x: x - 15, y }); break;
            case "ArrowLeft": setView({ x, y: y - 15 }); break;
            case "ArrowRight": setView({ x, y: y + 15 }); break;
            case "Home": setView(initial); break;
            default: return;
          }
          e.preventDefault();
        }}
      >
        <GpuMini gpu={gpu} solid />
      </div>
      <div className="pf-inspector__tools">
        {owner ? (
          <label>
            {t("profile.gpus.style")}
            <select value={finish} onChange={(e) => changeFinish(gpu, e.currentTarget.value)}>
              {finishes.map((name) => <option key={name}>{name}</option>)}
            </select>
          </label>
        ) : <span>{gpu.model}</span>}
        <button type="button" onClick={() => setView(initial)} aria-label={t("profile.gpus.reset_view")} title={t("profile.gpus.reset_view")}>
          <RotateCcw size={15} aria-hidden="true" />
        </button>
      </div>
    </div>
  );
}
