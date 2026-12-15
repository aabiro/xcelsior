"use client";

import Image from "next/image";
import { useEffect, useId, useRef, useState } from "react";
import type { GpuBench } from "@/lib/profile-api";
import { numberLocale } from "../format";
import { tf, type Translate } from "../text";
import { driveSize } from "./bench";
import "./hardware.css";

type Part = {
  key: "pcie" | "cpu" | "ram" | "disk" | "network";
  icon: string;
  label: string;
  detail: string;
};

/** The text list and the miniatures share the same measured fields and units. */
export function hostParts(sys: GpuBench["system"] | undefined, t: Translate, locale: string) {
  const parts: Part[] = [];
  if (!sys) return parts;
  const num = (n: number, digits = 0) => n.toLocaleString(numberLocale(locale), { maximumFractionDigits: digits });
  const { cpu_cores: cores, cpu_threads: threads } = sys;
  const size =
    cores != null && threads != null
      ? tf(t, "profile.gpus.cores_threads", { c: num(cores), t: num(threads) })
      : cores != null
        ? tf(t, "profile.gpus.cores", { c: num(cores) })
        : threads != null
          ? tf(t, "profile.gpus.threads", { t: num(threads) })
          : null;
  const free = driveSize(sys.disk_free_gb);
  const space = free && tf(t, `profile.gpus.disk_free_${free.unit}`, { n: num(free.n, 1) });
  const cpu = [sys.cpu, size].filter(Boolean).join(" · ");
  const disk = [sys.disk, space].filter(Boolean).join(" · ");
  if (sys.pcie) parts.push({ key: "pcie", icon: "pcie", label: "PCIe", detail: sys.pcie });
  if (cpu) {
    const icon = /\b5950X\b/i.test(sys.cpu ?? "") ? "ryzen-9-5950x" : "cpu-generic";
    parts.push({ key: "cpu", icon, label: t("profile.gpus.part_cpu"), detail: cpu });
  }
  if (sys.ram_gb != null) {
    parts.push({ key: "ram", icon: "ram", label: "RAM", detail: tf(t, "profile.gpus.ram", { n: num(sys.ram_gb) }) });
  }
  if (disk) parts.push({ key: "disk", icon: "nvme", label: t("profile.gpus.part_disk"), detail: disk });
  if (sys.network) parts.push({ key: "network", icon: "ethernet", label: t("profile.gpus.part_network"), detail: sys.network });
  return parts;
}

export function HostHardware({ parts, t }: { parts: Part[]; t: Translate }) {
  const uid = useId();
  const root = useRef<HTMLDivElement>(null);
  const [open, setOpen] = useState<{ key: Part["key"]; pinned: boolean; below: boolean } | null>(null);
  const active = open?.key;
  useEffect(() => {
    if (!active) return;
    function outside(e: Event) {
      if (!root.current?.contains(e.target as Node)) setOpen(null);
    }
    function escape(e: KeyboardEvent) {
      if (e.key === "Escape") {
        e.stopPropagation();
        setOpen(null);
      }
    }
    document.addEventListener("keydown", escape, true);
    document.addEventListener("pointerdown", outside);
    document.addEventListener("focusin", outside);
    return () => {
      document.removeEventListener("keydown", escape, true);
      document.removeEventListener("pointerdown", outside);
      document.removeEventListener("focusin", outside);
    };
  }, [active]);

  if (!parts.length) return null;
  const show = (key: Part["key"], pinned: boolean) => {
    const rect = root.current?.getBoundingClientRect();
    const below = !!rect && rect.top < 220 && window.innerHeight - rect.bottom > rect.top;
    setOpen({ key, pinned, below });
  };

  return (
    <div className="pf-parts" ref={root} role="group" aria-label={t("profile.gpus.host_hardware")}>
      {parts.map(({ key, icon, label, detail }, i) => {
        const expanded = active === key;
        const tip = `${uid}-${key}`;
        const src = `/profile/hardware/${icon}.svg`;
        return (
          <button
            key={key}
            type="button"
            className={`pf-part pf-part--${key}`}
            aria-expanded={expanded}
            aria-label={label}
            aria-describedby={expanded ? tip : undefined}
            onPointerEnter={(e) => {
              if (e.pointerType === "mouse" && !open?.pinned) show(key, false);
            }}
            onPointerLeave={(e) => {
              if (!open?.pinned && e.pointerType === "mouse" && !e.currentTarget.matches(":focus-visible")) setOpen(null);
            }}
            onFocus={(e) => { if (e.currentTarget.matches(":focus-visible")) show(key, false); }}
            onBlur={() => setOpen(null)}
            onClick={() => expanded && open?.pinned ? setOpen(null) : show(key, true)}
          >
            <span className="pf-part__tile">
              <Image alt="" src={src} width={60} height={60} draggable={false} unoptimized />
            </span>
            {label}
            {expanded ? (
              <span role="tooltip" id={tip} className={`pf-part__tip${open?.below ? " is-below" : ""}`}>
                <span className="pf-part__panel">
                  <Image alt="" src={src} width={112} height={112} draggable={false} unoptimized />
                  <span>
                    <strong>{detail}</strong>
                    <span>{t(`profile.gpus.help_${key}`)}</span>
                  </span>
                </span>
                <span className="pf-part__arrow" style={{ left: `${(100 * (i + 0.5)) / parts.length}%` }} />
              </span>
            ) : null}
          </button>
        );
      })}
    </div>
  );
}
