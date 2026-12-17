"use client";

import { useEffect, useState, type KeyboardEvent, type ReactNode } from "react";
import { ChevronLeft, ChevronRight } from "lucide-react";
import type { GpuState } from "@/lib/profile-api";
import { useMounted, useReducedMotion } from "../motion";
import { tf, type Translate } from "../text";
import GpuArt from "./GpuArt";
import "./gpus.css";
import "./carousel.css";

export type CarouselGpu = {
  key: string;
  model: string;
  state?: GpuState;
  caption?: ReactNode;
};

export type Step = 1 | -1;

/**
 * Which way a move from `from` to `to` goes: the short way round, so the last
 * card's next is the first. When both ways are as short (two cards, or the
 * card opposite), it goes the direct way.
 */
export function stepBetween(from: number, to: number, count: number): Step {
  if (count < 2) return to >= from ? 1 : -1;
  const ahead = (((to - from) % count) + count) % count;
  const behind = (((from - to) % count) + count) % count;
  if (ahead === behind) return to >= from ? 1 : -1;
  return ahead < behind ? 1 : -1;
}

/** Longest the outgoing drawing is kept, should its animation never report that it ended. */
const LEAVE_MS = 700;

/**
 * The GPU drawings one at a time, with an arrow either side. A card floats in
 * from the side it was flipped towards and the one it replaces drifts out the
 * other way; under reduced motion it simply changes.
 *
 * The drawing for each card comes from its model (GpuArt), so the carousel
 * never decides what a GPU looks like.
 */
export default function GpuCarousel({
  items,
  index,
  onIndexChange,
  label,
  artLabel,
  t,
  uid,
  enterFrom = 1,
  dots = false,
  className = "",
}: {
  items: CarouselGpu[];
  index: number;
  onIndexChange: (next: number, step: Step) => void;
  label: string;
  artLabel: (gpu: CarouselGpu) => string;
  t: Translate;
  uid: string;
  /** The side the first card floats in from, for a carousel that mounts again on each move. */
  enterFrom?: Step;
  dots?: boolean;
  className?: string;
}) {
  // As on the rest of the profile, motion is armed only once JavaScript is there to disarm it.
  const mounted = useMounted();
  const reduced = useReducedMotion();
  const motion = mounted && !reduced;
  const count = items.length;
  const at = count ? ((index % count) + count) % count : 0;
  const current = items[at];

  // The card that was showing, kept for its exit while the new one comes in.
  const [seen, setSeen] = useState({ key: current?.key, at, step: enterFrom });
  const [leaving, setLeaving] = useState<{ item: CarouselGpu; step: Step } | null>(null);
  // The way an arrow asked to go: with two cards, next and previous land on the same one.
  const [asked, setAsked] = useState<{ to: number; step: Step } | null>(null);
  if (current && seen.key !== current.key) {
    const step = asked?.to === at ? asked.step : stepBetween(seen.at, at, count);
    const before = items.find((item) => item.key === seen.key);
    setLeaving(before && motion ? { item: before, step } : null);
    setSeen({ key: current.key, at, step });
  }

  useEffect(() => {
    if (!leaving) return;
    const timer = setTimeout(() => setLeaving(null), LEAVE_MS);
    return () => clearTimeout(timer);
  }, [leaving]);

  if (!current) return null;
  const many = count > 1;
  const go = (step: Step) => {
    if (!many) return;
    const to = (at + step + count) % count;
    setAsked({ to, step });
    onIndexChange(to, step);
  };
  const onKey = (e: KeyboardEvent<HTMLDivElement>) => {
    if (e.key === "ArrowRight") go(1);
    else if (e.key === "ArrowLeft") go(-1);
    else return;
    e.preventDefault();
  };

  return (
    <div
      className={`pf-car${motion ? " is-motion" : ""}${className ? ` ${className}` : ""}`}
      role="group"
      aria-roledescription="carousel"
      aria-label={label}
      onKeyDown={onKey}
      data-testid="gpu-carousel"
    >
      <div className="pf-car__stage">
        {many ? (
          <button
            type="button"
            className="pf-car__arrow pf-car__arrow--prev"
            onClick={() => go(-1)}
            aria-label={t("gpus.showcase_prev")}
            data-testid="gpu-carousel-prev"
          >
            <ChevronLeft size={20} strokeWidth={2.2} aria-hidden="true" />
          </button>
        ) : null}
        <div className="pf-car__track">
          {leaving ? (
            <div
              key={`out-${leaving.item.key}`}
              className="pf-car__slide is-leaving"
              data-step={leaving.step}
              aria-hidden="true"
              onAnimationEnd={(e) => {
                if (e.target === e.currentTarget) setLeaving(null);
              }}
            >
              <div className="pf-car__art">
                <GpuArt uid={`${uid}-out`} model={leaving.item.model} state={leaving.item.state ?? "idle"} label="" />
              </div>
            </div>
          ) : null}
          <div key={current.key} className="pf-car__slide is-entering" data-step={seen.step} data-testid="gpu-carousel-slide">
            <div className="pf-car__art pf-car__float">
              <GpuArt uid={`${uid}-art`} model={current.model} state={current.state ?? "idle"} label={artLabel(current)} />
            </div>
          </div>
        </div>
        {many ? (
          <button
            type="button"
            className="pf-car__arrow pf-car__arrow--next"
            onClick={() => go(1)}
            aria-label={t("gpus.showcase_next")}
            data-testid="gpu-carousel-next"
          >
            <ChevronRight size={20} strokeWidth={2.2} aria-hidden="true" />
          </button>
        ) : null}
      </div>

      {current.caption ? (
        <div key={`cap-${current.key}`} className="pf-car__caption">
          {current.caption}
        </div>
      ) : null}

      {many ? (
        <div className="pf-car__foot">
          {dots ? (
            <div className="pf-car__dots">
              {items.map((item, i) => (
                <button
                  key={item.key}
                  type="button"
                  className={`pf-car__dot${i === at ? " is-on" : ""}`}
                  aria-label={tf(t, "gpus.showcase_go", { model: item.model })}
                  aria-current={i === at ? "true" : undefined}
                  onClick={() => {
                    if (i === at) return;
                    const step = stepBetween(at, i, count);
                    setAsked({ to: i, step });
                    onIndexChange(i, step);
                  }}
                />
              ))}
            </div>
          ) : null}
          <span className="pf-car__pos pf-mono" aria-live="polite" data-testid="gpu-carousel-pos">
            {tf(t, "gpus.showcase_pos", { n: at + 1, total: count })}
          </span>
        </div>
      ) : null}
    </div>
  );
}
