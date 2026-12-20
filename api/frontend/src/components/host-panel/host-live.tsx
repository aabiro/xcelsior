"use client";

/**
 * The moment a machine first goes live, seen on this device: its shield fills,
 * a few sparks fly, Xcel's success chime plays (when sounds are on), and the
 * card says what happens now and what to do next. Shown once per machine
 * (lib/host-panel markCelebrated); "Got it" puts it away.
 */
import { useEffect, useRef } from "react";
import Link from "next/link";
import { motion, useReducedMotion } from "framer-motion";
import { ArrowRight, Plus, Wallet, X } from "lucide-react";
import { Button, buttonVariants } from "@/components/ui/button";
import { useLocale } from "@/lib/locale";
import { playXcelSound } from "@/lib/xcel-sound";
import "./host-motion.css";

const SPARKS = [
  { x: -78, y: -54, c: "#6ee7b7", d: 1.0 },
  { x: 82, y: -48, c: "#38dbff", d: 1.03 },
  { x: -92, y: 6, c: "#9b6dff", d: 1.06 },
  { x: 94, y: 14, c: "#6ee7b7", d: 1.02 },
  { x: -50, y: 64, c: "#38dbff", d: 1.08 },
  { x: 56, y: 66, c: "#fde68a", d: 1.05 },
  { x: 4, y: -86, c: "#fde68a", d: 1.01 },
  { x: -10, y: 88, c: "#6ee7b7", d: 1.09 },
];

export function HostLiveCard({
  hostName,
  gpus,
  onDismiss,
  onSetupAnother,
}: {
  hostName: string;
  gpus: number;
  onDismiss: () => void;
  onSetupAnother: () => void;
}) {
  const { t } = useLocale();
  const reduce = useReducedMotion();
  const played = useRef(false);
  const root = useRef<HTMLElement>(null);
  useEffect(() => {
    if (played.current) return;
    played.current = true;
    playXcelSound("success");
    // On a phone the machine's header fills the screen and the moment would
    // happen below it: bring the card into view (no scroll when it already is).
    const el = root.current;
    if (el && typeof el.scrollIntoView === "function") el.scrollIntoView({ behavior: reduce ? "auto" : "smooth", block: "nearest" });
  }, [reduce]);

  return (
    <motion.section
      ref={root}
      initial={reduce ? false : { opacity: 0, scale: 0.96, y: 12 }}
      animate={{ opacity: 1, scale: 1, y: 0 }}
      exit={reduce ? { opacity: 0 } : { opacity: 0, scale: 0.98, y: -8 }}
      transition={{ type: "spring", stiffness: 260, damping: 24 }}
      className="hpx-live scroll-mt-24 rounded-2xl border border-emerald/40 bg-surface p-6"
      role="status"
      aria-live="polite"
      data-testid="host-live"
    >
      <button
        type="button"
        onClick={onDismiss}
        className="absolute right-3 top-3 rounded-md p-1 text-text-muted hover:bg-surface-hover hover:text-text-primary"
        aria-label={t("dash.hostpanel.live_dismiss")}
      >
        <X className="h-4 w-4" aria-hidden />
      </button>
      <div className="flex flex-col items-center gap-5 text-center sm:flex-row sm:items-center sm:text-left">
        <div className="relative isolate h-24 w-24 shrink-0" aria-hidden>
          <span className="hpx-live-bloom" />
          <svg viewBox="0 0 96 110" className="hpx-live-shield h-full w-full drop-shadow-[0_0_18px_rgba(52,211,153,0.45)]">
            <defs>
              <linearGradient id="hpx-live-grad" x1="0" y1="0" x2="1" y2="1">
                <stop offset="0" stopColor="#6ee7b7" />
                <stop offset="1" stopColor="#0e9f96" />
              </linearGradient>
              <clipPath id="hpx-live-clip">
                <path d="M48 4 88 18v34c0 26-17 45-40 54C25 97 8 78 8 52V18Z" />
              </clipPath>
            </defs>
            <path d="M48 4 88 18v34c0 26-17 45-40 54C25 97 8 78 8 52V18Z" fill="none" stroke="#34d399" strokeWidth="3" strokeLinejoin="round" />
            <g clipPath="url(#hpx-live-clip)">
              <rect className="fill" x="0" y="0" width="96" height="110" fill="url(#hpx-live-grad)" />
            </g>
            <path className="tick" d="M31 56l12 12 22-25" fill="none" stroke="#ffffff" strokeWidth="7" strokeLinecap="round" strokeLinejoin="round" pathLength={1} />
          </svg>
          {SPARKS.map((s, i) => (
            <span
              key={i}
              className="hpx-spark"
              style={{ ["--x" as string]: `${s.x}px`, ["--y" as string]: `${s.y}px`, ["--spark" as string]: s.c, ["--delay" as string]: `${s.d}s` }}
            />
          ))}
        </div>
        <div className="min-w-0 flex-1 space-y-2">
          <p className="text-xs font-semibold uppercase tracking-widest text-emerald">{t("dash.hostpanel.live_kicker")}</p>
          <h2 className="text-2xl font-semibold tracking-tight">{t("dash.hostpanel.live_title", { name: hostName })}</h2>
          <p className="max-w-xl text-sm leading-relaxed text-text-secondary">
            {t(gpus > 1 ? "dash.hostpanel.live_desc_many" : "dash.hostpanel.live_desc", { n: gpus })}
          </p>
          <div className="flex flex-wrap items-center justify-center gap-2 pt-2 sm:justify-start">
            <Button size="sm" variant="success" onClick={onDismiss}>
              {t("dash.hostpanel.live_ok")}
            </Button>
            <Link href="/dashboard/earnings" className={buttonVariants({ size: "sm", variant: "outline" })}>
              <Wallet className="h-4 w-4" aria-hidden />
              {t("dash.hostpanel.live_earnings")}
            </Link>
            <Button size="sm" variant="ghost" onClick={onSetupAnother}>
              <Plus className="h-4 w-4" aria-hidden />
              {t("dash.hostpanel.live_another")}
            </Button>
            <Link href="/faq#payout-schedule" className="inline-flex items-center gap-1 text-xs font-medium text-accent-cyan hover:underline">
              {t("dash.hostpanel.live_guide")}
              <ArrowRight className="h-3 w-3" aria-hidden />
            </Link>
          </div>
        </div>
      </div>
    </motion.section>
  );
}
