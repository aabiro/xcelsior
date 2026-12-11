"use client";

import { motion } from "framer-motion";
import type { ReactNode } from "react";

// Page content paints at full opacity, in place, the moment it renders.
//
// These wrappers used to fade and slide every block of a page in from opacity
// 0 (FadeIn, StaggerList/StaggerItem, CountUp, ScrollReveal). On every sidebar
// click the page arrived as a dark area with half-transparent content drifting
// in over it, which the owner saw as a blackout and a translucent transition
// (2026-12-09). They keep their names and props so callers need not change, but
// render their children as they are. Motion stays on things that open and close
// over the page: dialogs, popovers, drawers, menus and the AI panel.

// ── Block wrapper (formerly a fade-in) ──────────────────────────────

export function FadeIn({
  children,
  className,
}: {
  children: ReactNode;
  /** Ignored: content no longer waits to appear. Kept so callers compile unchanged. */
  delay?: number;
  className?: string;
}) {
  return <div className={className}>{children}</div>;
}

// ── List container + item (formerly staggered) ─────────────────────

export function StaggerList({
  children,
  className,
}: {
  children: ReactNode;
  className?: string;
}) {
  return <div className={className}>{children}</div>;
}

export function StaggerItem({
  children,
  className,
}: {
  children: ReactNode;
  className?: string;
}) {
  return <div className={className}>{children}</div>;
}

// ── Stat value (formerly faded in) ─────────────────────────────────

export function CountUp({
  value,
  prefix = "",
  suffix = "",
}: {
  value: number;
  prefix?: string;
  suffix?: string;
  /** Ignored: the figure shows its value at once. Kept so callers compile unchanged. */
  duration?: number;
}) {
  return (
    <span>
      {prefix}{typeof value === "number" ? value.toLocaleString() : value}{suffix}
    </span>
  );
}

// ── Hover card wrapper ──────────────────────────────────────────────

export function HoverCard({
  children,
  className,
}: {
  children: ReactNode;
  className?: string;
}) {
  return (
    <motion.div
      whileHover={{ y: -1, boxShadow: "0 6px 22px rgba(0,0,0,0.2)" }}
      transition={{ type: "spring", stiffness: 400, damping: 25 }}
      className={className}
    >
      {children}
    </motion.div>
  );
}

// ── Section wrapper (formerly revealed on scroll) ──────────────────

export function ScrollReveal({
  children,
  className,
}: {
  children: ReactNode;
  className?: string;
}) {
  return <div className={className}>{children}</div>;
}
