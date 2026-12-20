"use client";

/**
 * A dashboard page leaving and the next one arriving: the old page fades up
 * and out quickly, the new one rises in a moment later (globals.css,
 * `xc-page-*`). It uses React's `<ViewTransition>`, which drives the
 * browser's View Transitions API on every App Router navigation; a browser
 * without it, or the React build in unit tests, swaps the page at once.
 *
 * Wrap the scrolling element itself (the dashboard's `<main>`): its snapshot
 * is the visible box, so a page scrolled far down does not paint over the
 * top bar while it leaves. `id` is the pathname: a new path is a new page,
 * and a change of query (?host=) is the same page and does not animate.
 */
import * as React from "react";

type ViewTransitionProps = {
  children: React.ReactNode;
  enter?: string;
  exit?: string;
  default?: string;
};

const ViewTransition = (React as unknown as { ViewTransition?: React.ComponentType<ViewTransitionProps> })
  .ViewTransition;

export const PAGE_ENTER_CLASS = "xc-page-in";
export const PAGE_EXIT_CLASS = "xc-page-out";

export function PageTransition({ id, children }: { id: string; children: React.ReactElement }) {
  if (!ViewTransition) return <React.Fragment key={id}>{children}</React.Fragment>;
  return (
    <ViewTransition key={id} enter={PAGE_ENTER_CLASS} exit={PAGE_EXIT_CLASS} default="none">
      {children}
    </ViewTransition>
  );
}
