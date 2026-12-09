"use client";

/**
 * Dragging GPUs between the tray and the bays. A mouse uses the browser's own
 * drag and drop. A finger holds a card for a moment, then drags it: a copy of
 * the card follows the finger, the bay under it lights, and letting go drops
 * it. Moving the finger before the hold ends scrolls the page as usual.
 */
import { useCallback, useEffect, useRef, useState, type DragEvent, type MouseEvent, type PointerEvent as ReactPointerEvent } from "react";

export type DropTarget = number | "tray";
export type DragFrom = number | "tray";

const HOLD_MS = 280;
const SLOP_PX = 8;

function parseTarget(raw: string | null | undefined): DropTarget | null {
  if (!raw) return null;
  if (raw === "tray") return "tray";
  const n = Number(raw);
  return Number.isInteger(n) && n >= 0 ? n : null;
}

function targetAt(x: number, y: number): DropTarget | null {
  const el = typeof document.elementFromPoint === "function" ? document.elementFromPoint(x, y) : null;
  return parseTarget(el?.closest("[data-drop]")?.getAttribute("data-drop"));
}

export function useRackDrag({
  enabled,
  onDrop,
}: {
  enabled: boolean;
  onDrop: (id: string, from: DragFrom, to: DropTarget) => void;
}) {
  const drag = useRef<{ id: string; from: DragFrom } | null>(null);
  const touching = useRef(false);
  const suppressClick = useRef(false);
  const ghostRef = useRef<HTMLDivElement | null>(null);
  const cleanupRef = useRef<(() => void) | null>(null);
  const dropRef = useRef(onDrop);
  const [over, setOver] = useState<DropTarget | null>(null);
  const [dragId, setDragId] = useState<string | null>(null);
  const [ghost, setGhost] = useState<string | null>(null);

  useEffect(() => {
    dropRef.current = onDrop;
  }, [onDrop]);

  // A held card must not scroll the page while it moves. The listener is in
  // place before any touch starts, so the browser waits for it.
  useEffect(() => {
    if (!enabled) return;
    const block = (ev: TouchEvent) => {
      if (touching.current) ev.preventDefault();
    };
    document.addEventListener("touchmove", block, { passive: false });
    return () => {
      document.removeEventListener("touchmove", block);
      cleanupRef.current?.();
    };
  }, [enabled]);

  const finish = useCallback((to: DropTarget | null) => {
    const d = drag.current;
    drag.current = null;
    setOver(null);
    setDragId(null);
    if (d && to !== null) dropRef.current(d.id, d.from, to);
  }, []);

  const startTouch = useCallback(
    (ev: ReactPointerEvent<HTMLElement>, id: string, from: DragFrom, label: string) => {
      if (ev.pointerType === "mouse" || ev.button !== 0) return;
      cleanupRef.current?.();
      const pid = ev.pointerId;
      const x0 = ev.clientX;
      const y0 = ev.clientY;
      let active = false;

      const moveGhost = (x: number, y: number) => {
        const g = ghostRef.current;
        if (g) g.style.transform = `translate(${Math.round(x)}px, ${Math.round(y)}px)`;
      };
      const move = (e: PointerEvent) => {
        if (e.pointerId !== pid) return;
        if (!active) {
          if (Math.hypot(e.clientX - x0, e.clientY - y0) > SLOP_PX) cleanup();
          return;
        }
        moveGhost(e.clientX, e.clientY);
        setOver(targetAt(e.clientX, e.clientY));
      };
      const up = (e: PointerEvent) => {
        if (e.pointerId !== pid) return;
        if (active) {
          suppressClick.current = true;
          finish(targetAt(e.clientX, e.clientY));
        }
        cleanup();
      };
      const cancel = (e: PointerEvent) => {
        if (e.pointerId !== pid) return;
        if (active) finish(null);
        cleanup();
      };
      const timer = setTimeout(() => {
        active = true;
        touching.current = true;
        drag.current = { id, from };
        setDragId(id);
        setGhost(label);
        requestAnimationFrame(() => moveGhost(x0, y0));
      }, HOLD_MS);
      function cleanup() {
        clearTimeout(timer);
        touching.current = false;
        window.removeEventListener("pointermove", move);
        window.removeEventListener("pointerup", up);
        window.removeEventListener("pointercancel", cancel);
        setGhost(null);
        cleanupRef.current = null;
      }
      cleanupRef.current = cleanup;
      window.addEventListener("pointermove", move);
      window.addEventListener("pointerup", up);
      window.addEventListener("pointercancel", cancel);
    },
    [finish],
  );

  /** Props for a card that can be picked up. */
  const source = useCallback(
    (id: string, from: DragFrom, label: string) => {
      if (!enabled) return {};
      return {
        draggable: true,
        onDragStart: (e: DragEvent<HTMLElement>) => {
          if (touching.current) {
            e.preventDefault();
            return;
          }
          drag.current = { id, from };
          setDragId(id);
          try {
            e.dataTransfer.setData("text/plain", id);
            e.dataTransfer.effectAllowed = "move";
          } catch {
            // Some browsers refuse data on synthetic drags; the ref carries it.
          }
        },
        onDragEnd: () => {
          drag.current = null;
          setDragId(null);
          setOver(null);
        },
        onPointerDown: (e: ReactPointerEvent<HTMLElement>) => startTouch(e, id, from, label),
        onClickCapture: (e: MouseEvent<HTMLElement>) => {
          if (!suppressClick.current) return;
          suppressClick.current = false;
          e.preventDefault();
          e.stopPropagation();
        },
      };
    },
    [enabled, startTouch],
  );

  /** Props for a bay or the tray that takes a dropped card. */
  const target = useCallback(
    (to: DropTarget) => {
      if (!enabled) return {};
      return {
        "data-drop": String(to),
        onDragOver: (e: DragEvent<HTMLElement>) => {
          if (!drag.current) return;
          e.preventDefault();
          e.dataTransfer.dropEffect = "move";
          setOver(to);
        },
        onDragLeave: (e: DragEvent<HTMLElement>) => {
          if (e.currentTarget.contains(e.relatedTarget as Node | null)) return;
          setOver((o) => (o === to ? null : o));
        },
        onDrop: (e: DragEvent<HTMLElement>) => {
          e.preventDefault();
          finish(to);
        },
      };
    },
    [enabled, finish],
  );

  const ghostEl = ghost ? (
    <div ref={ghostRef} className="pf-drag-ghost pf-mono" aria-hidden="true">
      {ghost}
    </div>
  ) : null;

  return { source, target, over, dragId, ghost: ghostEl };
}
