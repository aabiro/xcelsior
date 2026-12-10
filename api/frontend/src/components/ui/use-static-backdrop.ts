"use client";

import { useCallback, useEffect, useRef, type MouseEvent } from "react";

/**
 * A form that holds typed or payment details never closes from a click on the
 * dimmed page around it (a "static backdrop"). A stray click, or the first
 * click after coming back from another window, used to close Add credits and
 * lose what was typed (owner, 2026-12-09). The panel gives a short nudge
 * instead, so the click visibly landed; Close, Cancel and Escape still close.
 */
export function useStaticBackdrop<T extends HTMLElement = HTMLDivElement>(onClose: () => void, open = true) {
  const panel = useRef<T>(null);
  const close = useRef(onClose);
  useEffect(() => {
    close.current = onClose;
  }, [onClose]);

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape" && !e.defaultPrevented) close.current();
    };
    document.addEventListener("keydown", onKey);
    return () => document.removeEventListener("keydown", onKey);
  }, [open]);

  const onBackdropClick = useCallback((e: MouseEvent<HTMLElement>) => {
    if (e.target !== e.currentTarget) return;
    const el = panel.current;
    if (!el) return;
    el.classList.remove("modal-nudge");
    // Restart the animation when clicks come in quick succession.
    void el.offsetWidth;
    el.classList.add("modal-nudge");
  }, []);

  return { panel, onBackdropClick };
}
