/**
 * Touch gestures for the web terminal: pinch to resize the text, and a
 * one-finger drag to scroll back through earlier commands.
 *
 * nvidia-smi prints a fixed table a little over 90 columns wide. A phone held
 * upright fits about 36 columns at the desktop size, so the table wrapped into
 * a mess and the command that produced it scrolled off the top. An upright
 * phone therefore starts at the smallest size (the size a phone was pinched to
 * so the GPU name reads). Two fingers still shrink or grow the text, and with
 * it the column count; the shell is told the new size like any other resize.
 * The size is remembered in this browser. A mouse, a trackpad and the desktop
 * layout are unchanged.
 */

export const TERMINAL_FONT_DEFAULT = 13;
// 6px still reads on a phone's 3x screen. It is also the size an upright phone
// starts at: wide enough that nvidia-smi's GPU line is readable. The last
// column of a current nvidia-smi can still wrap; pinch to go larger.
export const TERMINAL_FONT_MIN = 6;
export const TERMINAL_FONT_PHONE = TERMINAL_FONT_MIN;
export const TERMINAL_FONT_MAX = 24;
const STORAGE_KEY = "xcelsior.terminal.fontSize";
const PHONE_QUERY = "(max-width: 640px)";

export function clampFontSize(size: number): number {
  if (!Number.isFinite(size)) return TERMINAL_FONT_DEFAULT;
  return Math.min(TERMINAL_FONT_MAX, Math.max(TERMINAL_FONT_MIN, Math.round(size)));
}

/** The size for a pinch that started at `startSize` with the fingers `startDistance` apart. */
export function pinchFontSize(startSize: number, startDistance: number, distance: number): number {
  if (!(startDistance > 0) || !(distance > 0)) return clampFontSize(startSize);
  return clampFontSize(startSize * (distance / startDistance));
}

function narrowPhone(): boolean {
  try {
    return window.matchMedia(PHONE_QUERY).matches === true;
  } catch {
    return false;
  }
}

/** The size when this browser has not been pinched: small on an upright phone. */
export function defaultFontSize(): number {
  return narrowPhone() ? TERMINAL_FONT_PHONE : TERMINAL_FONT_DEFAULT;
}

export function storedFontSize(): number {
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (raw !== null) {
      const size = Number.parseInt(raw, 10);
      if (Number.isFinite(size)) return clampFontSize(size);
    }
  } catch {
    return defaultFontSize();
  }
  return defaultFontSize();
}

export function storeFontSize(size: number): void {
  try {
    const clamped = clampFontSize(size);
    // Clearing stores "whatever this screen starts at", so a phone that was
    // pinched back to its own size does not keep a desktop size by mistake.
    if (clamped === defaultFontSize()) window.localStorage.removeItem(STORAGE_KEY);
    else window.localStorage.setItem(STORAGE_KEY, String(clamped));
  } catch {
    // Storage refused (private browsing): the size lasts for this page.
  }
}

export interface PinchFont {
  get(): number;
  set(size: number): void;
  /** The pinch ended at `size`. */
  done(size: number): void;
}

function fingerGap(touches: TouchList): number {
  const a = touches[0];
  const b = touches[1];
  return Math.hypot(a.clientX - b.clientX, a.clientY - b.clientY);
}

/**
 * Listens on `el` in the capture phase, so a two-finger touch reaches the
 * pinch before xterm turns it into a scroll, and Safari does not zoom the
 * page instead. One finger is left to xterm. Returns a function that stops
 * listening.
 */
export function attachPinchToResize(el: HTMLElement, font: PinchFont): () => void {
  let start: { size: number; gap: number } | null = null;

  const begin = (ev: TouchEvent) => {
    if (ev.touches.length !== 2) return;
    start = { size: font.get(), gap: fingerGap(ev.touches) };
    ev.stopPropagation();
  };
  const move = (ev: TouchEvent) => {
    if (!start || ev.touches.length !== 2) return;
    ev.preventDefault();
    ev.stopPropagation();
    const next = pinchFontSize(start.size, start.gap, fingerGap(ev.touches));
    if (next !== font.get()) font.set(next);
  };
  const end = (ev: TouchEvent) => {
    if (!start || ev.touches.length >= 2) return;
    start = null;
    font.done(font.get());
  };
  // Safari's own pinch gesture, which would zoom the whole page.
  const noPageZoom = (ev: Event) => ev.preventDefault();

  const options: AddEventListenerOptions = { capture: true, passive: false };
  const listeners: [string, EventListener][] = [
    ["touchstart", begin as EventListener],
    ["touchmove", move as EventListener],
    ["touchend", end as EventListener],
    ["touchcancel", end as EventListener],
    ["gesturestart", noPageZoom],
    ["gesturechange", noPageZoom],
  ];
  for (const [type, fn] of listeners) el.addEventListener(type, fn, options);
  return () => {
    for (const [type, fn] of listeners) el.removeEventListener(type, fn, options);
  };
}

export interface TouchScroll {
  /** CSS pixels of one terminal row. */
  lineHeight(): number;
  /**
   * Scroll the display. Positive moves toward the latest line, the same
   * direction as xterm's `scrollLines`.
   */
  lines(count: number): void;
}

/**
 * A one-finger drag scrolls the terminal's own history.
 *
 * xterm draws on a canvas that covers its scrollable viewport, and it only
 * turns a mouse wheel into scrollback. On a phone the finger never becomes a
 * wheel event, so the drag scrolls the page instead: the command and the
 * prompt it was typed at slide under the site header and cannot be brought
 * back. This listens in the capture phase, before that page scroll starts,
 * and leaves two fingers to the pinch.
 */
export function attachTouchScroll(el: HTMLElement, scroll: TouchScroll): () => void {
  let tracking: { lastY: number; acc: number; dragging: boolean } | null = null;

  const begin = (ev: TouchEvent) => {
    if (ev.touches.length !== 1) {
      tracking = null;
      return;
    }
    tracking = { lastY: ev.touches[0].clientY, acc: 0, dragging: false };
  };
  const move = (ev: TouchEvent) => {
    if (!tracking || ev.touches.length !== 1) return;
    const y = ev.touches[0].clientY;
    const dy = tracking.lastY - y;
    tracking.lastY = y;
    tracking.acc += dy;
    // A tap still focuses the terminal. A real drag takes the gesture away
    // from the page so the site header cannot cover the prompt.
    if (!tracking.dragging) {
      if (Math.abs(tracking.acc) < 8) return;
      tracking.dragging = true;
    }
    ev.preventDefault();
    const height = scroll.lineHeight();
    if (!(height > 0)) return;
    const lines = Math.trunc(tracking.acc / height);
    if (lines === 0) return;
    scroll.lines(lines);
    tracking.acc -= lines * height;
  };
  const end = (ev: TouchEvent) => {
    if (ev.touches.length > 0) return;
    tracking = null;
  };

  const options: AddEventListenerOptions = { capture: true, passive: false };
  const listeners: [string, EventListener][] = [
    ["touchstart", begin as EventListener],
    ["touchmove", move as EventListener],
    ["touchend", end as EventListener],
    ["touchcancel", end as EventListener],
  ];
  for (const [type, fn] of listeners) el.addEventListener(type, fn, options);
  return () => {
    for (const [type, fn] of listeners) el.removeEventListener(type, fn, options);
  };
}

function scrollableAncestor(el: HTMLElement): HTMLElement | null {
  let node = el.parentElement;
  while (node) {
    const overflow = getComputedStyle(node).overflowY;
    if ((overflow === "auto" || overflow === "scroll") && node.scrollHeight > node.clientHeight) {
      return node;
    }
    node = node.parentElement;
  }
  return null;
}

/**
 * Keep the page where it is when the terminal's hidden input takes focus.
 *
 * iOS scrolls the page so that input is on screen. The input sits on the
 * cursor, at the new prompt, so the scroll slides the previous command and
 * its prompt under the sticky header. The caret is already inside the
 * terminal, so the page has nothing to reveal.
 */
export function holdScrollParent(el: HTMLElement): () => void {
  let scroller: HTMLElement | null = null;
  let anchor = 0;
  let until = 0;
  let restoring = false;
  const onScroll = () => {
    if (restoring || !scroller || Date.now() > until || scroller.scrollTop === anchor) return;
    restoring = true;
    scroller.scrollTop = anchor;
    restoring = false;
  };
  const onFocusIn = () => {
    const next = scrollableAncestor(el);
    if (!next) return;
    if (scroller !== next) {
      scroller?.removeEventListener("scroll", onScroll);
      scroller = next;
      scroller.addEventListener("scroll", onScroll);
    }
    anchor = scroller.scrollTop;
    until = Date.now() + 700;
  };
  el.addEventListener("focusin", onFocusIn);
  return () => {
    el.removeEventListener("focusin", onFocusIn);
    scroller?.removeEventListener("scroll", onScroll);
  };
}
