"use client";

/**
 * The owner's first look at their own profile: a lit box glides from one
 * part of the page to the next, the page scrolling each one into view first,
 * with a card beside it that says what the part is and what to do with it.
 * Most of all, how the pod goes live: GPUs dragged from the tray into bays.
 *
 * It opens by itself once per handle on this browser, only for the owner
 * viewing as themselves (never for a visitor or in the visitor preview), and
 * again from the Tour button or a `xcelsior:profile-tour` event. Esc skips,
 * the arrow keys move, and focus stays in the card.
 */
import { useCallback, useEffect, useId, useMemo, useRef, useState } from "react";
import { ArrowLeft, ArrowRight, Check, Compass } from "lucide-react";
import { useLocale } from "@/lib/locale";
import { useReducedMotion } from "../motion";
import { tf, type Translate } from "../text";
import { PROFILE_TOUR_EVENT, TOUR_OPEN_ATTR, markTourSeen, requestProfileTour, tourDue, type ProfileTourDetail } from "./event";
import { placeCard, planStop, scrollFor, spotFor, type Box, type Frame, type Plan } from "./geometry";
import { findTarget, presentSteps, stepFrom, tourSteps, type TourStep, type TourTarget } from "./steps";
import "./tour.css";

/** How long the page settles before the tour opens by itself. */
const OPEN_DELAY_MS = 900;
/** How long an opening tour waits for the pod to be read before it goes without it. */
const WAIT_MS = 4000;
const POLL_MS = 250;
/** The spotlight's move from one part to the next (tour.css matches it). */
const GLIDE_MS = 480;
/** A scroll is done after this many still frames, or after this long. */
const STILL_FRAMES = 3;
const SCROLL_MAX_MS = 1400;
/** A part gone from the page this many frames running is passed over. */
const GONE_FRAMES = 12;
const FOCUSABLE = 'button:not([disabled]), [href], [tabindex]:not([tabindex="-1"])';
/** Until the card is measured. */
const CARD_GUESS = { w: 360, h: 210 };

type Phase = "move" | "rest";

interface Motion {
  /** Scrolling the part into view (the box holds still), gliding to it, or resting on it. */
  stage: "scroll" | "glide" | "rest";
  since: number;
  lastY: number;
  still: number;
  gone: number;
  plan: Plan | null;
  target: TourTarget | null;
}

function boxOf(el: Element): Box {
  const r = el.getBoundingClientRect();
  return { x: r.left, y: r.top, w: r.width, h: r.height };
}

function frameNow(withInset: boolean): Frame {
  const root = document.documentElement;
  // The site's sticky bar sets the page's scroll padding; a part scrolled under it would be hidden.
  const inset = withInset ? parseFloat(getComputedStyle(root).scrollPaddingTop) || 0 : 0;
  return { w: root.clientWidth || window.innerWidth, h: window.innerHeight, inset };
}

function cardSize(card: HTMLElement | null) {
  return card && card.offsetWidth > 0 ? { w: card.offsetWidth, h: card.offsetHeight } : CARD_GUESS;
}

/** Plan the stop for `el` and scroll the page to it. */
function aim(m: Motion, el: HTMLElement, card: HTMLElement | null, reduced: boolean, now: number) {
  const box = boxOf(el);
  const plan = planStop(box, frameNow(true), cardSize(card));
  m.plan = plan;
  m.stage = "scroll";
  m.since = now;
  m.lastY = window.scrollY;
  m.still = 0;
  const max = Math.max(0, document.documentElement.scrollHeight - window.innerHeight);
  const goal = scrollFor(box, plan, window.scrollY, max);
  if (Math.abs(goal - window.scrollY) > 1) window.scrollTo({ top: goal, behavior: reduced ? "instant" : "smooth" });
}

export interface ProfileTourProps {
  handle: string;
  /** A host's profile; otherwise an owner with no machine yet. */
  host: boolean;
  /** The owner viewing as themselves: false for the visitor preview. */
  enabled: boolean;
}

export default function ProfileTour({ handle, host, enabled }: ProfileTourProps) {
  const { t: rawT } = useLocale();
  const t = rawT as Translate;
  const reduced = useReducedMotion();
  const uid = useId().replace(/[^a-zA-Z0-9_-]/g, "");
  const steps = useMemo(() => tourSteps(t, host), [t, host]);
  const [open, setOpen] = useState(false);
  const [present, setPresent] = useState<TourStep[]>([]);
  const [current, setCurrent] = useState<TourTarget | null>(null);
  const [phase, setPhase] = useState<Phase>("move");
  const [run, setRun] = useState(0);
  const spotRef = useRef<HTMLDivElement>(null);
  const cardRef = useRef<HTMLDivElement>(null);
  const restoreRef = useRef<HTMLElement | null>(null);
  const openedRef = useRef(false);
  const moveRef = useRef<(dir: 1 | -1) => void>(() => {});
  const motionRef = useRef<Motion>({ stage: "rest", since: 0, lastY: 0, still: 0, gone: 0, plan: null, target: null });
  const visible = open && enabled;

  // While the tour runs the page may show what an empty section will hold (the
  // reviews section's sample review); it reads this mark on the document.
  useEffect(() => {
    if (!visible) return;
    const root = document.documentElement;
    root.setAttribute(TOUR_OPEN_ATTR, "");
    return () => root.removeAttribute(TOUR_OPEN_ATTR);
  }, [visible]);

  const goTo = useCallback((step: TourStep, found: TourStep[]) => {
    setPresent(found);
    setCurrent(step.target);
    setPhase("move");
    setRun((n) => n + 1);
  }, []);

  const begin = useCallback(() => {
    const found = presentSteps(steps);
    if (!found.length) return;
    openedRef.current = true;
    markTourSeen(handle);
    if (!open) {
      const active = document.activeElement;
      restoreRef.current = active instanceof HTMLElement && active !== document.body ? active : null;
    }
    setOpen(true);
    goTo(found[0], found);
  }, [steps, handle, open, goTo]);

  const close = useCallback(() => {
    setOpen(false);
    setCurrent(null);
  }, []);

  const move = useCallback(
    (dir: 1 | -1) => {
      const found = presentSteps(steps);
      const step = stepFrom(steps, found, current, dir);
      if (step) goTo(step, found);
      else if (dir > 0) close();
      else setPresent(found);
    },
    [steps, current, goTo, close],
  );

  useEffect(() => {
    moveRef.current = move;
  }, [move]);

  // The Tour button, or another page, asks for it.
  useEffect(() => {
    if (!enabled) return;
    const onTour = (ev: Event) => {
      const asked = (ev as CustomEvent<ProfileTourDetail | null | undefined>).detail?.handle;
      if (asked && asked.toLowerCase() !== handle.toLowerCase()) return;
      begin();
    };
    window.addEventListener(PROFILE_TOUR_EVENT, onTour);
    return () => window.removeEventListener(PROFILE_TOUR_EVENT, onTour);
  }, [enabled, handle, begin]);

  // First visit: once the page has settled, no other dialog is up, and the pod has been read (or not, after a wait).
  useEffect(() => {
    if (!enabled || openedRef.current || !tourDue(handle)) return;
    const started = Date.now();
    const id = window.setInterval(() => {
      const waited = Date.now() - started;
      if (waited < OPEN_DELAY_MS || openedRef.current) return;
      if (document.querySelector('[aria-modal="true"]')) return;
      if (waited < WAIT_MS && steps.some((s) => s.wait && !findTarget(s.target))) return;
      window.clearInterval(id);
      if (tourDue(handle)) begin();
    }, POLL_MS);
    return () => window.clearInterval(id);
  }, [enabled, handle, steps, begin]);

  // Each stop: scroll its part into view; the loop below moves the box once the page is still.
  useEffect(() => {
    if (!visible || !current) return;
    const m = motionRef.current;
    m.target = current;
    m.gone = 0;
    m.plan = null;
    m.stage = "scroll";
    m.since = performance.now();
    m.lastY = window.scrollY;
    m.still = 0;
    const card = cardRef.current;
    const el = findTarget(current);
    if (el) aim(m, el, card, reduced, performance.now());
    const active = document.activeElement;
    if (card && (!active || !card.contains(active) || (active as HTMLButtonElement).disabled)) card.focus({ preventScroll: true });
  }, [visible, current, run, reduced]);

  // Keys, and focus kept in the card.
  useEffect(() => {
    if (!visible) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.defaultPrevented || e.altKey || e.ctrlKey || e.metaKey) return;
      if (e.key === "Escape") {
        e.preventDefault();
        close();
      } else if (e.key === "ArrowRight") {
        e.preventDefault();
        move(1);
      } else if (e.key === "ArrowLeft") {
        e.preventDefault();
        move(-1);
      } else if (e.key === "Tab") {
        const card = cardRef.current;
        if (!card) return;
        const items = Array.from(card.querySelectorAll<HTMLElement>(FOCUSABLE));
        const at = document.activeElement;
        const inside = !!at && at !== card && card.contains(at);
        if (!items.length) {
          e.preventDefault();
          card.focus();
        } else if (e.shiftKey && (!inside || at === items[0])) {
          e.preventDefault();
          items[items.length - 1].focus();
        } else if (!e.shiftKey && (!inside || at === items[items.length - 1])) {
          e.preventDefault();
          items[0].focus();
        }
      }
    };
    const onFocus = (e: FocusEvent) => {
      const card = cardRef.current;
      if (card && e.target instanceof Node && !card.contains(e.target)) card.focus({ preventScroll: true });
    };
    document.addEventListener("keydown", onKey);
    document.addEventListener("focusin", onFocus);
    return () => {
      document.removeEventListener("keydown", onKey);
      document.removeEventListener("focusin", onFocus);
    };
  }, [visible, move, close]);

  // Focus goes to the card on opening, and back where it was (the Tour button) on closing,
  // without scrolling away from where the tour ended. This runs after the focus guard above is gone.
  useEffect(() => {
    if (visible) {
      cardRef.current?.focus({ preventScroll: true });
      return;
    }
    const back = restoreRef.current;
    restoreRef.current = null;
    if (back?.isConnected) back.focus({ preventScroll: true });
  }, [visible]);

  // Every frame while open: wait out the scroll, glide the box to the part, then keep box and card on it.
  useEffect(() => {
    if (!visible) return;
    let raf = 0;
    let spotAt = "";
    let cardAt = "";
    const tick = (now: number) => {
      raf = requestAnimationFrame(tick);
      const m = motionRef.current;
      const spot = spotRef.current;
      const card = cardRef.current;
      if (!spot || !card || !m.target) return;
      if (m.stage === "scroll") {
        const y = window.scrollY;
        if (Math.abs(y - m.lastY) < 0.5) m.still += 1;
        else {
          m.still = 0;
          m.lastY = y;
        }
        if (m.still < STILL_FRAMES && now - m.since < SCROLL_MAX_MS) return;
        m.stage = "glide";
        m.since = now;
        spot.dataset.glide = reduced ? "0" : "1";
      } else if (m.stage === "glide" && now - m.since >= (reduced ? 0 : GLIDE_MS)) {
        m.stage = "rest";
        spot.dataset.glide = "0";
        setPhase("rest");
      }
      const el = findTarget(m.target);
      if (!el) {
        m.gone += 1;
        if (m.gone === GONE_FRAMES) moveRef.current(1);
        return;
      }
      m.gone = 0;
      if (!m.plan) {
        // The part arrived after its stop began (the pod, read late): bring it into view now.
        aim(m, el, card, reduced, now);
        return;
      }
      const frame = frameNow(false);
      const s = spotFor(boxOf(el), m.plan.maxH);
      const c = placeCard(s, frame, cardSize(card), m.plan.side);
      const nextSpot = `${Math.round(s.x)},${Math.round(s.y)},${Math.round(s.w)},${Math.round(s.h)}`;
      if (nextSpot !== spotAt) {
        spotAt = nextSpot;
        spot.style.transform = `translate3d(${Math.round(s.x)}px, ${Math.round(s.y)}px, 0)`;
        spot.style.width = `${Math.round(s.w)}px`;
        spot.style.height = `${Math.round(s.h)}px`;
      }
      const nextCard = `${Math.round(c.x)},${Math.round(c.y)}`;
      if (nextCard !== cardAt) {
        cardAt = nextCard;
        card.style.transform = `translate3d(${Math.round(c.x)}px, ${Math.round(c.y)}px, 0)`;
        card.dataset.side = c.side;
      }
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [visible, reduced]);

  const step = visible && current ? (steps.find((s) => s.target === current) ?? null) : null;
  if (!step) return null;

  const n = Math.max(1, present.findIndex((s) => s.target === step.target) + 1);
  const total = Math.max(n, present.length);
  const first = !stepFrom(steps, present, step.target, -1);
  const last = !stepFrom(steps, present, step.target, 1);

  return (
    <div className="pf-tour" data-phase={phase}>
      {/* The page under the tour is looked at, not used: clicks stop here; the wheel still scrolls. */}
      <div className="pf-tour__catch" aria-hidden="true" />
      <div ref={spotRef} className="pf-tour__spot" aria-hidden="true" />
      <div
        ref={cardRef}
        className="pf-tour__card"
        role="dialog"
        aria-modal="true"
        aria-label={t("profile.tour.label")}
        aria-describedby={`${uid}-body`}
        tabIndex={-1}
        data-testid="profile-tour"
      >
        <div className="pf-tour__head">
          <span className="pf-tour__count pf-mono" data-testid="tour-count">
            {tf(t, "profile.tour.step", { n, total })}
          </span>
          <button type="button" className="pf-tour__skip pf-mono" onClick={close}>
            {t("profile.tour.skip")}
          </button>
        </div>
        <span className="pf-tour__bar" aria-hidden="true">
          <span style={{ width: `${Math.round((n / total) * 100)}%` }} />
        </span>
        <div aria-live="polite">
          <h2 className="pf-tour__title">{step.title}</h2>
          <p id={`${uid}-body`} className="pf-tour__body">
            {step.body}
          </p>
        </div>
        <div className="pf-tour__foot">
          <button type="button" className="pf-btn pf-btn--sec pf-tour__btn" onClick={() => move(-1)} disabled={first}>
            <ArrowLeft size={15} aria-hidden="true" />
            {t("profile.tour.back")}
          </button>
          <button type="button" className="pf-btn pf-btn--pri pf-tour__btn" onClick={() => move(1)}>
            {last ? t("profile.tour.done") : t("profile.tour.next")}
            {last ? <Check size={15} aria-hidden="true" /> : <ArrowRight size={15} aria-hidden="true" />}
          </button>
        </div>
      </div>
    </div>
  );
}

/** Starts the tour again; sits in the owner's top bar beside the You / Visitor switch. */
export function TourButton({ handle }: { handle: string }) {
  const { t: rawT } = useLocale();
  const t = rawT as Translate;
  return (
    <button type="button" className="pf-tour-btn pf-mono" onClick={() => requestProfileTour(handle)} data-testid="tour-replay">
      <Compass size={14} strokeWidth={2.2} aria-hidden="true" />
      {t("profile.tour.button")}
    </button>
  );
}

export { ProfileTour };
