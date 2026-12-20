"use client";

/**
 * Xcel's sounds: short glassy chimes, synthesised with the Web Audio API so
 * nothing is downloaded and every one is the same family as the sparkle.
 *
 * - `notify`: a new notification. Two bright notes rising a fifth.
 * - `alert`: a machine needs its owner. Two notes falling a minor third,
 *   played twice, softer than an alarm and impossible to mistake for success.
 * - `success`: a machine is live. A rising arpeggio that lands on a long,
 *   shimmering octave.
 *
 * A browser lets a page make sound only after the person has interacted with
 * it, so the audio starts on the first click or key press anywhere (see
 * {@link primeXcelSounds}); a sound asked for before that is skipped, never
 * queued. One sound plays at a time, the same sound at most every few seconds,
 * and the person can turn them off (stored on this device).
 */

export type XcelSound = "notify" | "alert" | "success";

export const SOUNDS_KEY = "xcelsior-sounds";
export const SOUNDS_CHANGE_EVENT = "xcelsior-sounds-change";

/** Two sounds this close together would blur into one. */
const ANY_GAP_MS = 2_500;
/** The same sound again this soon says nothing new. */
const SAME_GAP_MS = 8_000;
const MASTER_GAIN = 0.16;

type AudioContextLike = AudioContext;

function storage(): Storage | null {
  try {
    return typeof window === "undefined" ? null : window.localStorage;
  } catch {
    return null;
  }
}

export function soundsEnabled(store: Pick<Storage, "getItem"> | null = storage()): boolean {
  return store?.getItem(SOUNDS_KEY) !== "off";
}

export function setSoundsEnabled(on: boolean, store: Pick<Storage, "setItem"> | null = storage()): void {
  try {
    store?.setItem(SOUNDS_KEY, on ? "on" : "off");
  } catch {
    /* storage blocked: the choice lasts for this page only */
  }
  if (typeof window !== "undefined") window.dispatchEvent(new CustomEvent(SOUNDS_CHANGE_EVENT, { detail: on }));
}

let ctx: AudioContextLike | null = null;
let primed = false;
let lastAny = Number.NEGATIVE_INFINITY;
const lastOf: Partial<Record<XcelSound, number>> = {};

function audioContext(): AudioContextLike | null {
  if (ctx) return ctx;
  if (typeof window === "undefined") return null;
  const Ctor =
    window.AudioContext ??
    (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
  if (!Ctor) return null;
  try {
    ctx = new Ctor();
  } catch {
    ctx = null;
  }
  return ctx;
}

/**
 * Start the audio on the person's first interaction with the page. Safe to
 * call many times; the listeners go away once the audio runs.
 */
export function primeXcelSounds(): void {
  if (primed || typeof window === "undefined") return;
  primed = true;
  const unlock = () => {
    const ac = audioContext();
    if (!ac) return;
    const done = () => {
      if (ac.state === "running") {
        window.removeEventListener("pointerdown", unlock, true);
        window.removeEventListener("keydown", unlock, true);
      }
    };
    if (ac.state === "suspended") void ac.resume().then(done, () => {});
    else done();
  };
  window.addEventListener("pointerdown", unlock, true);
  window.addEventListener("keydown", unlock, true);
}

interface Note {
  /** Hz. */
  f: number;
  /** Seconds after the sound starts. */
  at: number;
  /** Seconds the note rings. */
  len: number;
  gain?: number;
}

const SCORES: Record<XcelSound, Note[]> = {
  // E6 then B6.
  notify: [
    { f: 1318.5, at: 0, len: 0.42 },
    { f: 1975.5, at: 0.09, len: 0.7 },
  ],
  // A5 falling to F#5, twice; a lower register, rounder.
  alert: [
    { f: 880, at: 0, len: 0.3, gain: 0.9 },
    { f: 740, at: 0.13, len: 0.42, gain: 0.9 },
    { f: 880, at: 0.5, len: 0.3, gain: 0.75 },
    { f: 740, at: 0.63, len: 0.6, gain: 0.75 },
  ],
  // C6 E6 G6, landing on C7.
  success: [
    { f: 1046.5, at: 0, len: 0.35, gain: 0.8 },
    { f: 1318.5, at: 0.075, len: 0.35, gain: 0.8 },
    { f: 1568, at: 0.15, len: 0.4, gain: 0.85 },
    { f: 2093, at: 0.24, len: 1.1 },
  ],
};

/** One bell-like note: a sine body, a quieter inharmonic partial for the glass, a fast attack. */
function ring(ac: AudioContextLike, out: AudioNode, start: number, note: Note, soft: boolean) {
  const peak = (note.gain ?? 1) * (soft ? 0.7 : 1);
  const partials: [ratio: number, level: number, decay: number, type: OscillatorType][] = [
    [1, 1, 1, soft ? "triangle" : "sine"],
    [2.76, 0.22, 0.45, "sine"],
    [5.4, 0.08, 0.25, "sine"],
  ];
  for (const [ratio, level, decay, type] of partials) {
    const osc = ac.createOscillator();
    const amp = ac.createGain();
    osc.type = type;
    osc.frequency.setValueAtTime(note.f * ratio, start);
    // A breath of pitch settle, the sparkle's "ting".
    if (ratio === 1) osc.frequency.exponentialRampToValueAtTime(note.f * 1.003, start + 0.04);
    const end = start + note.len * decay;
    amp.gain.setValueAtTime(0.0001, start);
    amp.gain.exponentialRampToValueAtTime(Math.max(0.0002, peak * level), start + 0.006);
    amp.gain.exponentialRampToValueAtTime(0.0001, end);
    osc.connect(amp);
    amp.connect(out);
    osc.start(start);
    osc.stop(end + 0.05);
  }
}

/**
 * Play one of Xcel's sounds. Returns whether it played: not when sounds are
 * off, before the page has been interacted with, or too soon after another.
 */
export function playXcelSound(kind: XcelSound, opts: { force?: boolean; now?: number } = {}): boolean {
  if (!opts.force && !soundsEnabled()) return false;
  const now = opts.now ?? (typeof performance !== "undefined" ? performance.now() : Date.now());
  if (!opts.force && (now - lastAny < ANY_GAP_MS || now - (lastOf[kind] ?? Number.NEGATIVE_INFINITY) < SAME_GAP_MS)) {
    return false;
  }
  const ac = audioContext();
  if (!ac || ac.state !== "running") return false;
  lastAny = now;
  lastOf[kind] = now;

  const master = ac.createGain();
  master.gain.value = MASTER_GAIN;
  // A short echo for air: the same chime, quieter, 110 ms later and darker.
  const echo = ac.createDelay(0.5);
  echo.delayTime.value = 0.11;
  const feedback = ac.createGain();
  feedback.gain.value = 0.22;
  const tone = ac.createBiquadFilter();
  tone.type = "lowpass";
  tone.frequency.value = 3200;
  master.connect(ac.destination);
  master.connect(echo);
  echo.connect(tone);
  tone.connect(feedback);
  feedback.connect(echo);
  tone.connect(ac.destination);

  const start = ac.currentTime + 0.01;
  const score = SCORES[kind];
  for (const note of score) ring(ac, master, start + note.at, note, kind === "alert");
  // The echo loop rings down in well under a second once the notes stop.
  const tail = Math.max(...score.map((n) => n.at + n.len)) + 1.5;
  setTimeout(() => {
    for (const node of [master, echo, tone, feedback]) {
      try {
        node.disconnect();
      } catch {
        /* already gone */
      }
    }
  }, tail * 1000);
  return true;
}

/**
 * Play a sound now, from a click (the sound toggle's preview): starts the
 * audio if the browser has not yet, and ignores the off switch and the gaps.
 */
export async function previewXcelSound(kind: XcelSound = "notify"): Promise<boolean> {
  const ac = audioContext();
  if (!ac) return false;
  if (ac.state === "suspended") {
    try {
      await ac.resume();
    } catch {
      return false;
    }
  }
  return playXcelSound(kind, { force: true });
}

/** For tests: forget the audio and the timing. */
export function resetXcelSoundsForTests(): void {
  ctx = null;
  primed = false;
  lastAny = Number.NEGATIVE_INFINITY;
  for (const key of Object.keys(lastOf) as XcelSound[]) delete lastOf[key];
}
