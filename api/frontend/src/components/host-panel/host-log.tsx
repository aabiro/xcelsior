"use client";

/**
 * A machine's live log, or an install session's: what the worker checked and
 * measured, what the platform decided, what the installer is doing and what
 * the owner asked for. New lines are read the moment the server announces
 * them on the dashboard's live connection; without that connection the log
 * reads every 3 s while the tab is visible (15 s when it is not). A line that
 * is a problem carries its fix inline, the same words as the issue card.
 */
import { useCallback, useEffect, useRef, useState } from "react";
import {
  ChevronDown,
  ChevronRight,
  CircleAlert,
  Loader2,
  TerminalSquare,
} from "lucide-react";
import { useLocale } from "@/lib/locale";
import {
  fetchHostEvents,
  fetchSetupSession,
  type HostEvent,
  type SetupSession,
} from "@/lib/host-panel";
import { cn } from "@/lib/utils";
import { useHostPush } from "./use-host-push";
import "./host-motion.css";

/** How often the log reads new lines without the live connection. */
const VISIBLE_MS = 3_000;
const HIDDEN_MS = 15_000;
/** With it, a slow read in case an announcement was missed. */
const LIVE_VISIBLE_MS = 20_000;
const LIVE_HIDDEN_MS = 60_000;
const KEEP = 500;

export function pollDelay(visible: boolean, live: boolean): number {
  if (live) return visible ? LIVE_VISIBLE_MS : LIVE_HIDDEN_MS;
  return visible ? VISIBLE_MS : HIDDEN_MS;
}

export function logLineTime(at: number): string {
  // A log keeps one fixed-width clock in both languages (fr-CA would write
  // "15 h 53 min 13 s"), so the lines stay in columns.
  const d = new Date(at * 1000);
  return [d.getHours(), d.getMinutes(), d.getSeconds()]
    .map((n) => String(n).padStart(2, "0"))
    .join(":");
}

/** Merge new lines after the ones already shown, by event id, keeping the newest. */
export function mergeEvents(
  current: HostEvent[],
  incoming: HostEvent[],
): HostEvent[] {
  if (!incoming.length) return current;
  const seen = new Set(current.map((e) => e.event_id));
  const merged = current.concat(incoming.filter((e) => !seen.has(e.event_id)));
  merged.sort((a, b) => a.event_id - b.event_id);
  return merged.length > KEEP ? merged.slice(merged.length - KEEP) : merged;
}

type Target =
  | { hostId: string; sessionId?: never }
  | { sessionId: string; hostId?: never };

export function HostLog({
  target,
  onSession,
  onNewEvents,
  onEvents,
  className,
  title,
}: {
  target: Target;
  /** An install session's state as it changes (the page moves on when it finishes). */
  onSession?: (session: SetupSession) => void;
  /** New lines arrived (the panel refreshes the machine when a check ends). */
  onNewEvents?: (events: HostEvent[]) => void;
  /** Every line shown, each time it changes (the check's progress reads them). */
  onEvents?: (events: HostEvent[]) => void;
  className?: string;
  title?: string;
}) {
  const { t, displayLocale } = useLocale();
  const [events, setEvents] = useState<HostEvent[]>([]);
  const [loaded, setLoaded] = useState(false);
  const [failed, setFailed] = useState(false);
  // Lines that arrived after the first read, drawn arriving.
  const [fresh, setFresh] = useState<ReadonlySet<number>>(() => new Set());
  const lastId = useRef(0);
  const wake = useRef<() => void>(() => {});
  const live = useRef(false);
  const box = useRef<HTMLDivElement>(null);
  const stick = useRef(true);
  const onSessionRef = useRef(onSession);
  const onNewRef = useRef(onNewEvents);
  const onEventsRef = useRef(onEvents);
  useEffect(() => {
    onSessionRef.current = onSession;
    onNewRef.current = onNewEvents;
    onEventsRef.current = onEvents;
  });
  const key = target.hostId ? `h:${target.hostId}` : `s:${target.sessionId}`;
  const { status } = useHostPush((push) => {
    const mine = target.hostId ? push.host_id === target.hostId : push.session_id === target.sessionId;
    if (mine && push.event_id > lastId.current) wake.current();
  });
  useEffect(() => {
    live.current = status === "connected";
  }, [status]);

  const poll = useCallback(async () => {
    try {
      const after = lastId.current || undefined;
      let incoming: HostEvent[];
      let last: number;
      if (target.hostId) {
        const res = await fetchHostEvents(target.hostId, {
          after,
          lang: displayLocale,
        });
        incoming = res.events;
        last = res.last_id;
      } else {
        const res = await fetchSetupSession(target.sessionId as string, {
          after,
          lang: displayLocale,
        });
        incoming = res.events;
        last = res.last_id;
        onSessionRef.current?.(res.session);
      }
      if (last > lastId.current) lastId.current = last;
      if (incoming.length) {
        setEvents((current) => mergeEvents(current, incoming));
        if (after) {
          setFresh(new Set(incoming.map((e) => e.event_id)));
          onNewRef.current?.(incoming);
        }
      }
      setFailed(false);
    } catch {
      setFailed(true);
    } finally {
      setLoaded(true);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key, displayLocale]);

  useEffect(() => {
    lastId.current = 0;
    setEvents([]);
    setFresh(new Set());
    setLoaded(false);
    let stopped = false;
    let running = false;
    let again = false;
    let timer: ReturnType<typeof setTimeout> | null = null;
    // One read at a time; a wake during a read reads once more after it.
    const run = async () => {
      if (timer) clearTimeout(timer);
      timer = null;
      if (running) {
        again = true;
        return;
      }
      running = true;
      try {
        await poll();
      } finally {
        running = false;
      }
      if (stopped) return;
      if (again) {
        again = false;
        void run();
        return;
      }
      timer = setTimeout(run, pollDelay(document.visibilityState === "visible", live.current));
    };
    wake.current = () => {
      if (!stopped) void run();
    };
    void run();
    const onVisible = () => {
      if (document.visibilityState === "visible") wake.current();
    };
    document.addEventListener("visibilitychange", onVisible);
    return () => {
      stopped = true;
      wake.current = () => {};
      if (timer) clearTimeout(timer);
      document.removeEventListener("visibilitychange", onVisible);
    };
  }, [poll]);

  useEffect(() => {
    const el = box.current;
    if (el && stick.current) {
      // New lines glide into view; the first read jumps to the end.
      if (typeof el.scrollTo === "function") el.scrollTo({ top: el.scrollHeight, behavior: fresh.size ? "smooth" : "auto" });
      else el.scrollTop = el.scrollHeight;
    }
    onEventsRef.current?.(events);
  }, [events, fresh]);

  return (
    <section
      className={cn("rounded-2xl border border-border bg-surface", className)}
      aria-label={title || t("dash.hostpanel.log_title")}
    >
      <div className="flex items-center justify-between gap-3 border-b border-border px-4 py-2.5">
        <h3 className="flex items-center gap-2 text-sm font-semibold">
          <TerminalSquare className="h-4 w-4 text-accent-cyan" aria-hidden />
          {title || t("dash.hostpanel.log_title")}
        </h3>
        <span className="flex items-center gap-1.5 text-[11px] text-text-muted">
          <span
            className={cn(
              "h-1.5 w-1.5 rounded-full",
              failed ? "bg-accent-gold" : "bg-emerald animate-pulse motion-reduce:animate-none",
            )}
            aria-hidden
          />
          {failed
            ? t("dash.hostpanel.log_reconnecting")
            : status === "connected"
              ? t("dash.hostpanel.log_live")
              : t("dash.hostpanel.log_polling")}
        </span>
      </div>
      <div
        ref={box}
        onScroll={(e) => {
          const el = e.currentTarget;
          stick.current = el.scrollHeight - el.scrollTop - el.clientHeight < 24;
        }}
        className="max-h-80 overflow-y-auto px-2 py-2 font-mono text-[12px] leading-relaxed"
        role="log"
        aria-live="polite"
        data-testid="host-log"
      >
        {!loaded ? (
          <p className="flex items-center gap-2 px-2 py-2 text-text-muted">
            <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden />{" "}
            {t("dash.hostpanel.log_loading")}
          </p>
        ) : events.length === 0 ? (
          <p className="px-2 py-2 text-text-muted">
            {t("dash.hostpanel.log_empty")}
          </p>
        ) : (
          events.map((event) => <LogLine key={event.event_id} event={event} fresh={fresh.has(event.event_id)} />)
        )}
      </div>
    </section>
  );
}

// The time and source columns, shared by a line and its fix so the fix lines up under the message.
const LOG_TIME_COL = "w-[4.25rem] shrink-0";
const LOG_SOURCE_COL = "w-[4.5rem] shrink-0";

function LogLine({ event, fresh = false }: { event: HostEvent; fresh?: boolean }) {
  const { t } = useLocale();
  const [open, setOpen] = useState(false);
  // "We let you know" follows the line that named the problem; it does not repeat it.
  const issue = event.kind === "notice.sent" ? null : event.issue;
  const tone =
    issue?.severity === "blocking"
      ? "text-accent-red"
      : issue?.severity === "warning"
        ? "text-accent-gold"
        : "text-accent-cyan";
  return (
    <div
      className={cn(
        "rounded px-2 py-0.5",
        event.level === "error" ? "bg-accent-red/[0.06]" : undefined,
        fresh && "hpx-log-new",
        fresh && event.level !== "info" && "hpx-log-new-warn",
      )}
      data-level={event.level}
      data-fresh={fresh ? "true" : undefined}
    >
      <div className="flex gap-2">
        <time
          className={cn(LOG_TIME_COL, "text-text-muted")}
          dateTime={new Date(event.at * 1000).toISOString()}
        >
          {logLineTime(event.at)}
        </time>
        <span className={cn(LOG_SOURCE_COL, "truncate text-text-muted")}>
          {t(`dash.hostpanel.source_${event.source}`)}
        </span>
        <span
          className={cn(
            "min-w-0 flex-1 break-words",
            event.level === "error"
              ? "text-accent-red"
              : event.level === "warn"
                ? "text-accent-gold"
                : "text-text-primary",
          )}
        >
          {event.message}
        </span>
      </div>
      {issue ? (
        <div className="mt-0.5 flex gap-2">
          <span className={LOG_TIME_COL} aria-hidden />
          <span className={LOG_SOURCE_COL} aria-hidden />
          <div className="min-w-0 flex-1">
            <button
              type="button"
              onClick={() => setOpen((v) => !v)}
              className={cn("inline-flex items-center gap-1 hover:underline", tone)}
              aria-expanded={open}
            >
              <CircleAlert className="h-3 w-3" aria-hidden />
              {issue.title}
              {open ? (
                <ChevronDown className="h-3 w-3" aria-hidden />
              ) : (
                <ChevronRight className="h-3 w-3" aria-hidden />
              )}
            </button>
            {open ? (
              <div className="mt-1 space-y-1 font-sans text-[12px] text-text-secondary">
                <p>{issue.plain}</p>
                {issue.facts && issue.facts.length > 0 ? (
                  <dl className="grid grid-cols-[auto_minmax(0,1fr)] gap-x-3">
                    {issue.facts.map((fact) => (
                      <div key={fact.key} className="contents">
                        <dt className="text-text-muted">{fact.label}</dt>
                        <dd className="break-words font-mono text-[11px] text-text-primary">
                          {fact.value}
                        </dd>
                      </div>
                    ))}
                  </dl>
                ) : null}
                {issue.steps.length ? (
                  <ol className="list-decimal pl-5">
                    {issue.steps.map((step, n) => (
                      <li key={n}>{step}</li>
                    ))}
                  </ol>
                ) : null}
                {issue.commands.map((command) => (
                  <code
                    key={command}
                    className="block rounded bg-navy/60 px-2 py-1 font-mono text-[11px] text-text-primary"
                  >
                    $ {command}
                  </code>
                ))}
              </div>
            ) : (
              <span className="ml-2 font-sans text-text-muted">
                {issue.steps[0] ?? ""}
              </span>
            )}
          </div>
        </div>
      ) : null}
    </div>
  );
}
