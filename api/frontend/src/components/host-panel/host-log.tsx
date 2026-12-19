"use client";

/**
 * A machine's live log, or an install session's: what the worker checked and
 * measured, what the platform decided, what the installer is doing and what
 * the owner asked for. New lines arrive every 3 s while the tab is visible
 * (15 s when it is not). A line that is a problem carries its fix inline, the
 * same words as the issue card.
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

const VISIBLE_MS = 3_000;
const HIDDEN_MS = 15_000;
const KEEP = 500;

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
  className,
  title,
}: {
  target: Target;
  /** An install session's state as it changes (the page moves on when it finishes). */
  onSession?: (session: SetupSession) => void;
  /** New lines arrived (the panel refreshes the machine when a check ends). */
  onNewEvents?: (events: HostEvent[]) => void;
  className?: string;
  title?: string;
}) {
  const { t, displayLocale } = useLocale();
  const [events, setEvents] = useState<HostEvent[]>([]);
  const [loaded, setLoaded] = useState(false);
  const [failed, setFailed] = useState(false);
  const lastId = useRef(0);
  const box = useRef<HTMLDivElement>(null);
  const stick = useRef(true);
  const onSessionRef = useRef(onSession);
  const onNewRef = useRef(onNewEvents);
  useEffect(() => {
    onSessionRef.current = onSession;
    onNewRef.current = onNewEvents;
  });
  const key = target.hostId ? `h:${target.hostId}` : `s:${target.sessionId}`;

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
        if (after) onNewRef.current?.(incoming);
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
    setLoaded(false);
    let stopped = false;
    let timer: ReturnType<typeof setTimeout> | null = null;
    const loop = async () => {
      await poll();
      if (stopped) return;
      timer = setTimeout(
        loop,
        document.visibilityState === "visible" ? VISIBLE_MS : HIDDEN_MS,
      );
    };
    void loop();
    const wake = () => {
      if (document.visibilityState !== "visible" || stopped) return;
      if (timer) clearTimeout(timer);
      void loop();
    };
    document.addEventListener("visibilitychange", wake);
    return () => {
      stopped = true;
      if (timer) clearTimeout(timer);
      document.removeEventListener("visibilitychange", wake);
    };
  }, [poll]);

  useEffect(() => {
    const el = box.current;
    if (el && stick.current) el.scrollTop = el.scrollHeight;
  }, [events]);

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
              failed ? "bg-accent-gold" : "bg-emerald animate-pulse",
            )}
            aria-hidden
          />
          {failed
            ? t("dash.hostpanel.log_reconnecting")
            : t("dash.hostpanel.log_live")}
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
          events.map((event) => <LogLine key={event.event_id} event={event} />)
        )}
      </div>
    </section>
  );
}

// The time and source columns, shared by a line and its fix so the fix lines up under the message.
const LOG_TIME_COL = "w-[4.25rem] shrink-0";
const LOG_SOURCE_COL = "w-[4.5rem] shrink-0";

function LogLine({ event }: { event: HostEvent }) {
  const { t } = useLocale();
  const [open, setOpen] = useState(false);
  const issue = event.issue;
  return (
    <div
      className={cn(
        "rounded px-2 py-0.5",
        event.level === "error" ? "bg-accent-red/[0.06]" : undefined,
      )}
      data-level={event.level}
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
              className="inline-flex items-center gap-1 text-accent-red hover:underline"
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
