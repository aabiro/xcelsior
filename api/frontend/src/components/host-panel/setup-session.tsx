"use client";

/**
 * Setting up a machine with the page watching. "Start" creates an install
 * session; the command it gives carries a token that lets the installer post
 * its steps here (only that, and only for a day). The page then follows the
 * installer line by line, and moves on when it finishes.
 *
 * A fresh install cannot start from a browser: the command runs on the GPU
 * machine. A session opened from a link (?session=) is followed the same way,
 * without the command, which is shown only once, when it is created.
 */
import { useCallback, useRef, useState } from "react";
import { CheckCircle2, CircleAlert, Loader2, Play, TerminalSquare } from "lucide-react";
import { Button } from "@/components/ui/button";
import { CodeBlock } from "@/components/ui/code-block";
import { useLocale } from "@/lib/locale";
import { createSetupSession, type NewSetupSession, type SetupSession } from "@/lib/host-panel";
import { HostLog } from "./host-log";
import { cn } from "@/lib/utils";

export function SetupSessionCard({
  sessionId: linkedSession,
  onFinished,
  className,
}: {
  /** A session to follow, from a link the installer printed. */
  sessionId?: string | null;
  /** The installer finished on this machine. */
  onFinished?: (hostId: string | null) => void;
  className?: string;
}) {
  const { t, displayLocale } = useLocale();
  const [created, setCreated] = useState<NewSetupSession | null>(null);
  const [session, setSession] = useState<SetupSession | null>(null);
  const [starting, setStarting] = useState(false);
  const [error, setError] = useState("");
  const followed = created?.session_id ?? linkedSession ?? null;

  const start = async () => {
    setStarting(true);
    setError("");
    try {
      setCreated(await createSetupSession());
      setSession(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : t("dash.hostpanel.setup_failed"));
    } finally {
      setStarting(false);
    }
  };

  const finished = useRef<string | null>(null);
  const onSession = useCallback(
    (next: SetupSession) => {
      setSession(next);
      if (next.state === "finished" && finished.current !== next.session_id) {
        finished.current = next.session_id;
        onFinished?.(next.host_id);
      }
    },
    [onFinished],
  );

  const state = session?.state ?? (followed ? "waiting" : null);
  const expires = created?.expires_at ?? session?.expires_at ?? null;

  return (
    <section className={cn("space-y-4 rounded-2xl border border-border bg-surface p-5", className)} data-testid="setup-session">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="space-y-1">
          <h2 className="flex items-center gap-2 font-semibold">
            <TerminalSquare className="h-4 w-4 text-accent-cyan" aria-hidden />
            {t("dash.hostpanel.setup_title")}
          </h2>
          <p className="max-w-2xl text-sm text-text-secondary">{t("dash.hostpanel.setup_desc")}</p>
        </div>
        {!followed || created ? (
          <Button onClick={start} disabled={starting} variant={created ? "outline" : "default"}>
            {starting ? <Loader2 className="h-4 w-4 animate-spin" aria-hidden /> : <Play className="h-4 w-4" aria-hidden />}
            {created ? t("dash.hostpanel.setup_new_command") : t("dash.hostpanel.setup_start")}
          </Button>
        ) : null}
      </div>
      {error ? (
        <p role="alert" className="text-sm text-accent-red">
          {error}
        </p>
      ) : null}
      {created ? (
        <div className="space-y-2">
          <p className="text-sm font-medium">{t("dash.hostpanel.setup_run")}</p>
          <CodeBlock filename="terminal" code={created.command} language="shell" />
          <p className="text-xs text-text-muted">
            {t("dash.hostpanel.setup_token_note", {
              time: expires ? new Date(expires * 1000).toLocaleString(displayLocale === "fr" ? "fr-CA" : "en-CA", { dateStyle: "medium", timeStyle: "short" }) : "",
            })}
          </p>
        </div>
      ) : null}
      {followed ? (
        <>
          <p className="flex items-center gap-2 text-sm" role="status" data-state={state}>
            {state === "finished" ? (
              <CheckCircle2 className="h-4 w-4 text-emerald" aria-hidden />
            ) : state === "failed" ? (
              <CircleAlert className="h-4 w-4 text-accent-red" aria-hidden />
            ) : (
              <Loader2 className="h-4 w-4 animate-spin text-accent-cyan" aria-hidden />
            )}
            <span className={state === "failed" ? "text-accent-red" : "text-text-secondary"}>
              {t(`dash.hostpanel.setup_state_${state ?? "waiting"}`)}
            </span>
          </p>
          <HostLog target={{ sessionId: followed }} onSession={onSession} title={t("dash.hostpanel.setup_log_title")} />
        </>
      ) : null}
    </section>
  );
}
