"use client";

/**
 * The host panel: every machine the account hosts, the one in view with its
 * health, fixes, shield and live log, the account's hosting figures and tips.
 * It is read again the moment one of the machines writes a line that changes
 * its state (announced on the dashboard's live connection), the moment an
 * action returns, and every 30 s while visible in case the connection dropped.
 */
import { useCallback, useEffect, useRef, useState } from "react";
import { toast } from "sonner";
import { Loader2, Plus, RefreshCw } from "lucide-react";
import { Button } from "@/components/ui/button";
import { useLocale } from "@/lib/locale";
import { ApiError, updateHostAvailability } from "@/lib/api";
import {
  changesPanel,
  dotClass,
  fetchHostPanel,
  issueAnchor,
  pickHost,
  requestAgentUpdate,
  requestHostCheck,
  type HostEvent,
  type HostIssue,
  type HostPanel as HostPanelData,
  type PanelParams,
} from "@/lib/host-panel";
import { cn } from "@/lib/utils";
import { AccountCard, TipsCard } from "./account-card";
import { MachinePanel, type PanelAction } from "./machine-panel";
import { ReportProblemDialog } from "./report-problem-dialog";
import { refreshHostSummary } from "./use-host-summary";
import { throttle, useHostPush } from "./use-host-push";

const REFRESH_MS = 30_000;
/**
 * Each saved batch of lines is one announcement, but a result and its notice
 * are saved apart, a few milliseconds from each other: they are read as one,
 * and a push that lands inside the window is read when the window ends.
 */
const PUSH_THROTTLE_MS = 600;

export function HostPanel({
  params,
  initial,
  onSetupAnother,
  onSelectHost,
  onLoaded,
}: {
  params: PanelParams;
  /** The panel the page already loaded to decide what to show. */
  initial?: HostPanelData | null;
  onSetupAnother: () => void;
  onSelectHost?: (hostId: string) => void;
  /** Each fresh panel, so the page that holds the steps need not poll it too. */
  onLoaded?: (panel: HostPanelData) => void;
}) {
  const { t, displayLocale } = useLocale();
  const [panel, setPanel] = useState<HostPanelData | null>(initial ?? null);
  const [error, setError] = useState("");
  const [selected, setSelected] = useState<string | null>(null);
  const [busy, setBusy] = useState<PanelAction | null>(null);
  const [report, setReport] = useState<{ issue: HostIssue | null } | null>(null);
  const scrolled = useRef(false);
  const onLoadedRef = useRef(onLoaded);
  useEffect(() => {
    onLoadedRef.current = onLoaded;
  }, [onLoaded]);
  // The page has just loaded the panel it hands over; the first poll waits.
  const skipFirstLoad = useRef(Boolean(initial));

  const load = useCallback(async () => {
    try {
      const next = await fetchHostPanel(displayLocale);
      setPanel(next);
      setError("");
      onLoadedRef.current?.(next);
    } catch (err) {
      setError(err instanceof Error ? err.message : t("dash.hostpanel.load_failed"));
    }
  }, [displayLocale, t]);

  useEffect(() => {
    if (!skipFirstLoad.current) void load();
    skipFirstLoad.current = false;
    const timer = setInterval(() => {
      if (document.visibilityState === "visible") void load();
    }, REFRESH_MS);
    return () => clearInterval(timer);
  }, [load]);

  const loadSoon = useRef<ReturnType<typeof throttle> | null>(null);
  useEffect(() => {
    const t = throttle(() => void load(), PUSH_THROTTLE_MS);
    loadSoon.current = t;
    return () => t.cancel();
  }, [load]);
  const hostIds = useRef<Set<string>>(new Set());
  useEffect(() => {
    hostIds.current = new Set((panel?.hosts ?? []).map((v) => v.host_id));
  }, [panel]);
  useHostPush((push) => {
    if (push.host_id && hostIds.current.has(push.host_id) && changesPanel(push)) loadSoon.current?.call();
  });

  const views = panel?.hosts ?? [];
  const hostId = pickHost(views, params, selected);
  const view = views.find((v) => v.host_id === hostId) ?? null;

  // A ?issue= link scrolls to that problem once the machine is on screen.
  useEffect(() => {
    if (scrolled.current || !params.issue || !view) return;
    const el = document.getElementById(issueAnchor(params.issue));
    if (el) {
      scrolled.current = true;
      el.scrollIntoView({ behavior: "smooth", block: "center" });
    }
  }, [params.issue, view]);

  const select = (id: string) => {
    setSelected(id);
    onSelectHost?.(id);
  };

  const done = async (message?: string) => {
    if (message) toast.success(message);
    await Promise.all([load(), refreshHostSummary()]);
  };

  const fail = (err: unknown) => {
    const message =
      err instanceof ApiError && err.status === 409
        ? err.message
        : err instanceof Error
          ? err.message
          : t("dash.hostpanel.action_failed");
    toast.error(message);
  };

  const act = async (action: PanelAction, issue?: HostIssue | null) => {
    if (!view) return;
    if (action === "report") {
      setReport({ issue: issue ?? view.issues.find((i) => i.severity === "blocking") ?? null });
      return;
    }
    if (action === "setup") {
      onSetupAnother();
      return;
    }
    if (action === "copy_restart") {
      const command = issue?.commands.find((c) => c.includes("restart")) ?? issue?.commands[0];
      if (!command) return;
      try {
        await navigator.clipboard.writeText(command);
        toast.success(t("dash.hostpanel.command_copied"));
      } catch {
        toast.message(command);
      }
      return;
    }
    setBusy(action);
    try {
      if (action === "check") {
        const res = await requestHostCheck(view.host_id);
        await done(res.message || t("dash.hostpanel.check_queued"));
      } else if (action === "update") {
        const res = await requestAgentUpdate(view.host_id);
        await done(res.message || t("dash.hostpanel.update_queued", { version: res.version }));
      } else if (action === "pause" || action === "resume") {
        if (view.version == null) throw new Error(t("dash.hostpanel.action_failed"));
        await updateHostAvailability(view.host_id, action === "resume", view.version);
        await done(action === "resume" ? t("dash.hostpanel.resumed") : t("dash.hostpanel.paused"));
      }
    } catch (err) {
      fail(err);
      // A stale version or a state that moved on: read the machine again.
      void load();
    } finally {
      setBusy(null);
    }
  };

  // Without the live connection, the log's own reads are what tell the panel.
  const onLogEvents = useCallback((events: HostEvent[]) => {
    if (events.some((e) => changesPanel(e))) {
      loadSoon.current?.call();
      void refreshHostSummary();
    }
  }, []);

  if (!panel) {
    return error ? (
      <div role="alert" className="space-y-3 rounded-xl border border-accent-red/30 p-5">
        <p className="text-sm text-accent-red">{error}</p>
        <Button onClick={() => void load()} variant="outline">
          {t("dash.hostpanel.retry")}
        </Button>
      </div>
    ) : (
      <p role="status" className="flex items-center gap-2 text-sm text-text-secondary">
        <Loader2 className="h-4 w-4 animate-spin" aria-hidden /> {t("dash.hostpanel.loading")}
      </p>
    );
  }

  return (
    <div className="space-y-6" data-testid="host-panel">
      <div className="flex flex-wrap items-center justify-between gap-3">
        {views.length > 1 ? (
          <nav aria-label={t("dash.hostpanel.machines")} className="flex flex-wrap gap-2">
            {views.map((v) => (
              <button
                key={v.host_id}
                type="button"
                onClick={() => select(v.host_id)}
                aria-current={v.host_id === hostId ? "true" : undefined}
                className={cn(
                  "inline-flex items-center gap-2 rounded-xl border px-3 py-1.5 text-sm transition-colors",
                  v.host_id === hostId ? "border-accent-cyan/40 bg-accent-cyan/10 text-accent-cyan" : "border-border text-text-secondary hover:bg-surface-hover",
                )}
              >
                <span className={cn("h-2 w-2 rounded-full", dotClass(v.readiness.dot))} aria-hidden />
                {v.name}
                <span className="sr-only">{v.readiness.label}</span>
              </button>
            ))}
          </nav>
        ) : (
          <span />
        )}
        <div className="flex flex-wrap items-center gap-2">
          <Button variant="outline" size="sm" onClick={() => void load()}>
            <RefreshCw className="h-4 w-4" aria-hidden />
            {t("dash.hostpanel.refresh")}
          </Button>
          <Button size="sm" onClick={onSetupAnother}>
            <Plus className="h-4 w-4" aria-hidden />
            {t("dash.hostpanel.setup_another")}
          </Button>
        </div>
      </div>

      {error ? (
        <p role="alert" className="text-sm text-accent-gold">
          {t("dash.hostpanel.stale", { error })}
        </p>
      ) : null}

      {view ? (
        <MachinePanel key={view.host_id} view={view} busy={busy} onAction={act} focusIssue={params.issue} onLogEvents={onLogEvents} />
      ) : (
        <p className="text-sm text-text-secondary">{t("dash.hostpanel.no_machines")}</p>
      )}

      <AccountCard account={panel.account} />
      <TipsCard tips={panel.tips} />
      <p className="text-xs text-text-muted">
        {t("dash.hostpanel.help_footer_a")}{" "}
        <a href={panel.faq_url || "/faq"} className="text-accent-cyan hover:underline">
          {t("dash.hostpanel.help_footer_faq")}
        </a>{" "}
        {t("dash.hostpanel.help_footer_b")}{" "}
        <a href={`mailto:${panel.support_email}`} className="text-accent-cyan hover:underline">
          {panel.support_email}
        </a>
      </p>

      {view && report ? (
        <ReportProblemDialog open onClose={() => setReport(null)} hostId={view.host_id} hostName={view.name} issue={report.issue} />
      ) : null}
    </div>
  );
}
