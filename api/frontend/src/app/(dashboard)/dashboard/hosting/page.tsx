"use client";

/**
 * Hosting: the setup steps until a machine passes its first check, then the
 * host panel (components/host-panel). The installer and every host notice
 * link here: ?host= opens that machine, ?session= follows an install session's
 * live log, ?issue= opens that problem. "Set up another machine" on the panel
 * brings the steps back (?setup=another) for another machine or more GPUs;
 * the page returns to the panel when that machine finishes its setup.
 */
import { Suspense, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useRemembered } from "@/lib/use-remembered";
import Link from "next/link";
import { usePathname, useRouter, useSearchParams } from "next/navigation";
import { ArrowLeft, Check, ChevronRight, Loader2, RefreshCw, Server, ShieldCheck, SlidersHorizontal } from "lucide-react";
import { useAuth } from "@/lib/auth";
import { useLocale } from "@/lib/locale";
import { fetchHosts, type Host } from "@/lib/api";
import { hostingEnabled, hostingProgress } from "@/lib/hosting";
import {
  HOST_STREAM_EVENT,
  changesPanel,
  fetchHelpIssues,
  fetchHostPanel,
  passedFirstCheck,
  readHostPush,
  readPanelParams,
  showPanel,
  type HostIssue,
  type HostPanel as HostPanelData,
} from "@/lib/host-panel";
import { StartHostingButton } from "@/components/hosting/start-hosting-button";
import { HostAvailability } from "@/components/hosting/host-availability";
import { HostPanel } from "@/components/host-panel/host-panel";
import { SetupSessionCard } from "@/components/host-panel/setup-session";
import { IssueCard } from "@/components/host-panel/issue-card";
import { Button } from "@/components/ui/button";
import { useEventStream } from "@/hooks/useEventStream";
import { AnimatePresence, motion, useReducedMotion } from "framer-motion";
import { cn } from "@/lib/utils";

const STEPS = [
  { key: "connect", icon: Server },
  { key: "verify", icon: ShieldCheck },
  { key: "availability", icon: SlidersHorizontal },
] as const;

export default function HostingPage() {
  return (
    <Suspense fallback={null}>
      <Hosting />
    </Suspense>
  );
}

function Hosting() {
  const { user } = useAuth();
  const { t, displayLocale } = useLocale();
  const enabled = hostingEnabled(user);
  const search = useSearchParams();
  const router = useRouter();
  const pathname = usePathname();
  const params = useMemo(() => readPanelParams(search), [search]);
  // Remembered for this tab: a return visit paints the last machines at once
  // and the load below refreshes them.
  const [hosts, setHosts] = useRemembered<Host[]>("hosting.hosts", []);
  const [loading, setLoading] = useRemembered("hosting.loading", true);
  const [panel, setPanel] = useRemembered<HostPanelData | null>("hosting.panel", null);
  const [panelError, setPanelError] = useState("");
  const [error, setError] = useState("");

  // While the panel shows, it polls the panel itself and hands each one back
  // (onLoaded), so this page's own poll waits until the steps are back.
  const panelShownRef = useRef(false);
  const load = useCallback(async () => {
    if (!enabled || !user) return;
    const [hostsResult, panelResult] = await Promise.allSettled([fetchHosts(), fetchHostPanel(displayLocale)]);
    if (hostsResult.status === "fulfilled") {
      setError("");
      // Operators see the platform fleet from /hosts; hosting setup is personal.
      const ids = new Set([user.user_id, user.customer_id, user.provider_id, user.email].filter(Boolean));
      setHosts(
        user.is_admin || user.role === "admin"
          ? hostsResult.value.hosts.filter((host) => [host.owner, host.owner_id, host.provider_id].some((owner) => owner && ids.has(owner)))
          : hostsResult.value.hosts,
      );
    } else {
      setError(hostsResult.reason instanceof Error ? hostsResult.reason.message : t("dash.hostpanel.load_failed"));
    }
    if (panelResult.status === "fulfilled") {
      setPanel(panelResult.value);
      setPanelError("");
    } else {
      setPanelError(panelResult.reason instanceof Error ? panelResult.reason.message : t("dash.hostpanel.load_failed"));
    }
    setLoading(false);
  }, [enabled, user, displayLocale, setHosts, setPanel, setLoading, t]);

  useEffect(() => {
    if (!enabled) return;
    void load();
    const timer = setInterval(() => {
      if (document.visibilityState === "visible" && !panelShownRef.current) void load();
    }, 30000);
    return () => clearInterval(timer);
  }, [enabled, load]);
  useEventStream({
    eventTypes: ["host_registered", "host_removed", "host_update", HOST_STREAM_EVENT],
    onEvent: (type, data) => {
      if (!enabled) return;
      if (type !== HOST_STREAM_EVENT) {
        void load();
        return;
      }
      // While the panel shows, it reads itself; the steps move on as soon as
      // a machine set up from them is checked.
      const push = readHostPush(data);
      if (push && changesPanel(push) && !panelShownRef.current) void load();
    },
  });

  const navigate = useCallback(
    (next: Record<string, string | null>) => {
      const query = new URLSearchParams(search.toString());
      for (const [key, value] of Object.entries(next)) {
        if (value === null) query.delete(key);
        else query.set(key, value);
      }
      const q = query.toString();
      router.replace(q ? `${pathname}?${q}` : pathname, { scroll: false });
    },
    [pathname, router, search],
  );

  const views = useMemo(() => panel?.hosts ?? [], [panel]);
  const panelShown = enabled && !loading && panel !== null && showPanel(views, params);
  useEffect(() => {
    panelShownRef.current = panelShown;
  }, [panelShown]);
  // Back to the steps: load the machines now rather than at the next poll.
  const setupAnother = useCallback(
    (next: Record<string, string | null>) => {
      navigate({ setup: "another", ...next });
      void load();
    },
    [navigate, load],
  );

  // Back to the panel when a machine set up from the steps passes its first
  // check (the steps' "first success").
  const passedAtStart = useRef<Set<string> | null>(null);
  useEffect(() => {
    if (panelShown || !panel) {
      passedAtStart.current = null;
      return;
    }
    const passed = views.filter(passedFirstCheck).map((v) => v.host_id);
    if (passedAtStart.current === null) {
      passedAtStart.current = new Set(passed);
      return;
    }
    const fresh = passed.find((id) => !passedAtStart.current?.has(id));
    if (fresh) navigate({ setup: null, host: fresh, session: null, issue: null });
  }, [panelShown, panel, views, navigate]);

  const onInstallFinished = useCallback(
    (hostId: string | null) => {
      void load();
      if (hostId) navigate({ setup: null, host: hostId });
    },
    [load, navigate],
  );

  const { machines, verified, step } = hostingProgress(hosts);
  const reduce = useReducedMotion();
  // The steps give way to the panel after the first machine passes (and come
  // back for another machine) with a short crossfade, not a jump.
  const swap = reduce
    ? { initial: false as const, animate: { opacity: 1 }, exit: { opacity: 0 } }
    : {
        initial: { opacity: 0, y: 14 },
        animate: { opacity: 1, y: 0, transition: { type: "spring" as const, stiffness: 300, damping: 30 } },
        exit: { opacity: 0, y: -8, transition: { duration: 0.15 } },
      };
  const update = (host: Host) =>
    setHosts((current) => current.map((existing) => (existing.host_id === host.host_id ? { ...existing, ...host } : existing)));

  return (
    <div className="mx-auto max-w-5xl space-y-7">
      <header className="space-y-3">
        <p className="text-xs font-semibold uppercase tracking-widest text-accent-cyan">{t("dash.hostpanel.kicker")}</p>
        <h1 className="text-3xl font-semibold tracking-tight">
          {!enabled ? t("dash.hostpanel.title_start") : panelShown ? t("dash.hostpanel.title_panel") : t("dash.hostpanel.title_setup")}
        </h1>
        <p className="max-w-2xl text-sm leading-relaxed text-text-secondary">
          {panelShown ? t("dash.hostpanel.subtitle_panel") : t("dash.hostpanel.subtitle_setup")}
        </p>
      </header>

      <AnimatePresence mode="wait" initial={false}>
      {panelShown ? (
        <motion.div key="panel" className="space-y-7" {...swap}>
          {params.session ? <SetupSessionCard sessionId={params.session} onFinished={onInstallFinished} /> : null}
          <LinkedIssue code={params.issue} panel={panel} onSetup={() => setupAnother({ issue: null })} />
          <HostPanel
            params={params}
            initial={panel}
            onLoaded={setPanel}
            onSetupAnother={() => setupAnother({ host: null, session: null, issue: null })}
            onSelectHost={(id) => navigate({ host: id, issue: null })}
          />
        </motion.div>
      ) : (
        <motion.div key="steps" className="space-y-7" {...swap}>
          {params.setup && views.some(passedFirstCheck) ? (
            <button
              type="button"
              onClick={() => navigate({ setup: null })}
              className="inline-flex items-center gap-2 text-sm font-medium text-accent-cyan"
            >
              <ArrowLeft className="h-4 w-4" aria-hidden />
              {t("dash.hostpanel.back_to_panel")}
            </button>
          ) : null}
          <ol aria-label={t("dash.hostpanel.steps_label")} className="grid gap-3 md:grid-cols-3">
            {STEPS.map(({ key, icon: Icon }, index) => {
              // Setting up another machine starts the steps again from the top.
              const at = params.setup ? 1 : step;
              const complete = enabled && !loading && !error && at > index + 1;
              const current = enabled && !loading && !error && at === index + 1;
              return (
                <li
                  key={key}
                  aria-current={current ? "step" : undefined}
                  className={cn("rounded-2xl border p-5", current ? "border-accent-cyan/40 bg-accent-cyan/5" : "border-border bg-surface")}
                >
                  <div className="mb-4 flex items-center gap-3">
                    <span
                      className={cn(
                        "flex h-9 w-9 items-center justify-center rounded-lg",
                        complete ? "bg-emerald/10 text-emerald" : "bg-accent-cyan/10 text-accent-cyan",
                      )}
                    >
                      {complete ? <Check className="h-5 w-5" aria-label={t("dash.hostpanel.step_complete")} /> : <Icon className="h-5 w-5" />}
                    </span>
                    <span className="text-xs text-text-muted">{t("dash.hostpanel.step_n", { n: index + 1 })}</span>
                  </div>
                  <h2 className="text-base font-semibold">{t(`dash.hostpanel.step_${key}`)}</h2>
                  <p className="mt-2 text-sm leading-relaxed text-text-secondary">{t(`dash.hostpanel.step_${key}_desc`)}</p>
                </li>
              );
            })}
          </ol>
          {!enabled ? (
            <StartHostingButton />
          ) : loading ? (
            <p role="status" className="flex items-center gap-2 text-sm text-text-secondary">
              <Loader2 className="h-4 w-4 animate-spin" /> {t("dash.hostpanel.loading_machines")}
            </p>
          ) : error ? (
            <div role="alert" className="space-y-3 rounded-xl border border-accent-red/30 p-5">
              <p className="text-sm text-accent-red">{error}</p>
              <Button onClick={load} variant="outline">
                {t("dash.hostpanel.retry")}
              </Button>
            </div>
          ) : (
            <>
              {panelError ? (
                <p role="alert" className="text-sm text-accent-gold">
                  {t("dash.hostpanel.panel_unavailable", { error: panelError })}
                </p>
              ) : null}
              <SetupSessionCard onFinished={onInstallFinished} />
              <div className="flex flex-wrap items-center justify-between gap-3">
                <Link href="/dashboard/hosts?setup=connect" className="inline-flex items-center gap-2 text-sm font-medium text-accent-cyan">
                  {t("dash.hostpanel.full_instructions")}
                  <ChevronRight className="h-4 w-4" />
                </Link>
                <Button variant="outline" size="sm" onClick={load}>
                  <RefreshCw className="h-4 w-4" /> {t("dash.hostpanel.refresh_status")}
                </Button>
              </div>
              {machines.length > 0 && verified.length === 0 && (
                <section className="space-y-4 rounded-2xl border border-border bg-surface p-5">
                  <h2 className="font-semibold">{t("dash.hostpanel.waiting_title")}</h2>
                  <p className="text-sm text-text-secondary">{t("dash.hostpanel.waiting_desc")}</p>
                  {machines.map((host) => (
                    <div key={host.host_id} className="space-y-1 border-t border-border pt-3">
                      <Link href={`/dashboard/hosting?host=${encodeURIComponent(host.host_id)}`} className="text-sm font-medium text-accent-cyan">
                        {host.hostname || host.host_id}
                      </Link>
                      <p className="text-sm text-text-secondary">
                        {host.gpu_model} · {host.status}
                      </p>
                      {host.admission_details?.rejection_reasons?.map((reason) => (
                        <p key={reason} className="text-sm text-accent-gold">
                          {reason}
                        </p>
                      ))}
                    </div>
                  ))}
                </section>
              )}
              {!params.setup &&
                verified.map((host) => (
                  <section key={host.host_id} className="space-y-4 rounded-2xl border border-border bg-surface p-5">
                    <div>
                      <Link href={`/dashboard/hosting?host=${encodeURIComponent(host.host_id)}`} className="font-semibold text-accent-cyan">
                        {host.hostname || host.host_id}
                      </Link>
                      <p className="mt-1 text-sm text-text-secondary">
                        {host.gpu_model} · {t("dash.hostpanel.machine_verified")}
                        {host.cost_per_hour ? <> · {t("dash.hostpanel.full_price", { price: host.cost_per_hour.toFixed(2) })}</> : null}
                      </p>
                    </div>
                    <HostAvailability host={host} onUpdated={update} />
                  </section>
                ))}
              {verified.length > 0 && !params.setup && (
                <p className="text-sm text-text-secondary">
                  {t("dash.hostpanel.rate_note")}{" "}
                  <Link href="/dashboard/earnings" className="text-accent-cyan underline">
                    {t("dash.hostpanel.payouts_link")}
                  </Link>
                </p>
              )}
            </>
          )}
        </motion.div>
      )}
      </AnimatePresence>
    </div>
  );
}

/**
 * A ?issue= link for a problem no machine on the panel carries (an installer
 * that stopped before the machine joined): the catalog's own card for it.
 */
function LinkedIssue({ code, panel, onSetup }: { code: string | null; panel: HostPanelData | null; onSetup: () => void }) {
  const { displayLocale } = useLocale();
  const [issue, setIssue] = useState<HostIssue | null>(null);
  const onMachine = Boolean(code && panel?.hosts.some((v) => v.issues.some((i) => i.code === code)));
  useEffect(() => {
    if (!code || onMachine) return;
    let cancelled = false;
    fetchHelpIssues(displayLocale)
      .then((res) => {
        if (!cancelled) setIssue(res.issues.find((i) => i.code === code) ?? null);
      })
      .catch(() => {
        /* the session log still shows what happened */
      });
    return () => {
      cancelled = true;
    };
  }, [code, onMachine, displayLocale]);
  if (!code || onMachine || !issue || issue.code !== code) return null;
  // Only the buttons this page can press without a machine.
  const handled = issue.action === "rerun_install" || issue.action === "contact_support";
  return (
    <IssueCard
      issue={issue}
      onAction={
        handled
          ? (i) => {
              if (i.action === "rerun_install") onSetup();
              else window.location.href = `mailto:${i.support_email}`;
            }
          : undefined
      }
    />
  );
}
