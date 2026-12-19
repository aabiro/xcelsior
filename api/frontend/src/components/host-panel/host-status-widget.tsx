"use client";

/**
 * The sidebar's glance at the machines, just below Rent/Host: how many GPUs
 * are online and a dot, green when everything can take work, red on a
 * problem. No words; the tooltip names the problem. A click opens the panel
 * on the machine that needs attention.
 */
import Link from "next/link";
import { Cpu } from "lucide-react";
import { useAuth } from "@/lib/auth";
import { useLocale } from "@/lib/locale";
import { hostingEnabled } from "@/lib/hosting";
import { dotClass, type HostSummary } from "@/lib/host-panel";
import { cn } from "@/lib/utils";
import { useHostSummary } from "./use-host-summary";

type Translate = (key: string, vars?: Record<string, string | number>) => string;

/** The widget's tooltip and accessible name. */
export function widgetLabel(summary: HostSummary, t: Translate): string {
  const online = t("dash.hostpanel.widget_online", { n: summary.gpus_online, total: summary.gpus });
  if (summary.worst && summary.dot === "red") return `${online} · ${summary.worst.name}: ${summary.worst.short}`;
  if (summary.worst) return `${online} · ${summary.worst.short}`;
  return online;
}

export function widgetHref(summary: HostSummary): string {
  return summary.worst ? `/dashboard/hosting?host=${encodeURIComponent(summary.worst.host_id)}` : "/dashboard/hosting";
}

export function HostStatusWidget({ collapsed = false }: { collapsed?: boolean }) {
  const { user } = useAuth();
  const { t, displayLocale } = useLocale();
  const enabled = hostingEnabled(user);
  const { summary } = useHostSummary({ enabled, locale: displayLocale });
  if (!enabled || !summary || summary.machines <= 0) return null;
  const label = widgetLabel(summary, t);
  return (
    <Link
      href={widgetHref(summary)}
      title={label}
      aria-label={label}
      data-testid="host-status-widget"
      data-dot={summary.dot}
      className={cn(
        "mx-3 -mt-1 mb-2 flex shrink-0 items-center justify-center gap-2 rounded-xl border border-border bg-navy/30 px-3 py-1.5 text-sm font-semibold tabular-nums transition-colors hover:bg-surface-hover",
        collapsed && "flex-col gap-1 px-1",
        summary.dot === "red" && "border-accent-red/40",
      )}
    >
      <Cpu className="h-4 w-4 shrink-0 text-text-muted" aria-hidden />
      <span aria-hidden>{summary.gpus_online}</span>
      <span className="relative flex h-2.5 w-2.5 shrink-0" aria-hidden>
        {summary.dot === "red" ? (
          <span className="absolute inline-flex h-full w-full animate-ping rounded-full bg-accent-red opacity-60 motion-reduce:animate-none" />
        ) : null}
        <span className={cn("relative inline-flex h-2.5 w-2.5 rounded-full", dotClass(summary.dot))} />
      </span>
    </Link>
  );
}
