"use client";

/**
 * One problem, the way every surface shows it: what happened and why (the
 * server's plain words), whose move it is, the steps and commands to fix it,
 * and the one button that starts again. A problem the site can fix also
 * offers Xcel AI, which opens only on the click.
 */
import {
  ArrowDown,
  CircleAlert,
  Clock,
  ExternalLink,
  Info,
  Loader2,
  ServerCog,
  Sparkles,
  TriangleAlert,
  UserRound,
  Wifi,
  Wrench,
  LifeBuoy,
  type LucideIcon,
} from "lucide-react";
import { CodeBlock } from "@/components/ui/code-block";
import { Button } from "@/components/ui/button";
import { useLocale } from "@/lib/locale";
import { openAiWithPrompt } from "@/lib/ai-prefill";
import { issueClass, type HostIssue, type IssueClass } from "@/lib/host-panel";
import { cn } from "@/lib/utils";

const CLASS_ICON: Record<IssueClass, LucideIcon> = {
  retry: Clock,
  internet: Wifi,
  machine: Wrench,
  here: ServerCog,
  renter: UserRound,
  us: LifeBuoy,
};

export function IssueClassChip({ issue }: { issue: HostIssue }) {
  const { t } = useLocale();
  const cls = issueClass(issue);
  const Icon = CLASS_ICON[cls];
  return (
    <span
      className={cn(
        "inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-[11px] font-semibold uppercase tracking-wider",
        cls === "renter" || cls === "retry"
          ? "border-accent-cyan/30 bg-accent-cyan/10 text-accent-cyan"
          : cls === "us"
            ? "border-accent-violet/30 bg-accent-violet/10 text-accent-violet"
            : "border-accent-red/30 bg-accent-red/10 text-accent-red",
      )}
      title={issue.who_label}
      data-class={cls}
    >
      <Icon className="h-3 w-3" aria-hidden />
      {t(`dash.hostpanel.class_${cls}`)}
    </span>
  );
}

export function IssueCard({
  issue,
  hostName,
  onAction,
  busy = false,
  actionDisabledReason,
  compact = false,
  onShowFix,
  id,
}: {
  issue: HostIssue;
  hostName?: string;
  onAction?: (issue: HostIssue) => void;
  busy?: boolean;
  /** Words saying why the action cannot run now; the button is then disabled. */
  actionDisabledReason?: string;
  /** Short: the title, the figures and the button; the full fix is elsewhere on the page. */
  compact?: boolean;
  /** With `compact`: brings the full fix into view. */
  onShowFix?: () => void;
  id?: string;
}) {
  const { t } = useLocale();
  const blocking = issue.severity === "blocking";
  const warning = issue.severity === "warning";
  const Icon = blocking ? CircleAlert : warning ? TriangleAlert : Info;
  const hasAction = issue.action !== "none" && Boolean(issue.action_label) && Boolean(onAction);
  const askAi = issue.fix_on === "site" || issue.who === "us";
  return (
    <div
      id={id}
      role={blocking ? "alert" : undefined}
      data-issue={issue.code}
      data-severity={issue.severity}
      className={cn(
        "scroll-mt-24 rounded-2xl border p-4",
        blocking
          ? "border-accent-red/40 bg-accent-red/[0.06]"
          : warning
            ? "border-accent-gold/40 bg-accent-gold/[0.06]"
            : "border-border bg-surface",
      )}
    >
      <div className="flex items-start gap-3">
        <span
          className={cn(
            "mt-0.5 flex h-8 w-8 shrink-0 items-center justify-center rounded-full",
            blocking ? "bg-accent-red/15 text-accent-red" : warning ? "bg-accent-gold/15 text-accent-gold" : "bg-accent-cyan/10 text-accent-cyan",
          )}
        >
          <Icon className="h-4.5 w-4.5" aria-hidden />
        </span>
        <div className="min-w-0 flex-1 space-y-2">
          <div className="flex flex-wrap items-center gap-2">
            <h3 className={cn("text-sm font-semibold", blocking ? "text-accent-red" : "text-text-primary")}>{issue.title}</h3>
            <IssueClassChip issue={issue} />
          </div>
          {compact && onShowFix ? null : <p className="text-sm leading-relaxed text-text-secondary">{issue.plain}</p>}
          {issue.facts && issue.facts.length > 0 ? (
            <dl className="grid grid-cols-[auto_minmax(0,1fr)] gap-x-3 gap-y-1 text-sm" data-testid="issue-facts">
              {issue.facts.map((fact) => (
                <div key={fact.key} className="contents">
                  <dt className="text-text-muted">{fact.label}</dt>
                  <dd className={cn("break-words font-mono text-[13px]", fact.key === "measured" && blocking ? "text-accent-red" : "text-text-primary")}>{fact.value}</dd>
                </div>
              ))}
            </dl>
          ) : null}
          {!compact && issue.steps.length > 0 && (
            <div>
              <p className="text-xs font-semibold uppercase tracking-wider text-text-muted">{t("dash.hostpanel.how_to_fix")}</p>
              <ol className="mt-1.5 list-decimal space-y-1 pl-5 text-sm text-text-secondary">
                {issue.steps.map((step, n) => (
                  <li key={n}>{step}</li>
                ))}
              </ol>
            </div>
          )}
          {!compact && issue.commands.length > 0 && (
            <div className="space-y-2">
              {issue.commands.map((command) => (
                <CodeBlock key={command} filename="terminal" code={command} language="shell" />
              ))}
            </div>
          )}
          <div className="flex flex-wrap items-center gap-2 pt-1">
            {hasAction && (
              <Button
                size="sm"
                variant={blocking ? "destructive" : "outline"}
                disabled={busy || Boolean(actionDisabledReason)}
                onClick={() => onAction?.(issue)}
                title={actionDisabledReason || undefined}
              >
                {busy ? <Loader2 className="h-4 w-4 animate-spin" aria-hidden /> : null}
                {issue.action_label}
              </Button>
            )}
            {compact && onShowFix ? (
              <Button size="sm" variant="ghost" onClick={onShowFix} data-testid="show-fix">
                <ArrowDown className="h-4 w-4" aria-hidden />
                {t("dash.hostpanel.how_to_fix")}
              </Button>
            ) : null}
            {askAi && (
              <Button
                size="sm"
                variant="ghost"
                onClick={() =>
                  openAiWithPrompt(
                    t("dash.hostpanel.ai_prompt", { name: hostName || t("dash.hostpanel.this_machine"), title: issue.title }),
                    issue.short || issue.title,
                  )
                }
              >
                <Sparkles className="h-4 w-4" aria-hidden />
                {t("dash.hostpanel.ask_ai")}
              </Button>
            )}
            <a
              href={issue.docs_url}
              target="_blank"
              rel="noopener noreferrer"
              className="inline-flex items-center gap-1 text-xs font-medium text-accent-cyan hover:underline"
            >
              {t("dash.hostpanel.troubleshooting")}
              <ExternalLink className="h-3 w-3" aria-hidden />
            </a>
          </div>
          {actionDisabledReason && hasAction && <p className="text-xs text-text-muted">{actionDisabledReason}</p>}
        </div>
      </div>
    </div>
  );
}
