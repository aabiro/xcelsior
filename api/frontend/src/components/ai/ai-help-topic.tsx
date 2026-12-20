"use client";

/**
 * What Xcel AI was opened to help with ("GPU offline"), above the chat.
 *
 * Before the question is sent it is a card that says what will happen: the
 * question is typed in below, and sending it lets Xcel AI read the machine,
 * explain it and fix what the site can fix. Once sent it shrinks into a pill
 * that stays while the conversation is about that problem.
 */
import { AnimatePresence, motion, useReducedMotion } from "framer-motion";
import { CircleAlert, X } from "lucide-react";
import { useLocale } from "@/lib/locale";
import { cn } from "@/lib/utils";

const SPRING = { type: "spring" as const, stiffness: 380, damping: 30, mass: 0.7 };

export function AiHelpTopic({
  topic,
  sent,
  onDismiss,
  className,
}: {
  topic: string | null;
  /** The question has been sent: show the compact pill. */
  sent: boolean;
  onDismiss: () => void;
  className?: string;
}) {
  const { t } = useLocale();
  const reduce = useReducedMotion();
  return (
    <AnimatePresence initial={!reduce}>
      {topic ? (
        <motion.div
          key="topic"
          layout={!reduce}
          initial={reduce ? false : { opacity: 0, y: -8, scale: 0.97 }}
          animate={{ opacity: 1, y: 0, scale: 1 }}
          exit={reduce ? { opacity: 0 } : { opacity: 0, y: -6, scale: 0.98 }}
          transition={SPRING}
          className={cn(
            "xc-help-topic relative overflow-hidden border border-accent-red/35 bg-accent-red/[0.07]",
            sent ? "rounded-full px-3 py-1" : "rounded-xl px-3 py-2.5",
            className,
          )}
          data-testid="ai-help-topic"
          data-sent={sent ? "true" : undefined}
          role="status"
        >
          <div className="flex items-start gap-2">
            <CircleAlert className={cn("shrink-0 text-accent-red", sent ? "mt-0.5 h-3.5 w-3.5" : "mt-0.5 h-4 w-4")} aria-hidden />
            <motion.div layout={!reduce ? "position" : false} className="min-w-0 flex-1">
              <p className={cn("font-semibold text-text-primary", sent ? "truncate text-xs" : "text-sm")}>
                {t("ai.help_topic", { topic })}
              </p>
              {!sent ? <p className="mt-1 text-xs leading-relaxed text-text-secondary">{t("ai.help_topic_desc")}</p> : null}
            </motion.div>
            <button
              type="button"
              onClick={onDismiss}
              className="-mr-1 shrink-0 rounded-md p-0.5 text-text-muted hover:bg-surface-hover hover:text-text-primary"
              aria-label={t("ai.help_topic_dismiss")}
            >
              <X className="h-3.5 w-3.5" aria-hidden />
            </button>
          </div>
        </motion.div>
      ) : null}
    </AnimatePresence>
  );
}
