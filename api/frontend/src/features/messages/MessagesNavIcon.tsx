"use client";

import { forwardRef } from "react";
import { MessageSquare, type LucideIcon, type LucideProps } from "lucide-react";
import { useAuth } from "@/lib/auth";
import { useLocale } from "@/lib/locale";
import { useUnreadMessages } from "@/features/messages/unread";

/**
 * The sidebar's Messages icon with the count of conversations holding unread
 * messages. It is the nav item's `icon`, so the count shows in the collapsed
 * sidebar as well as the open one, and it refreshes on the live `dm.*` events.
 */
const MessagesNavIconBase = forwardRef<SVGSVGElement, Omit<LucideProps, "ref">>(function MessagesNavIcon(
  { className, ...props },
  ref,
) {
  const { user } = useAuth();
  const { t } = useLocale();
  const unread = useUnreadMessages(Boolean(user));
  const n = unread?.conversations ?? 0;
  return (
    <span className="relative inline-flex shrink-0">
      <MessageSquare ref={ref} className={className} aria-hidden="true" {...props} />
      {n > 0 && (
        <>
          <span
            aria-hidden="true"
            className="absolute -right-1.5 -top-1.5 flex h-4 min-w-4 items-center justify-center rounded-full bg-accent-red px-0.5 text-[9px] font-bold leading-none text-white ring-[1.5px] ring-surface"
          >
            {n > 99 ? "99+" : n}
          </span>
          <span className="sr-only">{t("dash.messages.nav_unread", { count: n })}</span>
        </>
      )}
    </span>
  );
});

export const MessagesNavIcon = MessagesNavIconBase as LucideIcon;
