"use client";

import { useCallback, useMemo, useState } from "react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import {
  Activity,
  BarChart3,
  Cable,
  Calendar,
  ChevronDown,
  Cpu,
  CreditCard,
  DollarSign,
  FileCheck,
  HardDrive,
  Layers,
  LayoutDashboard,
  Monitor,
  Package,
  Server,
  Settings,
  Shield,
  Sparkles,
  Store,
  TrendingUp,
  Users,
  CircleUser,
  Zap,
  type LucideIcon,
} from "lucide-react";
import { AnimatePresence, motion } from "framer-motion";
import { cn } from "@/lib/utils";
import type { WorkspaceMode } from "@/lib/hosting";
import { NAV_GROUPS_KEY } from "@/lib/sidebar-state";

type NavItemDef = {
  href: string;
  key: string;
  icon: LucideIcon;
  badge?: string;
  roles?: string[];
  /** Shown only when the signed-in account is the one the shell names. */
  ownerOnly?: boolean;
  serverlessOnly?: boolean;
  modes?: WorkspaceMode[];
};

type NavGroupDef = {
  id: string;
  labelKey: string;
  items: NavItemDef[];
  roles?: string[];
};

/** Pinned, always visible, never tucked in a group. */
const PINNED_ITEMS: NavItemDef[] = [
  { href: "/dashboard", key: "dash.overview", icon: LayoutDashboard },
  { href: "/dashboard/hosting", key: "dash.hosting_setup", icon: Server, modes: ["host"] },
  { href: "/dashboard/ai", key: "dash.ai", icon: Sparkles, badge: "New" },
  { href: "/dashboard/mcp", key: "dash.mcp", icon: Cable, badge: "New" },
  { href: "/dashboard/settings", key: "dash.settings", icon: Settings },
];

/**
 * Grouped nav, order follows the user journey:
 * Compute → Storage → Business → Insights → Trust → Admin
 */
const NAV_GROUPS: NavGroupDef[] = [
  {
    id: "compute",
    labelKey: "dash.nav.compute",
    items: [
      { href: "/dashboard/hosts", key: "dash.hosts", icon: Server, modes: ["host"] },
      { href: "/dashboard/instances", key: "dash.instances", icon: Monitor, modes: ["rent"] },
      { href: "/dashboard/templates", key: "dash.templates", icon: Layers, modes: ["rent"] },
      { href: "/dashboard/inference", key: "dash.inference", icon: Zap, serverlessOnly: true, modes: ["rent"] },
      { href: "/dashboard/hpc", key: "dash.hpc", icon: Cpu, ownerOnly: true, modes: ["rent"] },
    ],
  },
  {
    id: "storage",
    labelKey: "dash.nav.storage",
    items: [
      { href: "/dashboard/volumes", key: "dash.volumes", icon: HardDrive, modes: ["rent"] },
      { href: "/dashboard/artifacts", key: "dash.artifacts", icon: Package, modes: ["rent"] },
    ],
  },
  {
    id: "business",
    labelKey: "dash.nav.business",
    items: [
      { href: "/dashboard/billing", key: "dash.billing", icon: CreditCard, modes: ["rent"] },
      { href: "/dashboard/marketplace", key: "dash.marketplace", icon: Store, modes: ["rent"] },
      { href: "/dashboard/spot-pricing", key: "dash.spot_pricing", icon: TrendingUp, modes: ["rent"] },
      { href: "/dashboard/earnings", key: "dash.earnings", icon: DollarSign, modes: ["host"] },
    ],
  },
  {
    id: "insights",
    labelKey: "dash.nav.insights",
    items: [
      { href: "/dashboard/telemetry", key: "dash.telemetry", icon: Activity, modes: ["host"] },
      { href: "/dashboard/analytics", key: "dash.analytics", icon: BarChart3 },
      { href: "/dashboard/events", key: "dash.events", icon: Calendar },
    ],
  },
  {
    id: "trust",
    labelKey: "dash.nav.trust",
    items: [
      // Reputation page hidden for now, Phase 1 uses a flat platform fee, so
      // reputation tiers don't yet affect economics. Re-add when incentives return.
      { href: "/dashboard/compliance", key: "dash.compliance", icon: FileCheck },
      { href: "/dashboard/trust", key: "dash.trust", icon: Shield },
    ],
  },
  {
    id: "platform",
    labelKey: "dash.nav.platform",
    roles: ["admin"],
    items: [{ href: "/dashboard/admin", key: "dash.admin", icon: Users, roles: ["admin"] }],
  },
];

function readGroupsOpen(): Record<string, boolean> {
  if (typeof window === "undefined") return {};
  try {
    const raw = localStorage.getItem(NAV_GROUPS_KEY);
    return raw ? (JSON.parse(raw) as Record<string, boolean>) : {};
  } catch {
    return {};
  }
}

function isItemActive(pathname: string, href: string): boolean {
  if (href === "/dashboard") return pathname === "/dashboard";
  return pathname === href || pathname.startsWith(`${href}/`);
}

function filterItem(
  item: NavItemDef,
  canAccessRole: (r: string) => boolean,
  showServerless: boolean,
  mode: WorkspaceMode,
  showHpc: boolean,
): boolean {
  if (item.modes && !item.modes.includes(mode)) return false;
  if (item.serverlessOnly && !showServerless) return false;
  if (item.ownerOnly && !showHpc) return false;
  if (item.roles && !item.roles.some(canAccessRole)) return false;
  return true;
}

function NavLink({
  item,
  label,
  active,
  collapsed,
  mobile,
  onNavigate,
  variant = "default",
}: {
  item: NavItemDef;
  label: string;
  active: boolean;
  collapsed: boolean;
  mobile: boolean;
  onNavigate?: () => void;
  variant?: "default" | "ai";
}) {
  const showLabel = mobile || !collapsed;
  return (
    <Link
      href={item.href}
      onClick={onNavigate}
      title={!showLabel ? label : undefined}
      className={cn(
        "flex items-center gap-3 rounded-lg px-3 py-2 text-[15px] transition-colors",
        active
          ? variant === "ai"
            ? "bg-accent-violet/12 text-accent-violet nav-active"
            : "bg-accent-cyan/8 text-accent-cyan nav-active"
          : variant === "ai"
            ? "text-text-secondary hover:bg-accent-violet/8 hover:text-accent-violet"
            : "text-text-secondary hover:bg-surface-hover hover:text-text-primary",
      )}
    >
      <item.icon
        className={cn(
          "h-[18px] w-[18px] shrink-0",
          active && (variant === "ai" ? "drop-shadow-[0_0_4px_rgba(124,58,237,0.45)]" : "drop-shadow-[0_0_4px_rgba(0,212,255,0.5)]"),
        )}
      />
      {showLabel && (
        <div className="flex min-w-0 flex-1 items-center gap-2">
          <span className="truncate">{label}</span>
          {item.badge && (
            <span className="dashboard-pill shrink-0 border-accent-violet/30 bg-accent-violet/12 text-accent-violet/90">
              {item.badge}
            </span>
          )}
        </div>
      )}
    </Link>
  );
}

export function DashboardNav({
  collapsed,
  mobile,
  showServerless,
  canAccessRole,
  t,
  onNavigate,
  mode = "rent",
  profileHandle = null,
  showHpc = false,
}: {
  collapsed: boolean;
  mobile: boolean;
  showServerless: boolean;
  canAccessRole: (role: string) => boolean;
  t: (key: string) => string;
  onNavigate?: () => void;
  mode?: WorkspaceMode;
  /** The signed-in person's handle: their profile is `/@handle`; without one the link claims it in Settings. */
  profileHandle?: string | null;
  /** True only for the account allowed to open the HPC / Slurm console. */
  showHpc?: boolean;
}) {
  const pathname = usePathname();
  const [openGroups, setOpenGroups] = useState<Record<string, boolean>>(readGroupsOpen);
  // The group that holds the page you arrived at, opened for you once on
  // arrival. After that it closes and opens like any other group.
  const [arrivedIn, setArrivedIn] = useState<string | null>(null);

  const visibleGroups = useMemo(
    () =>
      NAV_GROUPS.map((g) => ({
        ...g,
        items: g.items.filter((item) => filterItem(item, canAccessRole, showServerless, mode, showHpc)),
      })).filter((g) => {
        if (g.roles && !g.roles.some(canAccessRole)) return false;
        return g.items.length > 0;
      }),
    [canAccessRole, showServerless, mode, showHpc],
  );

  const activeGroupId = useMemo(() => {
    for (const g of visibleGroups) {
      if (g.items.some((item) => isItemActive(pathname, item.href))) return g.id;
    }
    return null;
  }, [pathname, visibleGroups]);

  // Previously the current page's group was forced open at render time, so its
  // header could not close it, and it shut by itself once you left the page.
  if (activeGroupId !== arrivedIn) {
    setArrivedIn(activeGroupId);
    if (activeGroupId && !openGroups[activeGroupId]) {
      setOpenGroups((prev) => ({ ...prev, [activeGroupId]: true }));
    }
  }

  const toggleGroup = useCallback((id: string) => {
    setOpenGroups((prev) => {
      const next = { ...prev, [id]: !prev[id] };
      try {
        localStorage.setItem(NAV_GROUPS_KEY, JSON.stringify(next));
      } catch {
        /* noop */
      }
      return next;
    });
  }, []);

  const expanded = mobile || !collapsed;

  return (
    <nav className="flex h-full min-h-0 flex-1 flex-col overflow-y-auto overflow-x-hidden px-2 py-3 space-y-1">
      {/* Pinned */}
      <div className="space-y-0.5 pb-2">
        {[
          ...PINNED_ITEMS,
          {
            href: profileHandle ? `/@${profileHandle}` : "/onboarding/handle?redirect=%2Fdashboard",
            key: "dash.settings.tab_profile",
            icon: CircleUser,
          },
        ].filter(item => filterItem(item, canAccessRole, showServerless, mode, showHpc)).map((item) => (
          <NavLink
            key={item.href}
            item={item}
            label={t(item.key)}
            active={isItemActive(pathname, item.href)}
            collapsed={collapsed}
            mobile={mobile}
            onNavigate={onNavigate}
            variant={item.href === "/dashboard/ai" ? "ai" : "default"}
          />
        ))}
      </div>

      {expanded ? (
        visibleGroups.map((group) => {
          const isOpen = !!openGroups[group.id];
          return (
            <div key={group.id} className="pt-1">
              <button
                type="button"
                aria-expanded={isOpen}
                onClick={() => toggleGroup(group.id)}
                className={cn(
                  "flex w-full items-center gap-2 rounded-lg px-3 py-1.5 text-[11px] font-semibold uppercase tracking-widest transition-colors",
                  // Highlighted exactly when open, so every click shows.
                  isOpen ? "text-accent-cyan/80" : "text-text-muted hover:text-text-secondary",
                )}
              >
                <span className="flex-1 text-left">{t(group.labelKey)}</span>
                <ChevronDown
                  className={cn("h-3.5 w-3.5 shrink-0 transition-transform duration-200", isOpen && "rotate-180")}
                />
              </button>
              <AnimatePresence initial={false}>
                {isOpen && (
                  <motion.div
                    initial={{ height: 0, opacity: 0 }}
                    animate={{ height: "auto", opacity: 1 }}
                    exit={{ height: 0, opacity: 0 }}
                    transition={{ duration: 0.18, ease: "easeOut" }}
                    className="overflow-hidden"
                  >
                    <div className="space-y-0.5 pt-0.5 pb-1 pl-1">
                      {group.items.map((item) => (
                        <NavLink
                          key={item.href}
                          item={item}
                          label={t(item.key)}
                          active={isItemActive(pathname, item.href)}
                          collapsed={false}
                          mobile={mobile}
                          onNavigate={onNavigate}
                        />
                      ))}
                    </div>
                  </motion.div>
                )}
              </AnimatePresence>
            </div>
          );
        })
      ) : (
        // Collapsed: show every nav icon (flattened groups), no "More" popout.
        <div className="space-y-0.5">
          {visibleGroups
            .flatMap((group) => group.items)
            .map((item) => (
              <NavLink
                key={item.href}
                item={item}
                label={t(item.key)}
                active={isItemActive(pathname, item.href)}
                collapsed
                mobile={false}
                onNavigate={onNavigate}
              />
            ))}
        </div>
      )}
    </nav>
  );
}
