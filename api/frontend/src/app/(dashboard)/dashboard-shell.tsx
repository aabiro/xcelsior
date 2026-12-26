"use client";

import { useState, useEffect, useRef, useCallback } from "react";
import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import {
  Settings, Users, ChevronLeft, ChevronRight, LogOut, Menu, X, Key, ChevronDown,
  BookOpen, Rocket, ExternalLink, HelpCircle, Clock, MessageCircle,
  Globe, CreditCard, Download, Building2,
} from "lucide-react";
import { DashboardNav } from "@/components/nav/dashboard-nav";
import { canSeeHpcConsole } from "@/lib/hpc-access";
import { WorkspaceSwitch } from "@/components/hosting/workspace-switch";
import { HostStatusWidget } from "@/components/host-panel/host-status-widget";
import { AssistantAlertMarks, AssistantBubble, AssistantCheer, AssistantSparkIcon, useAssistantAlert } from "@/components/host-panel/assistant-alert";
import { useWorkspaceMode } from "@/lib/use-workspace-mode";
import { UserAvatar } from "@/components/user/user-avatar";
import { BusinessMenuCard, BusinessTriggerIdentity } from "@/components/user/business-identity";
import { businessName, isBusinessAccount } from "@/lib/business-profile";
import { useAuth } from "@/lib/auth";
import { SITE_ASSETS } from "@/lib/brand-assets";
import { getTeamContext, formatTeamRoleLabel } from "@/lib/team-context";
import { useLocale } from "@/lib/locale";
import { useTheme } from "@/lib/theme";
import { cn } from "@/lib/utils";
import { AnimatePresence, motion } from "framer-motion";
import { AI_PANEL_SPRING } from "@/lib/ai-panel-transition";
import { PageTransition } from "@/components/motion/page-transition";
import { primeXcelSounds } from "@/lib/xcel-sound";
import { Breadcrumb } from "@/components/ui/breadcrumb";
import { ThemeToggle } from "@/components/ui/theme-toggle";
import { LocaleToggle } from "@/components/ui/locale-toggle";
import { ChatWidget } from "@/components/ChatWidget";
import { AiPanel } from "@/components/AiPanel";
import { GlobalLaunchModal } from "@/components/instances/global-launch-modal";
import { DesktopStatusStrip } from "@/components/DesktopStatusStrip";
import { PeopleOnlineChip } from "@/components/admin/people-online";
import { NotificationBell } from "@/components/NotificationBell";
import { CreditsButton } from "@/components/CreditsButton";
import { TeamSwitcher } from "@/components/team/team-switcher";
import { useDesktopRuntime } from "@/lib/desktop/runtime";
import { MobileDeployAction } from "@/components/mobile/mobile-deploy-action";
import { GearOnboarding } from "@/components/onboarding/gear-onboarding";
import * as api from "@/lib/api";
import { setupRedirect } from "@/lib/setup-gate";
import { toast } from "sonner";

const AI_PANEL_KEY = "xcelsior-ai-panel-open";
const SIDEBAR_COLLAPSED_KEY = "xcelsior-sidebar-collapsed";

function readStoredFlag(key: string, match = "true"): boolean {
  if (typeof window === "undefined") return false;
  try {
    return localStorage.getItem(key) === match;
  } catch {
    return false;
  }
}

/**
 * `variant="profile"`: a profile (/@handle) or the admins' sample profiles,
 * opened by someone signed in (app/(profile)/layout.tsx). The page is public,
 * so the shell draws at once instead of waiting for the session, sends no one
 * to sign-in or setup, opens with the sidebar as a rail so the page has the
 * width, keeps the person's own dashboard choice for the sidebar, and has no
 * AI panel (no chat on profiles, owner 2026-12-09). The page scrolls as a
 * document: its parallax and tour read the window's scroll.
 */
export function DashboardShell({ children, variant = "app" }: { children: React.ReactNode; variant?: "app" | "profile" }) {
  const onProfile = variant === "profile";
  const [collapsed, setCollapsed] = useState(() => onProfile || readStoredFlag(SIDEBAR_COLLAPSED_KEY, "1"));
  const [mobileOpen, setMobileOpen] = useState(false);
  const [profileOpen, setProfileOpen] = useState(false);
  const [gearOpen, setGearOpen] = useState(false);
  const [onboardingOpen, setOnboardingOpen] = useState(false);
  const [mobileOnboardingOpen, setMobileOnboardingOpen] = useState(false);
  const [supportPopoutOpen, setSupportPopoutOpen] = useState(false);
  const [aiPanelOpen, setAiPanelOpen] = useState(false);
  const [serverlessEnabled, setServerlessEnabled] = useState(false);
  const profileRef = useRef<HTMLDivElement>(null);
  const gearRef = useRef<HTMLDivElement>(null);
  const pathname = usePathname();
  const router = useRouter();
  const { user, loading: authLoading, logout } = useAuth();
  const { mode: workspaceMode } = useWorkspaceMode();
  const { t } = useLocale();
  const { theme } = useTheme();
  const team = getTeamContext(user);
  // A business account acting in its own workspace is shown as the business.
  // In a team's workspace it acts for the team, so it is shown as the person.
  const showBusiness = isBusinessAccount(user) && !team.isTeamMember && Boolean(businessName(user));
  const canWriteServerless = team.canWriteInstances;
  const { state: desktopState, openControlCenter } = useDesktopRuntime();
  const desktopMode = desktopState.isNativeDesktop || desktopState.isStandalonePwa;

  useEffect(() => {
    if (onProfile) return;
    try {
      localStorage.setItem(SIDEBAR_COLLAPSED_KEY, collapsed ? "1" : "0");
    } catch { /* noop */ }
  }, [collapsed, onProfile]);

  // Xcel's chimes can play only after the person has clicked or typed once.
  useEffect(() => {
    if (!onProfile) primeXcelSounds();
  }, [onProfile]);

  // Floating cards mounted outside the shell (the desktop-app prompt) read
  // this to keep off Xcel AI's open panel and its message box.
  useEffect(() => {
    const root = document.documentElement;
    if (aiPanelOpen && !onProfile) root.dataset.aiPanel = "open";
    else delete root.dataset.aiPanel;
    return () => {
      delete root.dataset.aiPanel;
    };
  }, [aiPanelOpen, onProfile]);

  const toggleAiPanel = useCallback(() => {
    setAiPanelOpen((prev) => {
      const next = !prev;
      try { localStorage.setItem(AI_PANEL_KEY, String(next)); } catch { /* noop */ }
      if (next && pathname === "/dashboard/ai") {
        router.push("/dashboard");
      }
      return next;
    });
  }, [pathname, router]);

  // A machine's problem lights the sparkle button; the chat opens only on a click.
  const assistantAlert = useAssistantAlert({ panelOpen: aiPanelOpen || onProfile });

  const closeAiPanel = useCallback(() => {
    setAiPanelOpen(false);
    try { localStorage.setItem(AI_PANEL_KEY, "false"); } catch { /* noop */ }
    window.dispatchEvent(new CustomEvent("xcelsior-close-ai-panel"));
  }, []);

  // Listen for custom events from AI full-page to open/close panel
  useEffect(() => {
    // This flag coordinates the two AI views only during this dashboard visit.
    try { localStorage.setItem(AI_PANEL_KEY, "false"); } catch { /* noop */ }
    window.dispatchEvent(new CustomEvent("xcelsior-close-ai-panel"));
    const openHandler = () => {
      setAiPanelOpen(true);
      try { localStorage.setItem(AI_PANEL_KEY, "true"); } catch { /* noop */ }
    };
    const closeHandler = () => {
      setAiPanelOpen(false);
      try { localStorage.setItem(AI_PANEL_KEY, "false"); } catch { /* noop */ }
    };
    window.addEventListener("xcelsior-open-ai-panel", openHandler);
    window.addEventListener("xcelsior-close-ai-panel", closeHandler);
    return () => {
      try { localStorage.setItem(AI_PANEL_KEY, "false"); } catch { /* noop */ }
      window.removeEventListener("xcelsior-open-ai-panel", openHandler);
      window.removeEventListener("xcelsior-close-ai-panel", closeHandler);
    };
  }, []);

  const navigateSettings = (event: React.MouseEvent<HTMLAnchorElement>, tab: string) => {
    setProfileOpen(false);
    if (pathname === "/dashboard/settings" && !event.metaKey && !event.ctrlKey && !event.shiftKey && !event.altKey) {
      event.preventDefault();
      // Next's same-route hash navigation uses history.pushState, which does
      // not emit hashchange. Native hash navigation keeps settings in sync.
      // Setting the hash it already has emits nothing, so say it changed:
      // a second click on "Business profile" still scrolls to it.
      if (window.location.hash === `#${tab}`) window.dispatchEvent(new HashChangeEvent("hashchange"));
      else window.location.hash = tab;
    }
  };

  // Both are derived rather than set from effects (react-hooks/set-state-in-effect):
  // with no user the shell is either still checking auth or redirecting to login.
  const isGateLoading = !user;
  // Gate the full-screen spinner behind a short delay so a fast auth check
  // (the common case) never flashes it — only genuinely slow loads show it.
  const [gateDelayElapsed, setGateDelayElapsed] = useState(false);
  const showLoadingGate = isGateLoading && gateDelayElapsed;
  useEffect(() => {
    if (!isGateLoading || gateDelayElapsed) return;
    const timer = setTimeout(() => setGateDelayElapsed(true), 200);
    return () => clearTimeout(timer);
  }, [isGateLoading, gateDelayElapsed]);

  // An incomplete profile, or an account with no handle yet, is set up first.
  const setupNeeded = !onProfile && setupRedirect(user, pathname || "/dashboard") !== null;
  useEffect(() => {
    if (!user || onProfile) return;
    const target = typeof window !== "undefined" ? window.location.pathname + window.location.search + window.location.hash : pathname || "/dashboard";
    const next = setupRedirect(user, target);
    if (next) router.replace(next);
  }, [user, pathname, router, onProfile]);

  // Redirect to login if not authenticated. Keep the query and hash, as the
  // proxy's own redirect does: a link like /dashboard/mcp/approve?code=… is
  // useless after sign-in without its code (a stale session cookie gets past
  // the proxy and lands here).
  useEffect(() => {
    if (authLoading || user || onProfile) return;
    const target =
      typeof window !== "undefined"
        ? window.location.pathname + window.location.search + window.location.hash
        : pathname ?? "/dashboard";
    router.replace(`/login?redirect=${encodeURIComponent(target)}`);
  }, [authLoading, user, pathname, router, onProfile]);

  useEffect(() => {
    if (!user) return;
    let cancelled = false;
    void api.getServerlessEnabled()
      .then((res) => { if (!cancelled) setServerlessEnabled(!!res.enabled); })
      .catch(() => { if (!cancelled) setServerlessEnabled(false); });
    return () => { cancelled = true; };
  }, [user]);

  const showServerless = user ? serverlessEnabled : false;

  // Close mobile drawer on route change
  useEffect(() => {
    const id = requestAnimationFrame(() => {
      setMobileOpen(false);
      setProfileOpen(false);
      setGearOpen(false);
      setOnboardingOpen(false);
      setSupportPopoutOpen(false);
      toast.dismiss();
    });
    return () => cancelAnimationFrame(id);
  }, [pathname]);

  // Close profile dropdown on click outside
  useEffect(() => {
    function handleClick(e: MouseEvent) {
      if (profileRef.current && !profileRef.current.contains(e.target as Node)) {
        setProfileOpen(false);
      }
      if (gearRef.current && !gearRef.current.contains(e.target as Node)) {
        setGearOpen(false);
        setOnboardingOpen(false);
        setSupportPopoutOpen(false);
      }
    }
    // Escape closes an open menu and gives focus back to its button.
    function handleKey(event: KeyboardEvent) {
      if (event.key !== "Escape") return;
      if (profileOpen) {
        setProfileOpen(false);
        profileRef.current?.querySelector<HTMLButtonElement>("button")?.focus();
      }
      if (gearOpen) {
        setGearOpen(false);
        setOnboardingOpen(false);
        setSupportPopoutOpen(false);
        gearRef.current?.querySelector<HTMLButtonElement>("button")?.focus();
      }
    }
    if (profileOpen || gearOpen) {
      document.addEventListener("mousedown", handleClick);
      document.addEventListener("keydown", handleKey);
    }
    return () => {
      document.removeEventListener("mousedown", handleClick);
      document.removeEventListener("keydown", handleKey);
    };
  }, [profileOpen, gearOpen]);

  useEffect(() => {
    if (!desktopMode) return;

    const handleKeydown = (event: KeyboardEvent) => {
      const modifier = event.metaKey || event.ctrlKey;
      if (!modifier) return;

      const key = event.key.toLowerCase();
      if (event.shiftKey && key === "m") {
        event.preventDefault();
        router.push("/dashboard/marketplace");
      } else if (event.shiftKey && key === "i") {
        event.preventDefault();
        router.push("/dashboard/instances");
      } else if (event.shiftKey && key === "n") {
        event.preventDefault();
        router.push("/dashboard/notifications");
      } else if (event.shiftKey && key === "d" && desktopState.isNativeDesktop) {
        event.preventDefault();
        void openControlCenter("/desktop");
      } else if (!event.shiftKey && key === "b") {
        event.preventDefault();
        setCollapsed((current) => !current);
      } else if (!event.shiftKey && key === "k") {
        event.preventDefault();
        toggleAiPanel();
      }
    };

    window.addEventListener("keydown", handleKeydown);
    return () => window.removeEventListener("keydown", handleKeydown);
  }, [desktopMode, desktopState.isNativeDesktop, openControlCenter, router, toggleAiPanel]);

  // Full-screen gate only on first session probe (not every tab change). The
  // spinner itself is delay-gated (showLoadingGate) so a fast auth check never
  // flashes it — but we still block rendering the real shell until resolved.
  if (isGateLoading && !onProfile) {
    return (
      <div className="dashboard-shell" data-theme={theme}>
        <div className="dashboard-shell-loading">
          {showLoadingGate && <div className="dashboard-shell-loading-spinner animate-spin" />}
        </div>
      </div>
    );
  }

  if (setupNeeded) return null;

  const canAccessRole = (requiredRole: string) => (
    !!user && (requiredRole === "admin" ? (!!user.is_admin || user.role === "admin") : user.role === requiredRole)
  );

  const sidebarContent = (mobile: boolean) => (
    <>
      {/* Logo */}
      <div className="dashboard-site-sidebar-header flex items-center justify-between">
        <Link href="/dashboard" className="flex h-full min-w-0 items-center overflow-visible pr-2">
          <div className={cn("flex min-w-0 items-center gap-3", collapsed && !mobile && "justify-center")}>
            {/* eslint-disable-next-line @next/next/no-img-element */}
            <img
              src={SITE_ASSETS.iconGradientTight}
              alt="Xcelsior"
              className="dashboard-site-sidebar-brand-icon"
            />
            <div
              className={cn(
                "flex min-w-0 items-center gap-2 overflow-hidden transition-all duration-200 ease-out",
                collapsed && !mobile
                  ? "max-w-0 opacity-0"
                  : "max-w-[180px] opacity-100"
              )}
            >
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <img
                src={SITE_ASSETS.wordmarkLight}
                alt="Xcelsior"
                className="dashboard-site-sidebar-brand-wordmark site-theme-dark"
              />
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <img
                src={SITE_ASSETS.wordmarkDark}
                alt="Xcelsior"
                className="dashboard-site-sidebar-brand-wordmark site-theme-light"
              />
              <span className="dashboard-pill dashboard-site-beta shrink-0">
                Beta
              </span>
            </div>
          </div>
        </Link>
        {mobile && (
          <button onClick={() => setMobileOpen(false)} className="dashboard-site-close rounded-xl p-2" aria-label="Close menu">
            <X className="h-5 w-5" />
          </button>
        )}
      </div>

      <WorkspaceSwitch collapsed={collapsed && !mobile} />
      <HostStatusWidget collapsed={collapsed && !mobile} />
      <div className="dashboard-site-nav">
        <DashboardNav
          collapsed={collapsed}
          mobile={mobile}
          showServerless={showServerless}
          mode={workspaceMode}
          canAccessRole={canAccessRole}
          t={t}
          onNavigate={mobile ? () => setMobileOpen(false) : undefined}
          profileHandle={user?.username ?? null}
          showHpc={canSeeHpcConsole(user)}
        />
      </div>

      {/* Gear Popout + Collapse (desktop only) */}
      {!mobile && (
        <div className="dashboard-site-sidebar-footer p-2 space-y-0.5">
          <a
            href="https://docs.xcelsior.ca"
            className={cn(
              "dashboard-site-sidebutton flex w-full items-center gap-3 rounded-2xl px-3 py-2 text-base",
              collapsed && "justify-center px-2"
            )}
            title={collapsed ? t("gear.docs") : undefined}
          >
            <BookOpen className="h-5 w-5 shrink-0" />
            {!collapsed && <span>{t("gear.docs")}</span>}
          </a>
          <Link
            href="/features"
            className={cn(
              "dashboard-site-sidebutton flex w-full items-center gap-3 rounded-2xl px-3 py-2 text-base",
              collapsed && "justify-center px-2"
            )}
            title={collapsed ? t("gear.product_site") : undefined}
          >
            <Globe className="h-5 w-5 shrink-0" />
            {!collapsed && <span>{t("gear.product_site")}</span>}
            {!collapsed && <ExternalLink className="ml-auto h-3.5 w-3.5 text-text-muted" />}
          </Link>
          <div className="relative" ref={gearRef}>
            <button
              onClick={() => {
                if (gearOpen) {
                  setGearOpen(false);
                  setOnboardingOpen(false);
                  setSupportPopoutOpen(false);
                } else {
                  setGearOpen(true);
                }
              }}
              className={cn(
                "dashboard-site-sidebutton flex w-full items-center gap-3 rounded-2xl px-3 py-2 text-base",
                collapsed && "justify-center px-2",
                gearOpen && "dashboard-site-sidebutton-active"
              )}
              title={collapsed ? t("gear.title") : undefined}
            >
              <HelpCircle className="h-5 w-5 shrink-0" />
              {!collapsed && <span>{t("gear.title")}</span>}
            </button>

            {/* Gear Popout Panel */}
            <AnimatePresence>
              {gearOpen && (
                <motion.div
                  initial={{ opacity: 0, y: 8, scale: 0.96 }}
                  animate={{ opacity: 1, y: 0, scale: 1 }}
                  exit={{ opacity: 0, y: 8, scale: 0.96 }}
                  transition={{ duration: 0.15 }}
                  className="dashboard-site-popout rounded-[22px]"
                >
                  <div className="p-2">
                    <button
                      onClick={() => { setSupportPopoutOpen(!supportPopoutOpen); setOnboardingOpen(false); }}
                      className={cn(
                        "dashboard-site-popout-link flex w-full items-center gap-2.5 rounded-2xl px-3 py-2 text-sm",
                        supportPopoutOpen && "dashboard-site-popout-link-active"
                      )}
                    >
                      <MessageCircle className="h-4 w-4" />
                      {t("gear.support")}
                      <ChevronRight className="h-3.5 w-3.5 ml-auto" />
                    </button>
                    <button
                      onClick={() => { setOnboardingOpen(!onboardingOpen); setSupportPopoutOpen(false); }}
                      className={cn(
                        "dashboard-site-popout-link flex w-full items-center gap-2.5 rounded-2xl px-3 py-2 text-sm",
                        onboardingOpen && "dashboard-site-popout-link-active"
                      )}
                    >
                      <Rocket className="h-4 w-4" />
                      {t("gear.onboarding")}
                      <ChevronRight className="h-3.5 w-3.5 ml-auto" />
                    </button>
                  </div>
                  <div className="dashboard-site-popout-section border-t px-2 py-1">
                    <Link
                      href="/pricing"
                      onClick={() => { setGearOpen(false); setOnboardingOpen(false); setSupportPopoutOpen(false); }}
                      className="dashboard-site-popout-link flex w-full items-center gap-2.5 rounded-2xl px-3 py-2 text-sm"
                    >
                      <CreditCard className="h-4 w-4" />
                      {t("nav.pricing")}
                      <ExternalLink className="h-3.5 w-3.5 ml-auto text-text-muted" />
                    </Link>
                    <Link
                      href="/download"
                      onClick={() => { setGearOpen(false); setOnboardingOpen(false); setSupportPopoutOpen(false); }}
                      className="dashboard-site-popout-link flex w-full items-center gap-2.5 rounded-2xl px-3 py-2 text-sm"
                    >
                      <Download className="h-4 w-4" />
                      {t("nav.download")}
                      <ExternalLink className="h-3.5 w-3.5 ml-auto text-text-muted" />
                    </Link>
                  </div>

                  {/* Onboarding sub-popout */}
                  <AnimatePresence>
                    {onboardingOpen && (
                      <motion.div
                        initial={{ opacity: 0, x: -8, scale: 0.96 }}
                        animate={{ opacity: 1, x: 0, scale: 1 }}
                        exit={{ opacity: 0, x: -8, scale: 0.96 }}
                        transition={{ duration: 0.15 }}
                        className="dashboard-site-subpanel w-72 overflow-hidden rounded-[22px]"
                      >
                        <GearOnboarding t={t} onNavigate={() => { setGearOpen(false); setOnboardingOpen(false); }} user={user} pathname={pathname} />
                      </motion.div>
                    )}
                  </AnimatePresence>

                  {/* Support chat sub-popout */}
                  <AnimatePresence>
                    {supportPopoutOpen && (
                      <motion.div
                        initial={{ opacity: 0, x: -8, scale: 0.96 }}
                        animate={{ opacity: 1, x: 0, scale: 1 }}
                        exit={{ opacity: 0, x: -8, scale: 0.96 }}
                        transition={{ duration: 0.15 }}
                        className="dashboard-site-subpanel h-[500px] w-[360px] overflow-hidden rounded-[22px]"
                      >
                        <ChatWidget
                          key={supportPopoutOpen ? "support-open" : "support-closed"}
                          showFab={false}
                          externalOpen={true}
                          onClose={() => { setSupportPopoutOpen(false); }}
                          embedded
                        />
                      </motion.div>
                    )}
                  </AnimatePresence>
                </motion.div>
              )}
            </AnimatePresence>
          </div>
          <button
            onClick={() => setCollapsed(!collapsed)}
            className={cn(
              "dashboard-site-sidebutton dashboard-site-sidebar-toggle flex w-full items-center gap-3 rounded-2xl px-3 py-2 text-base",
              collapsed && "justify-center px-2"
            )}
            title={collapsed ? t("gear.expand") : t("gear.collapse")}
          >
            {collapsed ? <ChevronRight className="h-5 w-5" /> : <ChevronLeft className="h-5 w-5" />}
          </button>
        </div>
      )}
      {/* Settings + Docs + Getting Started (mobile drawer) */}
      {mobile && (
        <div className="dashboard-site-sidebar-footer p-2 space-y-0.5">
          {/* Language and theme live here below `sm`; the top bar has no room. */}
          <div className="flex items-center justify-between gap-3 px-3 py-2 sm:hidden">
            <LocaleToggle className="dashboard-site-pill-control" />
            <ThemeToggle />
          </div>
          <button
            type="button"
            onClick={() => setMobileOnboardingOpen((o) => !o)}
            className={cn(
              "dashboard-site-mobile-link flex w-full items-center gap-3 rounded-2xl px-3 py-2 text-base",
              mobileOnboardingOpen && "dashboard-site-sidebutton-active",
            )}
            aria-expanded={mobileOnboardingOpen}
          >
            <Rocket className="h-5 w-5 shrink-0" />
            <span>{t("gear.onboarding")}</span>
            <ChevronRight
              className={cn(
                "h-4 w-4 ml-auto text-text-muted transition-transform",
                mobileOnboardingOpen && "rotate-90",
              )}
            />
          </button>
          <AnimatePresence initial={false}>
            {mobileOnboardingOpen && (
              <motion.div
                initial={{ height: 0, opacity: 0 }}
                animate={{ height: "auto", opacity: 1 }}
                exit={{ height: 0, opacity: 0 }}
                transition={{ duration: 0.2 }}
                className="overflow-hidden"
              >
                <GearOnboarding
                  t={t}
                  user={user}
                  pathname={pathname}
                  onNavigate={() => {
                    setMobileOpen(false);
                    setMobileOnboardingOpen(false);
                  }}
                  className="px-1 pb-1"
                />
              </motion.div>
            )}
          </AnimatePresence>
          <a
            href="https://docs.xcelsior.ca"
            className="dashboard-site-mobile-link flex items-center gap-3 rounded-2xl px-3 py-2 text-base"
          >
            <BookOpen className="h-5 w-5 shrink-0" />
            <span>{t("gear.docs")}</span>
          </a>
          <Link
            href="/features"
            onClick={() => setMobileOpen(false)}
            className="dashboard-site-mobile-link flex items-center gap-3 rounded-2xl px-3 py-2 text-base"
          >
            <Globe className="h-5 w-5 shrink-0" />
            <span>{t("gear.product_site")}</span>
          </Link>
          <Link
            href="/pricing"
            onClick={() => setMobileOpen(false)}
            className="dashboard-site-mobile-link flex items-center gap-3 rounded-2xl px-3 py-2 text-base"
          >
            <CreditCard className="h-5 w-5 shrink-0" />
            <span>{t("nav.pricing")}</span>
          </Link>
          <Link
            href="/download"
            onClick={() => setMobileOpen(false)}
            className="dashboard-site-mobile-link flex items-center gap-3 rounded-2xl px-3 py-2 text-base"
          >
            <Download className="h-5 w-5 shrink-0" />
            <span>{t("nav.download")}</span>
          </Link>
        </div>
      )}
    </>
  );

  return (
    <div className={cn("dashboard-shell", onProfile && "profile-shell")} data-theme={theme}>
      <div className={cn("dashboard-shell-frame flex overflow-hidden", desktopMode && "desktop-shell-root")}>
        {/* Desktop Sidebar */}
        <aside
          data-collapsed={collapsed ? "true" : "false"}
          className={cn(
            "dashboard-site-sidebar hidden min-w-0 shrink-0 md:flex md:flex-col",
            desktopMode && "desktop-sidebar-surface",
          )}
        >
          {sidebarContent(false)}
        </aside>

        {/* Mobile Drawer Overlay */}
        <AnimatePresence>
          {mobileOpen && (
            <>
              <motion.div
                initial={{ opacity: 0 }}
                animate={{ opacity: 1 }}
                exit={{ opacity: 0 }}
                transition={{ duration: 0.2 }}
                className="dashboard-site-mobile-backdrop fixed inset-0 z-40 md:hidden"
                onClick={() => setMobileOpen(false)}
              />
              <motion.aside
                initial={{ x: -280 }}
                animate={{ x: 0 }}
                exit={{ x: -280 }}
                transition={{ type: "spring", damping: 25, stiffness: 300 }}
                className="dashboard-site-mobile-drawer fixed inset-y-0 left-0 z-50 flex w-[280px] flex-col md:hidden"
              >
                {sidebarContent(true)}
              </motion.aside>
            </>
          )}
        </AnimatePresence>

        {/* Main row: shared content column (topbar + main) + AI chrome.
            Topbar and main-inner must share the same horizontal box so heavy
            rails and appbar edges stay co-aligned; AI rail/panel sit outside. */}
        <div className="dashboard-site-main-row flex min-h-0 min-w-0 flex-1 overflow-hidden">
          <div className="dashboard-site-content-column flex min-h-0 min-w-0 flex-1 flex-col overflow-hidden">
            <SessionExpiryBanner />

            <header className={cn("dashboard-site-topbar glass relative shrink-0", desktopMode && "desktop-topbar")}>
              <div className="brand-line absolute bottom-0 left-0 right-0" />
              <div className="dashboard-site-topbar-inner">
                <button
                  className="dashboard-site-icon-button flex h-11 w-11 shrink-0 items-center justify-center rounded-full md:hidden"
                  onClick={() => setMobileOpen(true)}
                  aria-label="Open menu"
                >
                  <Menu className="h-6 w-6" />
                </button>
                <Link
                  href="/dashboard"
                  className={cn("dashboard-site-topbar-brand flex min-w-0 items-center gap-2.5", !collapsed && "md:hidden")}
                >
                </Link>
                <div className="dashboard-site-crumbs hidden min-w-0 md:block">
                  {onProfile ? null : <Breadcrumb />}
                </div>
                <DesktopStatusStrip className="dashboard-site-status hidden xl:flex" />
                <div className={cn("dashboard-site-actions flex min-w-0 items-center", desktopMode && "desktop-topbar-actions")}>
                  {/* On a phone these two moved into the menu drawer. Seven
                      controls in a 412px bar pushed the wallet and the account
                      menu off-screen on every page. */}
                  <div className="hidden sm:contents">
                    <LocaleToggle className="dashboard-site-pill-control" />
                    <ThemeToggle />
                  </div>
                  {/* On a profile the shell draws before the session check answers; the account's own controls follow it. */}
                  {user ? (
                  <>
                  {user.is_admin || user.role === "admin" ? <PeopleOnlineChip /> : null}
                  <div className="h-6 w-px bg-[var(--line)] hidden sm:block" />
                  <div className="dashboard-site-control">
                    <NotificationBell />
                  </div>
                  <TeamSwitcher compact className="dashboard-site-team-control" />
                  <div className="dashboard-site-control">
                    <CreditsButton />
                  </div>
                  <div className="h-7 w-px bg-[var(--line)] hidden sm:block" />
                  {/* min-w-0 down to the text: when the bar is full the name
                      truncates instead of pushing the trigger off the edge. On a
                      phone the trigger is only the avatar and has no text to give
                      up, so it keeps its width: shrunk to 37px of a 56px circle,
                      its open ring drew a tall oval beside the avatar (owner
                      review, 2026-11-22). The wallet and workspace controls drop
                      their chevrons on a phone to make the room. */}
                  <div className="relative shrink-0 sm:min-w-0 sm:shrink" ref={profileRef}>
                    {/* Equal padding on a phone, so the ring is a circle. */}
                    <button
                      onClick={() => setProfileOpen(!profileOpen)}
                      className="dashboard-site-profile-trigger flex min-w-0 max-w-full items-center gap-2 rounded-full p-1.5 sm:px-3 sm:py-2"
                      title={showBusiness && user ? businessName(user) : undefined}
                      aria-expanded={profileOpen}
                      aria-label={showBusiness && user
                        ? `${businessName(user)}, ${t("dash.business.badge")} · ${user.name || user.email}`
                        : undefined}
                    >
                      {showBusiness && user ? (
                        <BusinessTriggerIdentity
                          business={user}
                          person={user}
                          badgeLabel={t("dash.business.badge")}
                        />
                      ) : (
                        <UserAvatar user={user} size="md" />
                      )}
                      {!showBusiness && user && (
                        <div className="hidden min-w-0 text-left sm:block">
                          <p className="truncate text-base font-medium leading-none text-[var(--text)]">{user.name || user.email}</p>
                          <p className="truncate text-sm text-[var(--text-4)]">
                            {team.isTeamMember
                              ? `${team.teamName || t("dash.team")} · ${formatTeamRoleLabel(team.teamRole)}`
                              : user.is_admin
                                ? (user.role && user.role !== "admin" ? `Admin · ${user.role}` : "Admin")
                                : user.role || "user"}
                          </p>
                        </div>
                      )}
                      <ChevronDown className={cn("hidden h-4 w-4 shrink-0 text-[var(--text-4)] transition-transform sm:block", profileOpen && "rotate-180")} />
                    </button>
                    <AnimatePresence>
                      {profileOpen && (
                        <motion.div
                          initial={{ opacity: 0, y: -4 }}
                          animate={{ opacity: 1, y: 0 }}
                          exit={{ opacity: 0, y: -4 }}
                          transition={{ duration: 0.15 }}
                          className={cn(
                            "dashboard-site-header-dropdown dashboard-site-popout absolute right-0 top-full mt-2 overflow-hidden rounded-[22px]",
                            isBusinessAccount(user) ? "w-72" : "w-56",
                          )}
                        >
                          {user && isBusinessAccount(user) && businessName(user) && (
                            <div className="dashboard-site-popout-section border-b px-3.5 pb-3 pt-3.5">
                              <BusinessMenuCard
                                business={user}
                                badgeLabel={t("dash.business.badge")}
                                visitLabel={(site) => t("dash.business.visit_site", { site })}
                              />
                            </div>
                          )}
                          <div className="dashboard-site-popout-section flex items-center gap-3 border-b px-3 py-3">
                            <UserAvatar user={user} size="sm" />
                            <div className="min-w-0">
                              <p className="truncate text-sm font-medium text-[var(--text)]">{user?.name || user?.email}</p>
                              <p className="truncate text-xs text-[var(--text-4)]">{user?.email}</p>
                            </div>
                          </div>
                          <div className="py-1">
                            <Link
                              href="/dashboard/settings#profile"
                              className="dashboard-site-popout-link flex items-center gap-2.5 px-3 py-2 text-sm"
                              onClick={(event) => navigateSettings(event, "profile")}
                            >
                              <Settings className="h-4 w-4" />
                              {t("dash.settings")}
                            </Link>
                            {isBusinessAccount(user) && (
                              <Link
                                href="/dashboard/settings#business"
                                className="dashboard-site-popout-link flex items-center gap-2.5 px-3 py-2 text-sm"
                                onClick={(event) => navigateSettings(event, "business")}
                              >
                                <Building2 className="h-4 w-4" />
                                {t("dash.business.profile")}
                              </Link>
                            )}
                            <Link
                              href="/dashboard/settings#team"
                              className="dashboard-site-popout-link flex items-center gap-2.5 px-3 py-2 text-sm"
                              onClick={(event) => navigateSettings(event, "team")}
                            >
                              <Users className="h-4 w-4" />
                              {t("dash.team") || "Team"}
                            </Link>
                            <Link
                              href="/dashboard/settings#api-keys"
                              className="dashboard-site-popout-link flex items-center gap-2.5 px-3 py-2 text-sm"
                              onClick={(event) => navigateSettings(event, "api-keys")}
                            >
                              <Key className="h-4 w-4" />
                              {t("dash.settings.api_keys") || "API Keys"}
                            </Link>
                          </div>
                          <div className="dashboard-site-popout-section border-t py-1">
                            <button
                              onClick={() => { setProfileOpen(false); void logout(); }}
                              className="dashboard-site-popout-link flex w-full items-center gap-2.5 px-3 py-2 text-sm hover:text-[var(--coral)]"
                            >
                              <LogOut className="h-4 w-4" />
                              {t("dash.sign_out")}
                            </button>
                          </div>
                        </motion.div>
                      )}
                    </AnimatePresence>
                  </div>
                  </>
                  ) : null}
                </div>
              </div>
            </header>

            <div className="dashboard-site-workspace flex min-h-0 flex-1 overflow-hidden">
              {(() => {
                const main = (
                  <main
                    aria-label={t("dash.main_label")}
                    className={cn(
                      "dashboard-site-main min-h-0 flex-1",
                      onProfile ? null : pathname === "/dashboard/ai" ? "overflow-hidden" : "overflow-y-auto",
                      desktopMode && "desktop-main-surface",
                    )}
                  >
                    <div
                      className={cn(
                        "dashboard-site-main-inner",
                        pathname === "/dashboard/ai" && "flex h-full min-h-0 flex-col",
                      )}
                    >
                      {children}
                    </div>
                  </main>
                );
                // A profile scrolls as a document and keeps its own motion.
                return onProfile ? main : <PageTransition id={pathname}>{main}</PageTransition>;
              })()}
            </div>
          </div>

          <AnimatePresence>
            {aiPanelOpen && !onProfile && (
              <motion.aside
                initial={{ width: 0 }}
                animate={{ width: 384 }}
                exit={{ width: 0 }}
                transition={AI_PANEL_SPRING}
                className="dashboard-site-ai-panel ai-panel-border hidden shrink-0 overflow-hidden md:flex md:flex-col"
              >
                {/* The chat keeps its full width while the drawer opens, so
                    nothing inside reflows: it slides in from the edge. */}
                <motion.div
                  className="flex h-full w-96 shrink-0 flex-col"
                  initial={{ opacity: 0, x: 24 }}
                  animate={{ opacity: 1, x: 0 }}
                  exit={{ opacity: 0, x: 24, transition: { duration: 0.14 } }}
                  transition={{ ...AI_PANEL_SPRING, opacity: { duration: 0.22, delay: 0.04 } }}
                >
                  <AiPanel onClose={closeAiPanel} />
                </motion.div>
              </motion.aside>
            )}
          </AnimatePresence>

          {onProfile ? null : (
          <div className="dashboard-site-ai-rail relative hidden w-16 shrink-0 flex-col items-center justify-end py-3 md:flex">
            <AssistantBubble alert={assistantAlert} />
            <button
              onClick={assistantAlert.active ? assistantAlert.open : toggleAiPanel}
              className={cn(
                "dashboard-site-ai-toggle flex h-[64px] w-[64px] items-center justify-center rounded-[22px] p-0 transition-all duration-200",
                aiPanelOpen && "dashboard-site-ai-toggle-active text-white",
                assistantAlert.active && "hpx-ai-alert",
              )}
              title={assistantAlert.active ? t("dash.hostpanel.bubble_open", { problem: assistantAlert.bubble }) : aiPanelOpen ? t("ai.close_panel") : t("ai.open_panel")}
              data-alert={assistantAlert.active ? "true" : undefined}
            >
              <AssistantAlertMarks alert={assistantAlert} />
              <AssistantCheer alert={assistantAlert} />
              {aiPanelOpen ? <span className="hpx-ai-burst" aria-hidden /> : null}
              <AssistantSparkIcon alert={assistantAlert} className={cn("h-11 w-11 transition-transform duration-200", aiPanelOpen && "rotate-12")} />
            </button>
          </div>
          )}
        </div>

        {onProfile ? null : <AssistantBubble alert={assistantAlert} mobile />}

        {onProfile ? null : (
          <MobileDeployAction
            serverlessEnabled={showServerless}
            canWrite={canWriteServerless}
            suppressed={mobileOpen}
          />
        )}
      </div>

      {/* Outside the clipped frame so fixed overlays and portals stack correctly */}
      <GlobalLaunchModal />
    </div>
  );
}

/* ── Session Expiry Warning Banner ──────────────────────────────────── */

function SessionExpiryBanner() {
  const { sessionExpiring, continueSession } = useAuth();
  if (!sessionExpiring) return null;
  return (
    <AnimatePresence>
      <motion.div
        initial={{ height: 0, opacity: 0 }}
        animate={{ height: "auto", opacity: 1 }}
        exit={{ height: 0, opacity: 0 }}
        transition={{ duration: 0.2 }}
        className="dashboard-site-banner"
      >
        <div className="dashboard-site-banner-content flex items-center justify-center gap-3 text-sm">
          <Clock className="h-4 w-4 shrink-0" />
          <span>Your session will expire soon due to inactivity</span>
          <button
            onClick={continueSession}
            className="dashboard-site-banner-action ml-1 rounded-full px-3 py-1 text-xs font-medium"
          >
            Continue Session
          </button>
        </div>
      </motion.div>
    </AnimatePresence>
  );
}
