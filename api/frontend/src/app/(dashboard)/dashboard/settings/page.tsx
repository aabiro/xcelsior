"use client";

import { useEffect, useState, useCallback, useRef } from "react";
import { Button } from "@/components/ui/button";
import { Input, Label, Select } from "@/components/ui/input";
import { PasswordRequirements } from "@/components/auth/password-requirements";
import Link from "next/link";
import {
  Settings as SettingsIcon, Save, Shield, Bell, Globe, Key, Terminal, Bot,
  Lock, Trash2, Download, Eye, EyeOff, Copy, Plus, AlertTriangle,
  CheckCircle, Loader2, ShieldCheck, X, Users, UserPlus, UserMinus,
  User, Fingerprint, MonitorSmartphone, KeyRound, IdCard, Server,
  ChevronLeft, ChevronRight, Pencil, Mail, MailCheck,
} from "lucide-react";
import { useAuth } from "@/lib/auth";
import { useRemembered } from "@/lib/use-remembered";
import { useLocale } from "@/lib/locale";
import * as api from "@/lib/api";
import type { ConsentRecord, OAuthClientInfo, TeamInfo, TeamMember, UserSshKey } from "@/lib/api";
import QRCode from "qrcode";
import { toast } from "sonner";
import { ConfirmDialog } from "@/components/ui/confirm-dialog";
import { Dialog } from "@/components/ui/dialog";
import { DesktopAppPreferences } from "@/components/settings/DesktopAppPreferences";
import { ProductUpdatesPreference } from "@/components/settings/ProductUpdatesPreference";
import { ReceiptEmailsPreference } from "@/components/settings/ReceiptEmailsPreference";
import { GpuFreeEmailsPreference } from "@/components/settings/GpuFreeEmailsPreference";
import { NativeDesktopPreferences } from "@/components/settings/NativeDesktopPreferences";
import { OAuthClientManager } from "@/components/settings/OAuthClientManager";
import { McpAgentSetup } from "@/components/settings/McpAgentSetup";
import { AgentKeysPanel } from "@/components/settings/AgentKeysPanel";
import { TrustedBrowsersCard } from "@/components/settings/TrustedBrowsersCard";
import { COUNTRY_CODES } from "@/lib/country-codes";
import { FadeIn, StaggerList, StaggerItem } from "@/components/ui/motion";
import { cn } from "@/lib/utils";
import { describePasskeyRegistrationError } from "@/lib/passkeys";
import { getTeamContext } from "@/lib/team-context";
import { TeamContextBanner } from "@/components/team/team-context-banner";
import { ProfileAvatarUpload } from "@/components/user/profile-avatar-upload";
import { UsernameSettings } from "@/components/profile/UsernameSettings";
import { AccountTab } from "@/components/settings/account-tab";
import { HostingTab } from "@/components/settings/hosting-tab";
import {
  SettingsLayout,
  SettingsNav,
  SettingsPageFrame,
  SettingsSection,
  SettingsTabPanel,
  SettingsToggleRow,
} from "@/components/settings/settings-layout";

import {
  PASSWORD_MAX_LENGTH,
  PASSWORD_MIN_LENGTH,
  getPasswordValidation,
  passwordsMatch,
} from "@/lib/password-validation";

function maskNanpPhone(value: string): string {
  const digits = value.replace(/\D/g, "").slice(0, 10);
  if (!digits) return "";
  if (digits.length < 4) return `(${digits}`;
  if (digits.length < 7) return `(${digits.slice(0, 3)}) ${digits.slice(3)}`;
  return `(${digits.slice(0, 3)}) ${digits.slice(3, 6)}-${digits.slice(6)}`;
}

// ── Tab definition ──────────────────────────────────────────────────

const TABS = [
  { id: "profile", labelKey: "dash.settings.tab_profile", fallback: "Profile", icon: User, color: "text-accent-cyan" },
  { id: "account", labelKey: "dash.settings.tab_account", fallback: "Account", icon: IdCard, color: "text-emerald" },
  { id: "hosting", labelKey: "dash.settings.tab_hosting", fallback: "Hosting", icon: Server, color: "text-emerald" },
  { id: "security", labelKey: "dash.settings.tab_security", fallback: "Security", icon: Shield, color: "text-accent-violet" },
  { id: "mcp", labelKey: "dash.settings.tab_mcp", fallback: "AI Agents", icon: Bot, color: "text-accent-violet" },
  { id: "api-keys", labelKey: "dash.settings.tab_api", fallback: "API & SSH", icon: Key, color: "text-accent-gold" },
  { id: "team", labelKey: "dash.settings.tab_team", fallback: "Team", icon: Users, color: "text-emerald" },
  { id: "privacy", labelKey: "dash.settings.tab_privacy", fallback: "Privacy", icon: ShieldCheck, color: "text-accent-cyan" },
] as const;

type TabId = (typeof TABS)[number]["id"];

// ── Icon badge helper ────���──────────────────────────────────────────

function IconBadge({ icon: Icon, color, bg }: { icon: typeof User; color: string; bg: string }) {
  return (
    <div className={cn("flex h-8 w-8 items-center justify-center rounded-lg", bg)}>
      <Icon className={cn("h-4 w-4", color)} />
    </div>
  );
}

// ── Toggle ──────────────────────────────────────────────────────────

function Toggle({ enabled, onToggle }: { enabled: boolean; onToggle: () => void }) {
  return (
    <button
      onClick={onToggle}
      className={cn(
        "relative inline-flex h-6 w-11 shrink-0 items-center rounded-full transition-colors duration-200",
        enabled ? "bg-emerald" : "bg-border",
      )}
    >
      <span
        className={cn(
          "inline-block h-4 w-4 rounded-full bg-white shadow-sm transition-transform duration-200",
          enabled ? "translate-x-6" : "translate-x-1",
        )}
      />
    </button>
  );
}

// ── Main Page ─────────────────────────────────────────���─────────────

/** Sections that live inside a tab and can be linked to directly. */
const SECTION_TABS: Record<string, TabId> = { business: "account", payout: "hosting" };

/** Scroll to `#id` as soon as it exists (the tab switch animates first), then
 *  flash its outline so the eye lands on it. Returns a cancel function. */
function scrollToSectionWhenMounted(id: string): () => void {
  let frame = 0;
  let flash = 0;
  const deadline = performance.now() + 2000;
  const attempt = () => {
    const element = document.getElementById(id);
    if (element) {
      const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
      element.scrollIntoView({ behavior: reduce ? "auto" : "smooth", block: "start" });
      element.classList.add("settings-section-flash");
      flash = window.setTimeout(() => element.classList.remove("settings-section-flash"), 1600);
      return;
    }
    if (performance.now() < deadline) frame = requestAnimationFrame(attempt);
  };
  frame = requestAnimationFrame(attempt);
  return () => {
    cancelAnimationFrame(frame);
    window.clearTimeout(flash);
  };
}

export default function SettingsPage() {
  const { user, logout, refreshUser } = useAuth();
  const { t } = useLocale();
  const userId = user?.customer_id || user?.user_id || "";

  // Tab
  const [activeTab, setActiveTab] = useState<TabId>("profile");
  const tabRefs = useRef<Record<string, HTMLButtonElement | null>>({});
  const [indicatorStyle, setIndicatorStyle] = useState({ left: 0, width: 0 });

  // Profile
  const [name, setName] = useState(user?.name || "");
  const email = user?.email || "";
  // What the account has loaded is remembered for this tab, so coming back to
  // Settings paints it at once while the loads below refresh it. Drafts and
  // in-flight flags are not remembered.
  const [savedNotifications, setSavedNotifications] = useRemembered("settings.notifications", true);
  const [notifications, setNotifications] = useState(savedNotifications);
  const [saving, setSaving] = useState(false);

  const [oauthClients, setOauthClients] = useRemembered<OAuthClientInfo[]>("settings.oauthClients", []);
  // SSH
  const [sshPubKey, setSshPubKey] = useRemembered("settings.sshPubKey", "");
  const [generatingSsh, setGeneratingSsh] = useState(false);
  const [userSshKeys, setUserSshKeys] = useRemembered<UserSshKey[]>("settings.sshKeys", []);
  const [newSshKeyName, setNewSshKeyName] = useState("");
  const [newSshKeyValue, setNewSshKeyValue] = useState("");
  const [addingSshKey, setAddingSshKey] = useState(false);

  // Password
  const [currentPw, setCurrentPw] = useState("");
  const [newPw, setNewPw] = useState("");
  const [confirmPw, setConfirmPw] = useState("");
  const [changingPw, setChangingPw] = useState(false);
  const [showPw, setShowPw] = useState(false);
  const [showNewPw, setShowNewPw] = useState(false);
  const [showConfirmPw, setShowConfirmPw] = useState(false);

  // MFA
  const [mfaEnabled, setMfaEnabled] = useRemembered("settings.mfaEnabled", false);
  const [mfaMethods, setMfaMethods] = useRemembered<api.MfaMethod[]>("settings.mfaMethods", []);
  const [smsAvailable, setSmsAvailable] = useRemembered("settings.smsAvailable", true);
  const [mfaBackupRemaining, setMfaBackupRemaining] = useRemembered("settings.mfaBackupRemaining", 0);
  const [mfaLoading, setMfaLoading] = useState(false);
  // TOTP setup
  const [totpSetup, setTotpSetup] = useState<{ secret: string; uri: string; methodId: number } | null>(null);
  const [totpQrDataUrl, setTotpQrDataUrl] = useState<string | null>(null);
  const [totpCode, setTotpCode] = useState("");
  const [totpVerifying, setTotpVerifying] = useState(false);
  const [backupCodes, setBackupCodes] = useState<string[] | null>(null);
  // SMS setup
  const [smsSetup, setSmsSetup] = useState(false);
  const [smsPhone, setSmsPhone] = useState("");
  const [smsCountryCode, setSmsCountryCode] = useState("+1");
  const [smsCode, setSmsCode] = useState("");
  const [smsSending, setSmsSending] = useState(false);
  const [smsVerifying, setSmsVerifying] = useState(false);
  const [smsCodeSent, setSmsCodeSent] = useState(false);
  // Passkey setup
  const [passkeyName, setPasskeyName] = useState("");
  const [passkeyRegistering, setPasskeyRegistering] = useState(false);
  const [passkeyRemoving, setPasskeyRemoving] = useState<number | null>(null);

  // Consent
  const [consents, setConsents] = useRemembered<ConsentRecord[]>("settings.consents", []);

  // Deletion
  const [deleteConfirm, setDeleteConfirm] = useState("");
  const [deleting, setDeleting] = useState(false);

  // Teams
  const [teams, setTeams] = useRemembered<TeamInfo[]>("settings.teams", []);
  const [activeTeam, setActiveTeam] = useRemembered<TeamInfo | null>("settings.activeTeam", null);
  const [teamMembers, setTeamMembers] = useRemembered<TeamMember[]>("settings.teamMembers", []);
  const [newTeamName, setNewTeamName] = useState("");
  const [inviteEmail, setInviteEmail] = useState("");
  const [inviteRole, setInviteRole] = useState("member");
  const [creatingTeam, setCreatingTeam] = useState(false);
  const [inviting, setInviting] = useState(false);
  const [removeTarget, setRemoveTarget] = useState<string | null>(null);
  const [deletingTeam, setDeletingTeam] = useState(false);
  const [deleteTeamConfirm, setDeleteTeamConfirm] = useState(false);

  // Sessions
  const [sessions, setSessions] = useRemembered<api.SessionInfo[]>("settings.sessions", []);
  const [sessionsLoading, setSessionsLoading] = useState(false);
  const [revokingSession, setRevokingSession] = useState<string | null>(null);

  // ── Hash ⇄ tab routing ──
  // Apply the tab from the URL hash on mount AND on every hashchange, so both
  // deep links (/dashboard/settings#team) and same-page links (the topbar profile
  // dropdown's #team / #api-keys) select the right tab.
  useEffect(() => {
    let cancelScroll = () => {};
    const applyHash = () => {
      const hash = window.location.hash.replace("#", "");
      if (TABS.some((tab) => tab.id === hash)) {
        setActiveTab(hash as TabId);
        return;
      }
      // A section inside a tab (#business): open its tab, then bring it into
      // view once the tab's content has mounted.
      const sectionTab = SECTION_TABS[hash];
      if (!sectionTab) return;
      setActiveTab(sectionTab);
      cancelScroll();
      cancelScroll = scrollToSectionWhenMounted(hash);
    };
    applyHash();
    window.addEventListener("hashchange", applyHash);
    return () => {
      cancelScroll();
      window.removeEventListener("hashchange", applyHash);
    };
  }, []);

  // Reflect the active tab back into the URL, but skip the first run so we don't
  // clobber an incoming hash, and use replaceState (no history spam, no scroll
  // jump, no hashchange loop).
  const hashSynced = useRef(false);
  useEffect(() => {
    if (!hashSynced.current) {
      hashSynced.current = true;
      return;
    }
    if (typeof window !== "undefined" && window.location.hash.replace("#", "") !== activeTab) {
      window.history.replaceState(null, "", `#${activeTab}`);
    }
  }, [activeTab]);

  // ── Animated tab indicator ──
  useEffect(() => {
    const el = tabRefs.current[activeTab];
    if (el) {
      setIndicatorStyle({ left: el.offsetLeft, width: el.offsetWidth });
    }
  }, [activeTab]);

  // ── Data loading ──────────────────────────────────────────────────

  const loadTeams = useCallback(async () => {
    try {
      const res = await api.fetchMyTeams();
      const list = res.teams || [];
      setTeams(list);
      if (list.length === 0) {
        setActiveTeam(null);
        setTeamMembers([]);
        return;
      }
      const preferredId = res.active_team_id || user?.team_id || list[0]?.team_id;
      const selected = list.find((t) => t.team_id === preferredId) || list[0];
      setActiveTeam(selected);
      const detail = await api.fetchTeam(selected.team_id);
      setTeamMembers(detail.members || []);
    } catch { /* no teams yet */ }
  }, [user?.team_id, setTeams, setActiveTeam, setTeamMembers]);

  // Which team this tab manages. Choosing one here does not change the active
  // workspace: that is the top bar's switcher, the one place it is shown.
  const viewTeam = async (team: TeamInfo) => {
    setActiveTeam(team);
    try {
      const detail = await api.fetchTeam(team.team_id);
      setTeamMembers(detail.members || []);
    } catch (err) {
      setTeamMembers([]);
      toast.error(err instanceof Error ? err.message : t("dash.settings.team_load_failed"));
    }
  };

  const loadMfa = useCallback(async () => {
    try {
      const res = await api.fetchMfaMethods();
      setMfaEnabled(res.mfa_enabled);
      setMfaMethods(res.methods || []);
      setMfaBackupRemaining(res.backup_codes_remaining || 0);
      setSmsAvailable(res.sms_available !== false);
    } catch { /* MFA not available yet */ }
  }, [setMfaEnabled, setMfaMethods, setMfaBackupRemaining, setSmsAvailable]);

  const loadSessions = useCallback(async () => {
    setSessionsLoading(true);
    try {
      const res = await api.fetchSessions();
      const raw: api.SessionInfo[] = res.sessions || [];
      // Deduplicate: collapse multiple rows with the same device (user-agent +
      // ip_address) to the most recently active one. Using both fields prevents
      // merging distinct devices that happen to share the same UA string
      // (managed fleets, VDI, mobile Safari, etc.).
      const seen = new Map<string, api.SessionInfo>();
      for (const s of raw) {
        const key = `${s.user_agent || ""}|${s.ip_address || s.token_prefix}`;
        if (!seen.has(key) || (s.last_active ?? 0) > (seen.get(key)!.last_active ?? 0)) {
          seen.set(key, s);
        }
      }
      setSessions([...seen.values()].sort((a, b) => (b.last_active ?? 0) - (a.last_active ?? 0)));
    } catch { /* sessions not available yet */ }
    finally { setSessionsLoading(false); }
  }, [setSessions]);

  useEffect(() => {
    api.apiFetch<{ notifications?: boolean }>("/api/users/me/preferences")
      .then((prefs) => {
        const next = prefs.notifications ?? true;
        setNotifications(next);
        setSavedNotifications(next);
      })
      .catch((e) => console.error("Failed to load preferences", e));

    api.fetchOAuthClients()
      .then((res) => setOauthClients(res.clients || []))
      .catch((e) => console.error("Failed to load OAuth clients", e));

    api.fetchSshPubKey()
      .then((res) => setSshPubKey(res.public_key || ""))
      .catch((e) => console.error("Failed to load SSH key", e));

    api.listSshKeys()
      .then((res) => setUserSshKeys(res.keys || []))
      .catch((e) => console.error("Failed to load user SSH keys", e));

    if (userId) {
      api.fetchConsent(userId)
        .then((res) => setConsents(res.consents || []))
        .catch((e) => console.error("Failed to load consent records", e));
    }

    loadTeams();
    loadMfa();
    loadSessions();
  }, [userId, loadTeams, loadMfa, loadSessions, setSavedNotifications, setOauthClients, setSshPubKey, setUserSshKeys, setConsents]);

  useEffect(() => {
    const onTeamChanged = () => {
      void loadTeams();
      api.fetchOAuthClients()
        .then((res) => setOauthClients(res.clients || []))
        .catch(() => {});
    };
    window.addEventListener("xcelsior-team-changed", onTeamChanged);
    return () => window.removeEventListener("xcelsior-team-changed", onTeamChanged);
  }, [loadTeams, setOauthClients]);

  // ── Handlers ──────────────────────────────────────────────────────

  const handleSave = async () => {
    setSaving(true);
    try {
      // `apiFetch` throws on a non-ok response. The bare `fetch` here did not
      // check `res.ok` at all, so a 401, a 500, or a validation refusal all
      // fell through to "Settings saved" — the user was told their preference
      // was stored when it was not.
      await api.apiFetch("/api/users/me/preferences", {
        method: "PUT",
        body: JSON.stringify({ notifications }),
      });
      setSavedNotifications(notifications);
      toast.success("Settings saved");
    } catch { toast.error("Failed to save settings"); }
    finally { setSaving(false); }
  };

  const handleGenerateSsh = async () => {
    setGeneratingSsh(true);
    try {
      const res = await api.generateSshKey();
      setSshPubKey(res.public_key);
      toast.success("SSH keypair generated");
    } catch { toast.error("Failed to generate SSH key"); }
    finally { setGeneratingSsh(false); }
  };

  const handleAddSshKey = async () => {
    if (!newSshKeyValue.trim()) { toast.error("Paste your SSH public key"); return; }
    setAddingSshKey(true);
    try {
      await api.uploadSshKey(newSshKeyName.trim() || "default", newSshKeyValue.trim());
      toast.success("SSH key added");
      setNewSshKeyName("");
      setNewSshKeyValue("");
      const res = await api.listSshKeys();
      setUserSshKeys(res.keys || []);
    } catch (err) { toast.error(err instanceof Error ? err.message : "Failed to add SSH key"); }
    finally { setAddingSshKey(false); }
  };

  const handleDeleteSshKey = async (keyId: string) => {
    try {
      await api.deleteSshKey(keyId);
      setUserSshKeys((keys) => keys.filter((k) => k.id !== keyId));
      toast.success("SSH key removed");
    } catch { toast.error("Failed to remove SSH key"); }
  };

  const handleTotpSetup = async () => {
    setMfaLoading(true);
    try {
      const res = await api.setupTotp();
      setTotpSetup({ secret: res.secret, uri: res.provisioning_uri, methodId: res.method_id });
      const dataUrl = await QRCode.toDataURL(res.provisioning_uri, { width: 200, margin: 1 });
      setTotpQrDataUrl(dataUrl);
    } catch (err) { toast.error(err instanceof Error ? err.message : "Failed to set up TOTP"); }
    finally { setMfaLoading(false); }
  };

  const handleTotpVerify = async () => {
    if (totpCode.length !== 6) return;
    setTotpVerifying(true);
    try {
      const res = await api.verifyTotp(totpCode, totpSetup?.methodId);
      toast.success("Authenticator app enabled");
      if (res.backup_codes) setBackupCodes(res.backup_codes);
      setTotpSetup(null);
      setTotpQrDataUrl(null);
      setTotpCode("");
      loadMfa();
    } catch (err) { toast.error(err instanceof Error ? err.message : "Invalid code"); }
    finally { setTotpVerifying(false); }
  };

  const handleTotpCancel = () => {
    setTotpSetup(null);
    setTotpQrDataUrl(null);
    setTotpCode("");
  };

  const handleTotpDisable = async () => {
    try {
      await api.disableTotp();
      toast.success("Authenticator app disabled");
      loadMfa();
    } catch (err) { toast.error(err instanceof Error ? err.message : "Failed to disable TOTP"); }
  };

  const handleSmsSetup = async () => {
    const phone = `${smsCountryCode}${smsPhone.replace(/\D/g, "")}`;
    if (phone.length < 8) { toast.error("Enter a valid phone number"); return; }
    setSmsSending(true);
    try {
      await api.setupSms(phone);
      setSmsCodeSent(true);
      toast.success("Verification code sent");
    } catch (err) { toast.error(err instanceof Error ? err.message : "Failed to send code"); }
    finally { setSmsSending(false); }
  };

  const handleSmsVerify = async () => {
    if (smsCode.length !== 6) return;
    setSmsVerifying(true);
    try {
      const res = await api.verifySms(smsCode);
      toast.success("SMS verification enabled");
      if (res.backup_codes) setBackupCodes(res.backup_codes);
      setSmsSetup(false);
      setSmsCode("");
      setSmsPhone("");
      setSmsCodeSent(false);
      loadMfa();
    } catch (err) { toast.error(err instanceof Error ? err.message : "Invalid code"); }
    finally { setSmsVerifying(false); }
  };

  const handleSmsDisable = async () => {
    try {
      await api.disableSms();
      toast.success("SMS verification disabled");
      loadMfa();
    } catch (err) { toast.error(err instanceof Error ? err.message : "Failed to disable SMS"); }
  };

  function bufferToBase64url(buffer: ArrayBuffer): string {
    const bytes = new Uint8Array(buffer);
    let binary = "";
    bytes.forEach((b) => { binary += String.fromCharCode(b); });
    return btoa(binary).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
  }
  function base64urlToBuffer(b64: string): ArrayBuffer {
    const padded = b64.replace(/-/g, "+").replace(/_/g, "/");
    const binary = atob(padded);
    const bytes = new Uint8Array(binary.length);
    for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
    return bytes.buffer;
  }

  const handlePasskeyAdd = async () => {
    const name = passkeyName.trim();
    if (!name) {
      toast.error(t("dash.settings.mfa_passkey_name_required"));
      return false;
    }
    if (!window.PublicKeyCredential) {
      toast.error(t("dash.settings.mfa_passkey_unsupported"));
      return false;
    }
    setPasskeyRegistering(true);
    try {
      const optRes = await api.passkeyRegisterOptions(name);
      const publicKey = optRes.options.publicKey as Record<string, unknown>;

      const createOptions: CredentialCreationOptions = {
        publicKey: {
          ...publicKey,
          challenge: base64urlToBuffer(publicKey.challenge as string),
          user: {
            ...(publicKey.user as Record<string, unknown>),
            id: base64urlToBuffer((publicKey.user as Record<string, string>).id),
          },
          excludeCredentials: ((publicKey.excludeCredentials as Array<Record<string, string>>) || []).map((c) => ({
            ...c,
            id: base64urlToBuffer(c.id),
          })),
        } as PublicKeyCredentialCreationOptions,
      };

      const credential = await navigator.credentials.create(createOptions) as PublicKeyCredential;
      if (!credential) throw new Error("No credential returned");

      const attestation = credential.response as AuthenticatorAttestationResponse;
      const completeRes = await api.passkeyRegisterComplete(optRes.state_id, {
        id: credential.id,
        rawId: bufferToBase64url(credential.rawId),
        type: credential.type,
        response: {
          clientDataJSON: bufferToBase64url(attestation.clientDataJSON),
          attestationObject: bufferToBase64url(attestation.attestationObject),
        },
      });
      toast.success(t("dash.settings.mfa_passkey_success"));
      if (completeRes.backup_codes) setBackupCodes(completeRes.backup_codes);
      setPasskeyName("");
      loadMfa();
      return true;
    } catch (err) {
      const message = describePasskeyRegistrationError(err);
      toast.error(message);
      if (message.includes("already added")) void loadMfa();
      return false;
    } finally { setPasskeyRegistering(false); }
  };

  const handlePasskeyDelete = async (methodId: number) => {
    setPasskeyRemoving(methodId);
    try {
      await api.deletePasskey(methodId);
      toast.success("Passkey removed");
      loadMfa();
    } catch (err) { toast.error(err instanceof Error ? err.message : "Failed to remove passkey"); }
    finally { setPasskeyRemoving(null); }
  };

  const handleRegenerateBackupCodes = async () => {
    try {
      const res = await api.regenerateBackupCodes();
      setBackupCodes(res.backup_codes);
      loadMfa();
      toast.success("New backup codes generated");
    } catch (err) { toast.error(err instanceof Error ? err.message : "Failed to regenerate codes"); }
  };

  const handleDisableAllMfa = async () => {
    try {
      await api.disableAllMfa();
      toast.success("All 2FA methods disabled");
      setBackupCodes(null);
      loadMfa();
    } catch (err) { toast.error(err instanceof Error ? err.message : "Failed to disable 2FA"); }
  };

  const handleChangePassword = async () => {
    if (!getPasswordValidation(newPw).isValid) { toast.error(t("auth.pw_policy_error")); return; }
    if (!passwordsMatch(newPw, confirmPw)) { toast.error(t("dash.settings.pw_mismatch")); return; }
    setChangingPw(true);
    try {
      await api.changePassword(currentPw, newPw);
      toast.success("Password changed");
      setCurrentPw(""); setNewPw(""); setConfirmPw("");
    } catch (err) { toast.error(err instanceof Error ? err.message : "Failed to change password"); }
    finally { setChangingPw(false); }
  };

  // "cross_border" was removed on 2026-08-11. It presented as a control over
  // where data is processed and gated nothing: `cross_border_consent` was read
  // by no code path, and placement selects on price, availability, GPU model
  // and reputation with no geography input at all. A user who switched it off
  // believed they had restricted transfers. The privacy policy sentence that
  // backed that belief has been retracted, so the control goes with it.
  //
  // Stored consents are deliberately kept — they are a record of what people
  // chose while being told it mattered. See docs/audit-retention.md.
  const consentTypes = ["telemetry", "profiling", "data_collection"];
  const consentLabels: Record<string, { label: string; desc: string }> = {
    telemetry: { label: "Telemetry Collection", desc: "Platform usage analytics to improve service quality" },
    profiling: { label: "Profiling", desc: "Usage patterns for personalized recommendations" },
    data_collection: { label: "Data Collection", desc: "General data collection for service operation" },
  };

  const hasConsent = (type: string) => consents.some((c) => c.consent_type === type);

  const toggleConsent = async (type: string) => {
    if (!userId) return;
    try {
      if (hasConsent(type)) {
        await api.revokeConsent(userId, type);
        setConsents((prev) => prev.filter((c) => c.consent_type !== type));
        toast.success(`${consentLabels[type]?.label || type} consent revoked`);
      } else {
        await api.recordConsent(userId, type);
        setConsents((prev) => [...prev, { consent_id: "", entity_id: userId, consent_type: type, granted_at: new Date().toISOString() }]);
        toast.success(`${consentLabels[type]?.label || type} consent granted`);
      }
    } catch { toast.error("Failed to update consent"); }
  };

  const handleDeleteAccount = async () => {
    if (deleteConfirm !== "DELETE") return;
    setDeleting(true);
    try {
      const receipt = await api.deleteAccount(crypto.randomUUID());
      localStorage.setItem("xcelsior.privacy.deletion", JSON.stringify({
        requestId: receipt.request_id,
        statusToken: receipt.status_token,
        deadlineAt: receipt.deadline_at,
      }));
      toast.success("Deletion request accepted and tracking details saved");
      logout();
    } catch (err) {
      toast.error(err instanceof Error ? err.message : "Failed to start account deletion");
    }
    finally { setDeleting(false); }
  };

  const handleCreateTeam = async () => {
    if (!newTeamName.trim()) return;
    setCreatingTeam(true);
    try {
      const res = await api.createTeam({ name: newTeamName.trim() });
      toast.success(`Team "${res.name}" created`);
      setNewTeamName("");
      await refreshUser();
      await loadTeams();
    } catch (err) {
      toast.error(err instanceof Error ? err.message : "Failed to create team");
    } finally { setCreatingTeam(false); }
  };

  const handleInvite = async () => {
    if (!inviteEmail.trim() || !activeTeam) return;
    setInviting(true);
    try {
      await api.addTeamMember(activeTeam.team_id, { email: inviteEmail.trim(), role: inviteRole });
      toast.success(`${inviteEmail.trim()} invited`);
      setInviteEmail("");
      const detail = await api.fetchTeam(activeTeam.team_id);
      setTeamMembers(detail.members || []);
    } catch (err) {
      toast.error(err instanceof Error ? err.message : "Failed to invite");
    } finally { setInviting(false); }
  };

  const handleRemoveMember = async (memberEmail: string) => {
    setRemoveTarget(null);
    if (!activeTeam) return;
    try {
      await api.removeTeamMember(activeTeam.team_id, memberEmail);
      toast.success(`${memberEmail} removed`);
      setTeamMembers((prev) => prev.filter((m) => m.email !== memberEmail));
    } catch (err) {
      toast.error(err instanceof Error ? err.message : "Failed to remove");
    }
  };

  const handleDeleteTeam = async () => {
    if (!activeTeam) return;
    setDeletingTeam(true);
    try {
      await api.deleteTeam(activeTeam.team_id);
      toast.success(`Team "${activeTeam.name}" deleted`);
      setActiveTeam(null);
      setTeamMembers([]);
      setDeleteTeamConfirm(false);
      await loadTeams();
    } catch (err) {
      toast.error(err instanceof Error ? err.message : "Failed to delete team");
    } finally { setDeletingTeam(false); }
  };

  const handleRoleChange = async (memberEmail: string, newRole: string) => {
    if (!activeTeam) return;
    try {
      await api.updateMemberRole(activeTeam.team_id, memberEmail, newRole);
      toast.success(`${memberEmail} role updated to ${newRole}`);
      setTeamMembers((prev) =>
        prev.map((m) => m.email === memberEmail ? { ...m, role: newRole } : m)
      );
    } catch (err) {
      toast.error(err instanceof Error ? err.message : "Failed to update role");
    }
  };

  const handleRevokeSession = async (tokenPrefix: string) => {
    setRevokingSession(tokenPrefix);
    try {
      await api.revokeSession(tokenPrefix);
      toast.success(t("dash.settings.session_revoked"));
      loadSessions();
    } catch (err) {
      toast.error(err instanceof Error ? err.message : "Failed to revoke session");
    } finally {
      setRevokingSession(null);
    }
  };

  // ── Render ────────────────────────────────────────────────────────

  const navTabs = TABS.map((tab) => ({
    id: tab.id,
    label: t(tab.labelKey) !== tab.labelKey ? t(tab.labelKey) : tab.fallback,
    icon: tab.icon,
    color: tab.color,
  }));

  return (
    <SettingsPageFrame
      title={t("dash.settings.title")}
      subtitle={
        t("dash.settings.subtitle") !== "dash.settings.subtitle"
          ? t("dash.settings.subtitle")
          : "Manage your account, security, and preferences"
      }
      icon={SettingsIcon}
    >
      <SettingsLayout
        nav={
          <FadeIn delay={0.05}>
            <SettingsNav
              tabs={navTabs}
              activeId={activeTab}
              onSelect={(id) => setActiveTab(id as TabId)}
              tabRefs={tabRefs}
              indicatorStyle={indicatorStyle}
            />
          </FadeIn>
        }
        content={
          // A tab paints at full opacity the moment it is chosen: no fade out
          // and in, which showed one tab through the other.
          <div key={activeTab}>
          {activeTab === "profile" && user && (
            <ProfileTab
              t={t} user={user} name={name} setName={setName} email={email}
              notifications={notifications} setNotifications={setNotifications}
              notificationsDirty={notifications !== savedNotifications}
              saving={saving} onSave={handleSave}
              onAvatarUpdated={refreshUser}
            />
          )}
          {activeTab === "account" && user && (
            <AccountTab user={user} onUpdated={refreshUser} />
          )}
          {activeTab === "hosting" && user && (
            <HostingTab user={user} onUpdated={refreshUser} />
          )}
          {activeTab === "security" && (
            <SecurityTab
              t={t}
              currentPw={currentPw} setCurrentPw={setCurrentPw}
              newPw={newPw} setNewPw={setNewPw}
              confirmPw={confirmPw} setConfirmPw={setConfirmPw}
              changingPw={changingPw} onChangePassword={handleChangePassword}
              showPw={showPw} setShowPw={setShowPw}
              showNewPw={showNewPw} setShowNewPw={setShowNewPw}
              showConfirmPw={showConfirmPw} setShowConfirmPw={setShowConfirmPw}
              mfaEnabled={mfaEnabled} mfaMethods={mfaMethods}
              smsAvailable={smsAvailable}
              mfaBackupRemaining={mfaBackupRemaining} mfaLoading={mfaLoading}
              totpSetup={totpSetup} totpQrDataUrl={totpQrDataUrl}
              totpCode={totpCode} setTotpCode={setTotpCode}
              totpVerifying={totpVerifying} backupCodes={backupCodes}
              onTotpSetup={handleTotpSetup} onTotpVerify={handleTotpVerify}
              onTotpCancel={handleTotpCancel}
              onTotpDisable={handleTotpDisable}
              smsSetup={smsSetup} setSmsSetup={setSmsSetup}
              smsPhone={smsPhone} setSmsPhone={setSmsPhone}
              smsCountryCode={smsCountryCode} setSmsCountryCode={setSmsCountryCode}
              smsCode={smsCode} setSmsCode={setSmsCode}
              smsSending={smsSending} smsVerifying={smsVerifying}
              smsCodeSent={smsCodeSent} setSmsCodeSent={setSmsCodeSent}
              onSmsSetup={handleSmsSetup} onSmsVerify={handleSmsVerify}
              onSmsDisable={handleSmsDisable}
              passkeyName={passkeyName} setPasskeyName={setPasskeyName}
              passkeyRegistering={passkeyRegistering}
              passkeyRemoving={passkeyRemoving}
              onPasskeyAdd={handlePasskeyAdd} onPasskeyDelete={handlePasskeyDelete}
              onRegenerateBackupCodes={handleRegenerateBackupCodes}
              onDisableAllMfa={handleDisableAllMfa}
              sessions={sessions} sessionsLoading={sessionsLoading && sessions.length === 0}
              revokingSession={revokingSession} onRevokeSession={handleRevokeSession}
            />
          )}
          {activeTab === "mcp" && (
            <>
              <div className="mb-6">
                <LaunchProtectionCard />
              </div>
              <McpAgentSetup
                oauthClients={oauthClients}
                onOAuthClientsChange={setOauthClients}
              />
              {/* Keys are created on the MCP page; this is where they are
                  audited and retired. */}
              <div className="mt-6">
                <AgentKeysPanel />
              </div>
            </>
          )}
          {activeTab === "api-keys" && (
            <ApiKeysTab
              t={t}
              team={getTeamContext(user)}
              oauthClients={oauthClients}
              onOAuthClientsChange={setOauthClients}
              sshPubKey={sshPubKey} generatingSsh={generatingSsh}
              userSshKeys={userSshKeys}
              newSshKeyName={newSshKeyName} setNewSshKeyName={setNewSshKeyName}
              newSshKeyValue={newSshKeyValue} setNewSshKeyValue={setNewSshKeyValue}
              addingSshKey={addingSshKey}
              onGenerateSsh={handleGenerateSsh} onAddSshKey={handleAddSshKey}
              onDeleteSshKey={handleDeleteSshKey}
              canManagePlatformKey={Boolean(user?.is_admin)}
            />
          )}
          {activeTab === "team" && (
            <TeamTab
              t={t} email={email}
              teams={teams} activeTeam={activeTeam} teamMembers={teamMembers}
              newTeamName={newTeamName} setNewTeamName={setNewTeamName}
              inviteEmail={inviteEmail} setInviteEmail={setInviteEmail}
              inviteRole={inviteRole} setInviteRole={setInviteRole}
              creatingTeam={creatingTeam} inviting={inviting}
              removeTarget={removeTarget} setRemoveTarget={setRemoveTarget}
              deletingTeam={deletingTeam}
              deleteTeamConfirm={deleteTeamConfirm} setDeleteTeamConfirm={setDeleteTeamConfirm}
              onViewTeam={viewTeam}
              onCreateTeam={handleCreateTeam}
              onInvite={handleInvite} onRemoveMember={handleRemoveMember}
              onDeleteTeam={handleDeleteTeam} onRoleChange={handleRoleChange}
            />
          )}
          {activeTab === "privacy" && (
            <PrivacyTab
              t={t}
              consentTypes={consentTypes} consentLabels={consentLabels}
              hasConsent={hasConsent} toggleConsent={toggleConsent}
              deleteConfirm={deleteConfirm} setDeleteConfirm={setDeleteConfirm}
              deleting={deleting} onDeleteAccount={handleDeleteAccount}
              userId={userId}
            />
          )}
          </div>
        }
      />
    </SettingsPageFrame>
  );
}

// ════════════════════════════════════════════════════════════════════
// ── Profile Tab ─────────────────────────────────────────────────────
// ════════════════════════════════════════════════════════════════════

function ProfileTab({
  t, user, name, setName, email,
  notifications, setNotifications, notificationsDirty = false, saving, onSave, onAvatarUpdated,
}: {
  t: (k: string, vars?: Record<string, string | number>) => string;
  user: import("@/lib/auth").User;
  name: string; setName: (v: string) => void;
  email: string;
  notifications: boolean; setNotifications: (v: boolean) => void;
  notificationsDirty?: boolean;
  saving: boolean; onSave: () => void;
  onAvatarUpdated: () => Promise<void>;
}) {
  const [editing, setEditing] = useState(false);
  const [nameDraft, setNameDraft] = useState(name);
  const [savingName, setSavingName] = useState(false);
  const [newEmail, setNewEmail] = useState("");
  const [confirmEmail, setConfirmEmail] = useState("");
  const [requestingEmail, setRequestingEmail] = useState(false);
  const [emailSent, setEmailSent] = useState<string | null>(null);
  // Changing the email used to open only behind the pencil, so the address
  // read as fixed (owner review, 2026-11-22). It has its own control now, and
  // a change waiting on its link is shown until it is confirmed or replaced.
  const [changingEmail, setChangingEmail] = useState(false);
  const pendingEmail = changingEmail ? null : emailSent ?? user.pending_email ?? null;

  const emailValid = /^[^@\s]+@[^@\s]+\.[^@\s]+$/.test(newEmail.trim());
  const emailsMatch = newEmail.trim().toLowerCase() === confirmEmail.trim().toLowerCase();

  const startEdit = () => { setNameDraft(name); setEditing(true); };
  const cancelEdit = () => {
    setEditing(false);
    setNameDraft(name);
  };
  const startEmailChange = () => {
    setNewEmail(""); setConfirmEmail(""); setEmailSent(null); setChangingEmail(true);
  };
  const cancelEmailChange = () => {
    setNewEmail(""); setConfirmEmail(""); setChangingEmail(false);
  };

  const saveName = async () => {
    const next = nameDraft.trim();
    if (!next || next === name.trim()) return;
    setSavingName(true);
    try {
      await api.updateProfile({ name: next });
      setName(next);
      await onAvatarUpdated();
      toast.success(t("dash.settings.profile_saved"));
    } catch (e) {
      toast.error(e instanceof Error ? e.message : t("dash.settings.profile_save_failed"));
    } finally { setSavingName(false); }
  };

  const requestEmail = async () => {
    if (!emailValid || !emailsMatch) return;
    setRequestingEmail(true);
    try {
      const res = await api.requestEmailChange(newEmail.trim().toLowerCase());
      setEmailSent(res.pending_email);
      setChangingEmail(false);
      toast.success(res.message);
      await onAvatarUpdated();
    } catch (e) {
      toast.error(e instanceof Error ? e.message : t("dash.settings.email_change_failed"));
    } finally { setRequestingEmail(false); }
  };

  return (
    <SettingsTabPanel>
      <StaggerList className="space-y-5">
        <StaggerItem>
          <SettingsSection
            icon={User}
            title={t("dash.settings.profile")}
            description="Your public identity on the platform"
            accent="cyan"
            highlight
            action={
              editing ? (
                <button
                  type="button"
                  onClick={cancelEdit}
                  title={t("dash.settings.cancel")}
                  className="flex h-8 w-8 items-center justify-center rounded-lg text-text-muted transition-colors hover:bg-surface-hover hover:text-text-primary"
                >
                  <X className="h-4 w-4" />
                </button>
              ) : (
                <button
                  type="button"
                  onClick={startEdit}
                  title={t("dash.settings.edit_profile")}
                  className="flex h-8 w-8 items-center justify-center rounded-lg text-text-muted transition-colors hover:bg-accent-cyan/10 hover:text-accent-cyan"
                >
                  <Pencil className="h-4 w-4" />
                </button>
              )
            }
          >
            <div className="space-y-6">
              <ProfileAvatarUpload user={user} onUpdated={onAvatarUpdated} />
              {/* Divider above name */}
              <div className="h-px bg-border/50" />
              <div className="space-y-2">
                <Label htmlFor="settings-name">{t("dash.settings.name")}</Label>
                {editing ? (
                  <div className="flex gap-2">
                    <Input
                      id="settings-name"
                      name="name"
                      autoComplete="name"
                      value={nameDraft}
                      onChange={(e) => setNameDraft(e.target.value)}
                      maxLength={64}
                      autoFocus
                    />
                    <Button
                      size="sm"
                      onClick={saveName}
                      disabled={savingName || !nameDraft.trim() || nameDraft.trim() === name.trim()}
                    >
                      {savingName ? <Loader2 className="h-4 w-4 animate-spin" /> : <Save className="h-4 w-4" />}
                      {t("dash.settings.save")}
                    </Button>
                  </div>
                ) : (
                  <Input id="settings-name" value={name} disabled className="opacity-70" />
                )}
              </div>
              <UsernameSettings user={user} onUpdated={onAvatarUpdated} />
              <div className="space-y-2">
                <Label htmlFor="settings-email">{t("dash.settings.email")}</Label>
                <Input id="settings-email" value={email} disabled className="opacity-60" />
                {pendingEmail ? (
                  <div role="status" className="flex items-start gap-3 rounded-xl border border-accent-cyan/30 bg-accent-cyan/5 px-4 py-3">
                    <MailCheck className="mt-0.5 h-4 w-4 shrink-0 text-accent-cyan" />
                    <div className="text-sm text-text-secondary">
                      {t("dash.settings.email_change_sent", { email: pendingEmail })}{" "}
                      <button
                        type="button"
                        onClick={startEmailChange}
                        className="text-accent-cyan underline hover:no-underline"
                      >
                        {t("dash.settings.email_change_use_different")}
                      </button>
                    </div>
                  </div>
                ) : changingEmail ? (
                  <form
                    className="space-y-2"
                    noValidate
                    onSubmit={(e) => { e.preventDefault(); void requestEmail(); }}
                  >
                    <Input
                      type="email"
                      name="email"
                      autoComplete="email"
                      inputMode="email"
                      autoFocus
                      aria-label={t("dash.settings.email_change_new")}
                      value={newEmail}
                      onChange={(e) => setNewEmail(e.target.value)}
                      placeholder={t("dash.settings.email_change_new")}
                    />
                    <Input
                      type="email"
                      name="email-confirm"
                      autoComplete="off"
                      data-1p-ignore=""
                      data-lpignore="true"
                      data-form-type="other"
                      inputMode="email"
                      aria-label={t("dash.settings.email_change_confirm")}
                      value={confirmEmail}
                      onChange={(e) => setConfirmEmail(e.target.value)}
                      placeholder={t("dash.settings.email_change_confirm")}
                    />
                    {newEmail && confirmEmail && !emailsMatch && (
                      <p className="text-xs text-accent-red">{t("dash.settings.email_change_mismatch")}</p>
                    )}
                    <p className="text-xs text-text-muted">{t("dash.settings.email_change_note")}</p>
                    <div className="flex flex-wrap gap-2">
                      <Button
                        type="submit"
                        size="sm"
                        variant="outline"
                        disabled={requestingEmail || !emailValid || !emailsMatch}
                      >
                        {requestingEmail ? <Loader2 className="h-4 w-4 animate-spin" /> : <Mail className="h-4 w-4" />}
                        {t("dash.settings.email_change_send")}
                      </Button>
                      <Button type="button" size="sm" variant="ghost" onClick={cancelEmailChange}>
                        {t("dash.settings.cancel")}
                      </Button>
                    </div>
                  </form>
                ) : (
                  <button
                    type="button"
                    onClick={startEmailChange}
                    className="inline-flex min-h-11 items-center gap-1.5 text-sm font-medium text-accent-cyan hover:underline sm:min-h-0"
                  >
                    <Mail className="h-4 w-4" aria-hidden />
                    {t("dash.settings.email_change_start")}
                  </button>
                )}
              </div>
              {/* Account type, address, business profile and hosting live on
                  the Account & hosting tab. Billing is in the
                  main navigation. This tab is the profile alone. */}
            </div>
          </SettingsSection>
        </StaggerItem>

        <StaggerItem>
          <SettingsSection
            icon={Bell}
            title={t("dash.settings.notifications")}
            description="Control how we reach you"
            accent="gold"
          >
            <div className="space-y-4">
              <SettingsToggleRow
                title={t("dash.settings.email_notif")}
                description={t("dash.settings.email_notif_desc")}
                enabled={notifications}
                onToggle={() => setNotifications(!notifications)}
              />
              <ReceiptEmailsPreference emailOn={notifications} />
              <GpuFreeEmailsPreference emailOn={notifications} />
              <ProductUpdatesPreference />
              <DesktopAppPreferences />
              <NativeDesktopPreferences />
            </div>
          </SettingsSection>
        </StaggerItem>

        <StaggerItem>
          <div className="flex justify-end">
            <Button onClick={onSave} disabled={saving || !notificationsDirty} className="w-full sm:w-auto">
              {saving ? <Loader2 className="h-4 w-4 animate-spin" /> : <Save className="h-4 w-4" />}
              {saving ? "Saving..." : t("dash.settings.save")}
            </Button>
          </div>
        </StaggerItem>
      </StaggerList>
    </SettingsTabPanel>
  );
}

// ═════════════════════���══════════════════════════════════════════════
// ── AI agent launch protection ────────────────────────────────────
// ════════════════════════════════════════════════════════��═══════════

function LaunchProtectionCard() {
  const { t } = useLocale();
  const [policy, setPolicy] = useState<api.LaunchProtection | null>(null);
  const [mode, setMode] = useState<"set" | "disable" | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [saved, setSaved] = useState(false);

  useEffect(() => {
    let current = true;
    api.fetchLaunchProtection().then((value) => {
      if (current) setPolicy(value);
    }).catch(() => {
      if (current) setError("dash.launch_protection.unavailable");
    });
    return () => { current = false; };
  }, []);

  function edit(next: typeof mode) {
    setMode(next);
    setSaved(false);
    setError("");
  }

  async function submit(event: React.FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (busy || !mode || !policy) return;
    const form = new FormData(event.currentTarget);
    const replacement = String(form.get("replacement") || "");
    if (mode === "set" && replacement !== form.get("repeat")) {
      setError("dash.launch_protection.mismatch");
      return;
    }
    setBusy(true);
    setError("");
    try {
      const updated = await api.saveLaunchProtection(mode === "set", String(form.get("current") || ""), replacement);
      setPolicy(updated);
      setMode(null);
      setSaved(true);
    } catch (cause) {
      setError(cause instanceof api.ApiError && cause.status === 429
        ? "dash.launch_protection.limited" : "dash.launch_protection.failed");
    } finally {
      setBusy(false);
    }
  }

  return (
    <SettingsSection id="launch-protection" icon={ShieldCheck} accent="violet"
      title={t("dash.launch_protection.title")} description={t("dash.launch_protection.summary")}
      badge={policy && <span className={policy.enabled ? "text-emerald-400" : "text-text-muted"}>
        {t(policy.enabled ? "dash.launch_protection.enabled" : "dash.launch_protection.off")}
      </span>}>
      {!policy && !error && <p role="status">{t("dash.launch_protection.loading")}</p>}
      {policy && !mode && (
        <div className="flex flex-wrap gap-3">
          <Button type="button" onClick={() => edit("set")} variant={policy.enabled ? "outline" : "default"}>
            {t(policy.enabled ? "dash.launch_protection.rotate" : "dash.launch_protection.enable")}
          </Button>
          {policy.enabled && <Button type="button" variant="outline" onClick={() => edit("disable")}>
            {t("dash.launch_protection.disable")}
          </Button>}
        </div>
      )}
      {policy && mode && (
        <form onSubmit={submit} className="ph-no-capture max-w-lg space-y-4" data-ph-no-capture>
          {policy.enabled && <div className="space-y-2">
            <Label htmlFor="launch-current">{t("dash.launch_protection.current")}</Label>
            <Input id="launch-current" type="password" name="current" autoComplete="off"
              required maxLength={policy.max_length} disabled={busy} />
          </div>}
          {mode === "set" ? <>
            <p className="text-sm text-text-muted">{t("dash.launch_protection.rules", {
              min: policy.min_length, max: policy.max_length,
            })}</p>
            {(["replacement", "repeat"] as const).map((field) => (
              <div key={field} className="space-y-2">
                <Label htmlFor={`launch-${field}`}>{t(field === "replacement"
                  ? "dash.launch_protection.replacement" : "dash.launch_protection.repeat")}</Label>
                <Input id={`launch-${field}`} name={field} type="password" autoComplete="new-password"
                  required minLength={policy.min_length} maxLength={policy.max_length} disabled={busy} />
              </div>
            ))}
          </> : <p className="text-sm text-amber-400">{t("dash.launch_protection.disabling")}</p>}
          <div className="flex flex-wrap gap-3">
            <Button type="submit" disabled={busy}>
              {busy && <Loader2 className="h-4 w-4 animate-spin" />}
              {t(mode === "disable" ? "dash.launch_protection.disable" : "dash.settings.save")}
            </Button>
            <Button type="button" variant="outline" disabled={busy} onClick={() => edit(null)}>
              {t("dash.settings.cancel")}
            </Button>
          </div>
        </form>
      )}
      {saved && policy && <p role="status" className="mt-3 text-sm">
        {t(policy.enabled ? "dash.launch_protection.active" : "dash.launch_protection.inactive")}
      </p>}
      {error && <p role="alert" className="mt-3 text-sm text-red-300">{t(error)}</p>}
    </SettingsSection>
  );
}

// ── Security Tab ────────────────────────────────────────────────────
function SecurityTab({
  t, currentPw, setCurrentPw, newPw, setNewPw, confirmPw, setConfirmPw,
  changingPw, onChangePassword, showPw, setShowPw, showNewPw, setShowNewPw,
  showConfirmPw, setShowConfirmPw,
  mfaEnabled, mfaMethods, smsAvailable, mfaBackupRemaining, mfaLoading,
  totpSetup, totpQrDataUrl, totpCode, setTotpCode, totpVerifying, backupCodes,
  onTotpSetup, onTotpVerify, onTotpCancel, onTotpDisable,
  smsSetup, setSmsSetup, smsPhone, setSmsPhone, smsCountryCode, setSmsCountryCode,
  smsCode, setSmsCode, smsSending, smsVerifying, smsCodeSent, setSmsCodeSent,
  onSmsSetup, onSmsVerify, onSmsDisable,
  passkeyName, setPasskeyName, passkeyRegistering, passkeyRemoving,
  onPasskeyAdd, onPasskeyDelete,
  onRegenerateBackupCodes, onDisableAllMfa,
  sessions, sessionsLoading, revokingSession, onRevokeSession,
}: {
  t: (k: string, vars?: Record<string, string>) => string;
  currentPw: string; setCurrentPw: (v: string) => void;
  newPw: string; setNewPw: (v: string) => void;
  confirmPw: string; setConfirmPw: (v: string) => void;
  changingPw: boolean; onChangePassword: () => void;
  showPw: boolean; setShowPw: (v: boolean) => void;
  showNewPw: boolean; setShowNewPw: (v: boolean) => void;
  showConfirmPw: boolean; setShowConfirmPw: (v: boolean) => void;
  mfaEnabled: boolean; mfaMethods: api.MfaMethod[]; smsAvailable: boolean;
  mfaBackupRemaining: number; mfaLoading: boolean;
  totpSetup: { secret: string; uri: string; methodId: number } | null;
  totpQrDataUrl: string | null;
  totpCode: string; setTotpCode: (v: string) => void;
  totpVerifying: boolean; backupCodes: string[] | null;
  onTotpSetup: () => void; onTotpVerify: () => void; onTotpCancel: () => void; onTotpDisable: () => void;
  smsSetup: boolean; setSmsSetup: (v: boolean) => void;
  smsPhone: string; setSmsPhone: (v: string) => void;
  smsCountryCode: string; setSmsCountryCode: (v: string) => void;
  smsCode: string; setSmsCode: (v: string) => void;
  smsSending: boolean; smsVerifying: boolean; smsCodeSent: boolean;
  setSmsCodeSent: (v: boolean) => void;
  onSmsSetup: () => void; onSmsVerify: () => void; onSmsDisable: () => void;
  passkeyName: string; setPasskeyName: (v: string) => void;
  passkeyRegistering: boolean; passkeyRemoving: number | null;
  onPasskeyAdd: () => void | Promise<boolean | void>; onPasskeyDelete: (id: number) => void;
  onRegenerateBackupCodes: () => void; onDisableAllMfa: () => void;
  sessions: api.SessionInfo[]; sessionsLoading: boolean;
  revokingSession: string | null; onRevokeSession: (p: string) => void;
}) {
  type MfaConfirm =
    | "totp-disable"
    | "sms-disable"
    | "all-mfa-disable"
    | { type: "passkey-remove"; id: number; name: string }
    | null;
  const [mfaConfirm, setMfaConfirm] = useState<MfaConfirm>(null);
  const [showBackupCodes, setShowBackupCodes] = useState(Boolean(backupCodes));
  const [passkeyOpen, setPasskeyOpen] = useState(false);
  const [passkeyNameError, setPasskeyNameError] = useState("");
  const [sessionPage, setSessionPage] = useState(1);
  const sessionPageSize = 5;
  const sessionPageCount = Math.max(1, Math.ceil(sessions.length / sessionPageSize));
  const visibleSessionPage = Math.min(sessionPage, sessionPageCount);
  const pagedSessions = sessions.slice(
    (visibleSessionPage - 1) * sessionPageSize,
    visibleSessionPage * sessionPageSize,
  );

  const newPasswordValidation = getPasswordValidation(newPw);
  const matchingPasswords = passwordsMatch(newPw, confirmPw);
  const passwordRequirements = [
    { key: "length", label: t("auth.pw_min"), satisfied: newPasswordValidation.hasValidLength },
    { key: "letter", label: t("auth.pw_rule_letter"), satisfied: newPasswordValidation.hasLetter },
    { key: "number", label: t("auth.pw_rule_number"), satisfied: newPasswordValidation.hasNumber },
    { key: "symbol", label: t("auth.pw_rule_symbol"), satisfied: newPasswordValidation.hasSupportedSymbol },
    { key: "match", label: t("auth.pw_match"), satisfied: matchingPasswords },
  ];

  const handleChangePasswordSubmit = (event: React.FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    void onChangePassword();
  };

  const handlePasskeyAddSubmit = async (event: React.FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (!passkeyName.trim()) {
      setPasskeyNameError(t("dash.settings.mfa_passkey_name_required"));
      return;
    }
    setPasskeyNameError("");
    const added = await onPasskeyAdd();
    if (added) setPasskeyOpen(false);
  };

  return (
    <SettingsTabPanel>
      <StaggerList className="space-y-5">
        <StaggerItem>
          <SettingsSection
            icon={Lock}
            title={t("dash.settings.change_pw")}
            description="Update your account password"
            accent="violet"
            highlight
          >
            <form className="space-y-4" onSubmit={handleChangePasswordSubmit}>
            <div className="space-y-2">
              <Label>{t("dash.settings.current_pw")}</Label>
              <div className="relative">
                <Input
                  type={showPw ? "text" : "password"}
                  value={currentPw}
                  onChange={(e) => setCurrentPw(e.target.value)}
                  autoComplete="current-password"
                />
                <button type="button" onClick={() => setShowPw(!showPw)} className="absolute right-3 top-1/2 -translate-y-1/2 text-text-muted hover:text-text-primary">
                  {showPw ? <EyeOff className="h-4 w-4" /> : <Eye className="h-4 w-4" />}
                </button>
              </div>
            </div>
            <div className="space-y-2">
              <Label>{t("dash.settings.new_pw")}</Label>
              <div className="relative">
                <Input
                  type={showNewPw ? "text" : "password"}
                  value={newPw}
                  onChange={(e) => setNewPw(e.target.value)}
                  placeholder={t("dash.settings.pw_min")}
                  minLength={PASSWORD_MIN_LENGTH}
                  maxLength={PASSWORD_MAX_LENGTH}
                  autoComplete="new-password"
                  className="pr-16"
                />
                {newPasswordValidation.isValid && (
                  <CheckCircle className="pointer-events-none absolute right-10 top-1/2 h-4 w-4 -translate-y-1/2 text-emerald" />
                )}
                <button type="button" onClick={() => setShowNewPw(!showNewPw)} className="absolute right-3 top-1/2 -translate-y-1/2 text-text-muted hover:text-text-primary">
                  {showNewPw ? <EyeOff className="h-4 w-4" /> : <Eye className="h-4 w-4" />}
                </button>
              </div>
            </div>
            <div className="space-y-2">
              <Label>{t("dash.settings.confirm_pw")}</Label>
              <div className="relative">
                <Input
                  type={showConfirmPw ? "text" : "password"}
                  value={confirmPw}
                  onChange={(e) => setConfirmPw(e.target.value)}
                  maxLength={PASSWORD_MAX_LENGTH}
                  autoComplete="new-password"
                  className="pr-16"
                />
                {matchingPasswords && (
                  <CheckCircle className="pointer-events-none absolute right-10 top-1/2 h-4 w-4 -translate-y-1/2 text-emerald" />
                )}
                <button type="button" onClick={() => setShowConfirmPw(!showConfirmPw)} className="absolute right-3 top-1/2 -translate-y-1/2 text-text-muted hover:text-text-primary">
                  {showConfirmPw ? <EyeOff className="h-4 w-4" /> : <Eye className="h-4 w-4" />}
                </button>
              </div>
            </div>
            <PasswordRequirements items={passwordRequirements} />
            <div className="flex justify-end">
              <Button type="submit" disabled={changingPw || !currentPw || !newPasswordValidation.isValid || !matchingPasswords}>
                {changingPw ? <><Loader2 className="h-4 w-4 animate-spin" /> Changing...</> : t("dash.settings.change_pw")}
              </Button>
            </div>
          </form>
          </SettingsSection>
        </StaggerItem>

      <StaggerItem>
        <SettingsSection
          icon={Shield}
          title={t("dash.settings.mfa_title")}
          description={t("dash.settings.mfa_desc")}
          accent="emerald"
          badge={
            mfaEnabled ? (
              <span className="flex items-center gap-1 rounded-full bg-emerald/10 px-2 py-0.5 text-[10px] font-medium text-emerald ring-1 ring-emerald/20">
                <CheckCircle className="h-3 w-3" /> {t("dash.settings.mfa_enabled")}
              </span>
            ) : undefined
          }
        >
          <div className="space-y-4">
            {/* TOTP */}
            <div className="rounded-lg border border-border/60 bg-navy-light/30 p-4 space-y-3">
              <div className="flex items-center justify-between">
                <div className="flex items-center gap-2.5">
                  <KeyRound className="h-4 w-4 text-ice-blue" />
                  <div>
                    <p className="text-sm font-medium">{t("dash.settings.mfa_totp_title")}</p>
                    <p className="text-xs text-text-muted">{t("dash.settings.mfa_totp_desc")}</p>
                  </div>
                </div>
                {mfaMethods.some((m) => m.type === "totp" && m.enabled) ? (
                  <div className="flex items-center gap-2">
                    <span className="text-xs text-emerald font-medium flex items-center gap-1">
                      <CheckCircle className="h-3 w-3" /> Active
                    </span>
                    <Button variant="outline" size="sm" onClick={() => setMfaConfirm("totp-disable")} className="text-accent-red border-accent-red/30 hover:bg-accent-red/10">
                      {t("dash.settings.mfa_disable")}
                    </Button>
                  </div>
                ) : (
                  <Button variant="outline" size="sm" onClick={onTotpSetup} disabled={mfaLoading}>
                    {mfaLoading ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : null}
                    {t("dash.settings.mfa_totp_setup")}
                  </Button>
                )}
              </div>
              {totpSetup && (
                <Dialog open onClose={onTotpCancel} title={t("dash.settings.mfa_totp_title")} description={t("dash.settings.mfa_totp_scan")}>
                <div className="space-y-3">
                  <div className="flex justify-center">
                    <div className="rounded-lg bg-white p-3">
                      {totpQrDataUrl ? (
                        /* eslint-disable-next-line @next/next/no-img-element */
                        <img src={totpQrDataUrl} alt="TOTP QR Code" width={200} height={200} className="rounded" />
                      ) : (
                        <div className="h-[200px] w-[200px] flex items-center justify-center">
                          <Loader2 className="h-6 w-6 animate-spin text-text-muted" />
                        </div>
                      )}
                    </div>
                  </div>
                  <div className="space-y-1">
                    <p className="text-xs text-text-muted">{t("dash.settings.mfa_totp_manual")}</p>
                    <div className="flex items-center gap-2">
                      <code className="flex-1 text-xs font-mono bg-background rounded px-2 py-1.5 select-all border border-border break-all">
                        {totpSetup.secret}
                      </code>
                      <button onClick={() => { navigator.clipboard.writeText(totpSetup.secret); toast.success("Copied"); }} className="text-text-muted hover:text-text-primary">
                        <Copy className="h-3.5 w-3.5" />
                      </button>
                    </div>
                  </div>
                  <div className="space-y-2">
                    <Label>{t("dash.settings.mfa_totp_verify")}</Label>
                    <div className="flex gap-2">
                      <Input autoComplete="one-time-code" inputMode="numeric"
                        value={totpCode}
                        onChange={(e) => setTotpCode(e.target.value.replace(/\D/g, "").slice(0, 6))}
                        placeholder={t("dash.settings.mfa_code_placeholder")}
                        className="font-mono w-32 text-center tracking-widest"
                        maxLength={6}
                      />
                      <Button onClick={onTotpVerify} disabled={totpVerifying || totpCode.length !== 6}>
                        {totpVerifying ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : null}
                        {t("dash.settings.mfa_verify")}
                      </Button>
                    </div>
                  </div>
                </div>
                </Dialog>
              )}
            </div>

            {/* SMS */}
            <div className="rounded-lg border border-border/60 bg-navy-light/30 p-4 space-y-3">
              <div className="flex items-center justify-between">
                <div className="flex items-center gap-2.5">
                  <MonitorSmartphone className="h-4 w-4 text-accent-gold" />
                  <div>
                    <p className="text-sm font-medium">{t("dash.settings.mfa_sms_title")}</p>
                    <p className="text-xs text-text-muted">{t("dash.settings.mfa_sms_desc")}</p>
                  </div>
                </div>
                {mfaMethods.some((m) => m.type === "sms" && m.enabled) ? (
                  <div className="flex items-center gap-2">
                    <span className="text-xs text-emerald font-medium flex items-center gap-1">
                      <CheckCircle className="h-3 w-3" /> Active
                    </span>
                    <span className="text-xs text-text-muted">
                      {mfaMethods.find((m) => m.type === "sms")?.phone_number}
                    </span>
                    <Button variant="outline" size="sm" onClick={() => setMfaConfirm("sms-disable")} className="text-accent-red border-accent-red/30 hover:bg-accent-red/10">
                      {t("dash.settings.mfa_disable")}
                    </Button>
                  </div>
                ) : smsAvailable ? (
                  <Button variant="outline" size="sm" onClick={() => setSmsSetup(true)}>
                    {t("dash.settings.mfa_sms_setup")}
                  </Button>
                ) : (
                  <span className="text-xs text-text-muted whitespace-nowrap">
                    {t("dash.settings.mfa_sms_unavailable")}
                  </span>
                )}
              </div>
              <Dialog
                open={smsSetup && !mfaMethods.some((m) => m.type === "sms" && m.enabled)}
                onClose={() => { setSmsSetup(false); setSmsCode(""); setSmsCodeSent(false); }}
                title={t("dash.settings.mfa_sms_title")}
                description={t("dash.settings.mfa_sms_desc")}
              >
                {!smsCodeSent ? (
                  <div className="space-y-2">
                    <Label>{t("dash.settings.mfa_sms_phone")}</Label>
                    <div className="flex gap-2">
                      <select
                        value={smsCountryCode}
                        onChange={(e) => setSmsCountryCode(e.target.value)}
                        className="rounded-md border border-border bg-background px-2 py-1.5 text-sm min-w-[100px]"
                      >
                        {COUNTRY_CODES.map((c) => (
                          <option key={`${c.code}-${c.name}`} value={c.code}>
                            {c.flag} {c.code}
                          </option>
                        ))}
                      </select>
                      <Input
                        type="tel"
                        value={smsPhone}
                        onChange={(e) => setSmsPhone(smsCountryCode === "+1" ? maskNanpPhone(e.target.value) : e.target.value.replace(/[^\d\s()-]/g, "").slice(0, 20))}
                        placeholder={smsCountryCode === "+1" ? "(555) 555-5555" : "5555555555"}
                        className="flex-1 font-mono"
                        autoComplete="tel-national"
                      />
                      <Button onClick={onSmsSetup} disabled={smsSending || `${smsCountryCode}${smsPhone.replace(/\D/g, "")}`.length < 8}>
                        {smsSending ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : null}
                        Send Code
                      </Button>
                    </div>
                  </div>
                ) : (
                  <div className="space-y-2">
                    <Label>{t("dash.settings.mfa_sms_verify")}</Label>
                    <div className="flex gap-2">
                      <Input autoComplete="one-time-code" inputMode="numeric"
                        value={smsCode}
                        onChange={(e) => setSmsCode(e.target.value.replace(/\D/g, "").slice(0, 6))}
                        placeholder={t("dash.settings.mfa_code_placeholder")}
                        className="font-mono w-32 text-center tracking-widest"
                        maxLength={6}
                      />
                      <Button onClick={onSmsVerify} disabled={smsVerifying || smsCode.length !== 6}>
                        {smsVerifying ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : null}
                        {t("dash.settings.mfa_verify")}
                      </Button>
                    </div>
                  </div>
                )}
              </Dialog>
            </div>

            {/* Passkeys */}
            <div className="rounded-lg border border-border/60 bg-navy-light/30 p-4 space-y-3">
              <div className="flex items-center gap-2.5">
                <Fingerprint className="h-4 w-4 text-accent-cyan" />
                <div>
                  <p className="text-sm font-medium">{t("dash.settings.mfa_passkey_title")}</p>
                  <p className="text-xs text-text-muted">{t("dash.settings.mfa_passkey_desc")}</p>
                </div>
              </div>

              {mfaMethods.filter((m) => m.type === "passkey" && m.enabled).map((pk) => (
                <div key={pk.id} className="flex items-center justify-between rounded-lg bg-surface border border-border/40 px-3 py-2.5">
                  <div className="flex items-center gap-2">
                    <Key className="h-3.5 w-3.5 text-emerald" />
                    <span className="text-sm">{pk.device_name || "Security Key"}</span>
                    <span className="text-xs text-text-muted">{new Date(pk.created_at * 1000).toLocaleDateString()}</span>
                  </div>
                  <Button
                    variant="outline" size="sm"
                    className="text-accent-red border-accent-red/30 hover:bg-accent-red/10"
                    disabled={passkeyRemoving === pk.id}
                    onClick={() => setMfaConfirm({
                      type: "passkey-remove",
                      id: pk.id,
                      name: pk.device_name || "Security Key",
                    })}
                  >
                    {passkeyRemoving === pk.id ? <Loader2 className="h-3 w-3 animate-spin" /> : <Trash2 className="h-3 w-3" />}
                  </Button>
                </div>
              ))}

              <Button
                type="button"
                variant="outline"
                size="sm"
                onClick={() => { setPasskeyNameError(""); setPasskeyOpen(true); }}
              >
                <Plus className="h-3.5 w-3.5" />
                {t("dash.settings.mfa_passkey_add")}
              </Button>
              <Dialog
                open={passkeyOpen}
                onClose={() => setPasskeyOpen(false)}
                title={t("dash.settings.mfa_passkey_title")}
                description={t("dash.settings.mfa_passkey_desc")}
              >
                <form className="space-y-3" onSubmit={handlePasskeyAddSubmit}>
                  <Label>{t("dash.settings.mfa_passkey_title")}</Label>
                  <Input
                    value={passkeyName}
                    onChange={(e) => { setPasskeyName(e.target.value); if (passkeyNameError) setPasskeyNameError(""); }}
                    placeholder={t("dash.settings.mfa_passkey_name_placeholder")}
                    autoComplete="off"
                    autoFocus
                  />
                  {passkeyNameError ? <p className="text-xs text-accent-red">{passkeyNameError}</p> : null}
                  <Button type="submit" disabled={passkeyRegistering || !passkeyName.trim()}>
                    {passkeyRegistering ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Plus className="h-3.5 w-3.5" />}
                    {passkeyRegistering ? t("dash.settings.mfa_passkey_registering") : t("dash.settings.mfa_passkey_add")}
                  </Button>
                </form>
              </Dialog>
            </div>

            {/* Backup Codes */}
            {mfaEnabled && (
              <div className="rounded-lg border border-border/60 bg-navy-light/30 p-4 space-y-3">
                <div className="flex items-center justify-between">
                  <div>
                    <p className="text-sm font-medium">{t("dash.settings.mfa_backup_title")}</p>
                    <p className="text-xs text-text-muted mt-0.5">
                      {t("dash.settings.mfa_backup_remaining", { count: String(mfaBackupRemaining) })}
                    </p>
                  </div>
                  <div className="flex items-center gap-2">
                    {backupCodes && (
                      <Button variant="outline" size="sm" onClick={() => setShowBackupCodes((visible) => !visible)}>
                        {showBackupCodes ? <EyeOff className="h-3.5 w-3.5" /> : <Eye className="h-3.5 w-3.5" />}
                        {showBackupCodes ? t("dash.settings.mfa_backup_hide") : t("dash.settings.mfa_backup_view")}
                      </Button>
                    )}
                    <Button variant="outline" size="sm" onClick={() => { setShowBackupCodes(true); onRegenerateBackupCodes(); }}>
                      {t("dash.settings.mfa_backup_regenerate")}
                    </Button>
                  </div>
                </div>
                {!backupCodes && (
                  <p className="text-xs leading-relaxed text-text-muted">
                    {t("dash.settings.mfa_backup_not_retrievable")}
                  </p>
                )}
                {backupCodes && showBackupCodes && (
                  <div className="space-y-2">
                    <p className="text-xs text-accent-gold flex items-center gap-1">
                      <AlertTriangle className="h-3 w-3" /> {t("dash.settings.mfa_backup_desc")}
                    </p>
                    <div className="grid grid-cols-2 gap-1.5 rounded-lg bg-background border border-border p-3">
                      {backupCodes.map((code, i) => (
                        <code key={i} className="text-xs font-mono text-text-primary select-all">{code}</code>
                      ))}
                    </div>
                    <div className="flex gap-2 mt-2">
                      <Button variant="outline" size="sm" className="flex-1" onClick={() => { navigator.clipboard.writeText(backupCodes.join("\n")); toast.success("Backup codes copied"); }}>
                        <Copy className="h-3.5 w-3.5 mr-2" /> Copy
                      </Button>
                      <Button variant="outline" size="sm" className="flex-1" onClick={() => {
                        const text = `Xcelsior Backup Codes\n\n${backupCodes.join("\n")}\n\nKeep these safe. Each code can only be used once.\nGenerated on: ${new Date().toLocaleDateString()}`;
                        const blob = new Blob([text], { type: "text/plain" });
                        const url = URL.createObjectURL(blob);
                        const a = document.createElement("a");
                        a.href = url;
                        a.download = "xcelsior-backup-codes.txt";
                        document.body.appendChild(a);
                        a.click();
                        document.body.removeChild(a);
                        URL.revokeObjectURL(url);
                      }}>
                        <Download className="h-3.5 w-3.5 mr-2" /> Download
                      </Button>
                    </div>
                  </div>
                )}
              </div>
            )}

            {/* Disable all MFA */}
            {mfaEnabled && (
              <div className="pt-3 border-t border-border/60">
                <Button variant="outline" size="sm" onClick={() => setMfaConfirm("all-mfa-disable")} className="text-accent-red border-accent-red/30 hover:bg-accent-red/10">
                  <AlertTriangle className="h-3.5 w-3.5" /> {t("dash.settings.mfa_disable_all")}
                </Button>
              </div>
            )}
          </div>
        </SettingsSection>
      </StaggerItem>

      <StaggerItem>
        <SettingsSection
          icon={Globe}
          title={t("dash.settings.sessions_title")}
          description={t("dash.settings.sessions_desc")}
          accent="cyan"
        >
          <div className="space-y-3">
            {sessionsLoading ? (
              <div className="flex items-center justify-center py-6"><Loader2 className="h-5 w-5 animate-spin text-text-muted" /></div>
            ) : sessions.length === 0 ? (
              <p className="text-sm text-text-muted">{t("dash.settings.sessions_none")}</p>
            ) : (
              pagedSessions.map((s) => {
                const ua = s.user_agent || "";
                const browser = ua.match(/Chrome|Firefox|Safari|Edge|Opera/)?.[0] || "Unknown browser";
                const os = ua.match(/Windows|Mac OS|Linux|Android|iOS/)?.[0] || "Unknown OS";
                const lastActive = s.last_active ? new Date(s.last_active * 1000).toLocaleString() : "--";
                return (
                  <div key={s.token_prefix} className="flex items-center justify-between rounded-lg border border-border/60 bg-navy-light/30 p-3 transition-colors hover:bg-surface-hover">
                    <div className="space-y-0.5 min-w-0 flex-1">
                      <div className="flex items-center gap-2">
                        <p className="text-sm font-medium truncate">{browser} on {os}</p>
                        {s.is_current && (
                          <span className="shrink-0 rounded-full bg-emerald/15 px-2 py-0.5 text-[10px] font-medium text-emerald ring-1 ring-emerald/20">
                            {t("dash.settings.sessions_current")}
                          </span>
                        )}
                      </div>
                      <p className="text-xs text-text-muted">
                        {s.ip_address || "Unknown IP"} · {t("dash.settings.sessions_last_active")} {lastActive}
                      </p>
                    </div>
                    {!s.is_current && (
                      <Button variant="outline" size="sm" className="ml-3 shrink-0 text-accent-red border-accent-red/30 hover:bg-accent-red/10" onClick={() => onRevokeSession(s.token_prefix)} disabled={revokingSession === s.token_prefix}>
                        {revokingSession === s.token_prefix ? <Loader2 className="h-3 w-3 animate-spin" /> : t("dash.settings.sessions_revoke")}
                      </Button>
                    )}
                  </div>
                );
              })
            )}
            {sessions.length > sessionPageSize && (
              <div className="flex items-center justify-between border-t border-border/50 pt-3">
                <p className="text-xs text-text-muted">
                  {t("dash.settings.pagination", { page: String(visibleSessionPage), pages: String(sessionPageCount) })}
                </p>
                <div className="flex items-center gap-2">
                  <Button
                    variant="outline"
                    size="sm"
                    onClick={() => setSessionPage((current) => Math.max(1, current - 1))}
                    disabled={visibleSessionPage === 1}
                    aria-label={t("dash.settings.previous_page")}
                  >
                    <ChevronLeft className="h-3.5 w-3.5" />
                  </Button>
                  <Button
                    variant="outline"
                    size="sm"
                    onClick={() => setSessionPage((current) => Math.min(sessionPageCount, current + 1))}
                    disabled={visibleSessionPage === sessionPageCount}
                    aria-label={t("dash.settings.next_page")}
                  >
                    <ChevronRight className="h-3.5 w-3.5" />
                  </Button>
                </div>
              </div>
            )}
          </div>
        </SettingsSection>
      </StaggerItem>

      <TrustedBrowsersCard />

      <ConfirmDialog
        open={mfaConfirm === "totp-disable"}
        title="Disable authenticator app?"
        description="You will no longer be able to sign in with your authenticator app until you set it up again."
        confirmLabel="Disable"
        cancelLabel={t("common.cancel")}
        variant="danger"
        onConfirm={() => { setMfaConfirm(null); onTotpDisable(); }}
        onCancel={() => setMfaConfirm(null)}
      />
      <ConfirmDialog
        open={mfaConfirm === "sms-disable"}
        title="Disable SMS verification?"
        description="You will no longer receive verification codes by text message until you set it up again."
        confirmLabel="Disable"
        cancelLabel={t("common.cancel")}
        variant="danger"
        onConfirm={() => { setMfaConfirm(null); onSmsDisable(); }}
        onCancel={() => setMfaConfirm(null)}
      />
      <ConfirmDialog
        open={mfaConfirm === "all-mfa-disable"}
        title="Disable all two-factor authentication?"
        description="This will remove all 2FA methods and backup codes from your account."
        confirmLabel="Disable all"
        cancelLabel={t("common.cancel")}
        variant="danger"
        onConfirm={() => { setMfaConfirm(null); onDisableAllMfa(); }}
        onCancel={() => setMfaConfirm(null)}
      />
      <ConfirmDialog
        open={mfaConfirm !== null && typeof mfaConfirm === "object" && mfaConfirm.type === "passkey-remove"}
        title="Remove passkey?"
        description={
          mfaConfirm && typeof mfaConfirm === "object"
            ? t("dash.settings.mfa_passkey_remove_desc", { name: mfaConfirm.name })
            : ""
        }
        confirmLabel="Remove"
        cancelLabel={t("common.cancel")}
        variant="danger"
        onConfirm={() => {
          if (mfaConfirm && typeof mfaConfirm === "object") onPasskeyDelete(mfaConfirm.id);
          setMfaConfirm(null);
        }}
        onCancel={() => setMfaConfirm(null)}
      />
      </StaggerList>
    </SettingsTabPanel>
  );
}

// ═════��══════════════════════════════════════════════════════════════
// ── API Keys Tab ────────────────────────────────────────────────────
// ═══════════════════════════════��════════════════════════════════════

function ApiKeysTab({
  t, team, oauthClients, onOAuthClientsChange,
  sshPubKey, generatingSsh, userSshKeys,
  newSshKeyName, setNewSshKeyName, newSshKeyValue, setNewSshKeyValue,
  addingSshKey, onGenerateSsh, onAddSshKey, onDeleteSshKey,
  canManagePlatformKey,
}: {
  t: (k: string) => string;
  team: import("@/lib/team-context").TeamContext;
  oauthClients: OAuthClientInfo[];
  onOAuthClientsChange: (clients: OAuthClientInfo[]) => void;
  sshPubKey: string; generatingSsh: boolean; userSshKeys: UserSshKey[];
  newSshKeyName: string; setNewSshKeyName: (v: string) => void;
  newSshKeyValue: string; setNewSshKeyValue: (v: string) => void;
  addingSshKey: boolean; onGenerateSsh: () => void; onAddSshKey: () => void;
  onDeleteSshKey: (id: string) => void;
  canManagePlatformKey: boolean;
}) {
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [showPlatformKey, setShowPlatformKey] = useState(false);

  const copyWithFeedback = async (text: string, id: string) => {
    await navigator.clipboard.writeText(text);
    setCopiedId(id);
    window.setTimeout(() => setCopiedId(null), 2000);
  };

  return (
    <SettingsTabPanel>
      <StaggerList className="space-y-5">
        <StaggerItem>
          <TeamContextBanner team={team} variant="general" />
        </StaggerItem>

        <StaggerItem>
          <OAuthClientManager clients={oauthClients} onClientsChange={onOAuthClientsChange} team={team} />
        </StaggerItem>

        <StaggerItem>
          <SettingsSection
            icon={Terminal}
            title={t("dash.settings.ssh_keys")}
            description={t("dash.settings.ssh_desc")}
            accent="emerald"
            badge={
              userSshKeys.length > 0 ? (
                <span className="rounded-full bg-emerald/10 px-2 py-0.5 text-[10px] font-medium text-emerald ring-1 ring-emerald/20">
                  {userSshKeys.length} key{userSshKeys.length !== 1 ? "s" : ""}
                </span>
              ) : undefined
            }
          >
            <div className="space-y-6">
            {/* Your SSH Keys */}
            <div className="space-y-3">
              <p className="text-xs font-medium text-text-muted uppercase tracking-wider">Your SSH Public Keys</p>
              <p className="text-xs text-text-muted">
                Add your SSH public keys for secure access to GPU hosts. Paste the contents of your{" "}
                <code className="rounded bg-background px-1 font-mono text-text-primary">~/.ssh/id_ed25519.pub</code> or{" "}
                <code className="rounded bg-background px-1 font-mono text-text-primary">~/.ssh/id_rsa.pub</code> file.
              </p>

              <div className="rounded-lg border border-dashed border-border/80 bg-navy-light/20 p-4 space-y-3">
                <Input autoComplete="off" placeholder="Key name (e.g. Work Laptop, Home Desktop)" value={newSshKeyName} onChange={(e) => setNewSshKeyName(e.target.value)} />
                <textarea autoComplete="off" autoCapitalize="none" autoCorrect="off" spellCheck={false}
                  className="w-full rounded-md border border-border bg-background px-3 py-2 font-mono text-xs placeholder:text-text-muted min-h-[80px] resize-y focus:outline-none focus:ring-2 focus:ring-ring transition-shadow"
                  placeholder="ssh-ed25519 AAAA... user@host"
                  value={newSshKeyValue}
                  onChange={(e) => setNewSshKeyValue(e.target.value)}
                />
                <Button variant="outline" size="sm" onClick={onAddSshKey} disabled={addingSshKey || !newSshKeyValue.trim()}>
                  {addingSshKey ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Plus className="h-3.5 w-3.5" />}
                  Add SSH Key
                </Button>
              </div>

              {userSshKeys.length > 0 && (
                <div className="space-y-2">
                  {userSshKeys.map((k) => (
                    <SshKeyCard
                      key={k.id}
                      keyData={k}
                      onDelete={onDeleteSshKey}
                      copiedId={copiedId}
                      onCopy={copyWithFeedback}
                    />
                  ))}
                </div>
              )}
            </div>

            {/* Platform SSH Key */}
            <div className="space-y-3 border-t border-border/60 pt-5">
              <div className="flex items-center gap-2">
                <p className="text-xs font-medium text-text-muted uppercase tracking-wider">Platform SSH Key</p>
                {sshPubKey && (
                  <span className="rounded-full bg-emerald/10 px-2 py-0.5 text-[10px] font-medium text-emerald ring-1 ring-emerald/20">
                    Generated
                  </span>
                )}
              </div>
              <p className="text-xs text-text-muted">Generate a platform keypair for infrastructure access.</p>
              {sshPubKey ? (
                <div className="rounded-lg border border-border/60 bg-navy-light/30 p-3">
                  <div className="flex items-center gap-2">
                    <div className="flex-1 min-w-0 rounded-lg bg-background/80 border border-border/40 px-3 py-2">
                      <code className="font-mono text-xs break-all block max-h-20 overflow-y-auto">
                        {showPlatformKey ? sshPubKey : sshPubKey.slice(0, 24) + " *** " + sshPubKey.slice(-16)}
                      </code>
                    </div>
                    <div className="flex flex-col gap-1 shrink-0">
                      <button
                        onClick={() => setShowPlatformKey(!showPlatformKey)}
                        className="flex h-8 w-8 items-center justify-center rounded-lg text-text-muted hover:text-text-primary hover:bg-surface-hover transition-colors"
                        title={showPlatformKey ? "Hide" : "Reveal"}
                      >
                        {showPlatformKey ? <EyeOff className="h-3.5 w-3.5" /> : <Eye className="h-3.5 w-3.5" />}
                      </button>
                      <button
                        onClick={() => copyWithFeedback(sshPubKey, "platform")}
                        className={cn(
                          "flex h-8 w-8 items-center justify-center rounded-lg transition-colors",
                          copiedId === "platform" ? "text-emerald bg-emerald/10" : "text-text-muted hover:text-text-primary hover:bg-surface-hover",
                        )}
                        title="Copy"
                      >
                        {copiedId === "platform" ? <CheckCircle className="h-3.5 w-3.5" /> : <Copy className="h-3.5 w-3.5" />}
                      </button>
                    </div>
                  </div>
                  <p className="text-xs text-text-muted mt-2">{t("dash.settings.ssh_note")}</p>
                </div>
              ) : (
                <div className="flex flex-col items-center justify-center py-6 text-center rounded-lg border border-dashed border-border/60 bg-navy-light/10">
                  <Terminal className="h-5 w-5 text-text-muted mb-2" />
                  <p className="text-sm text-text-muted">No platform keypair generated yet</p>
                </div>
              )}
              {/* Admin only, matching the route. This generates the *platform's*
                  key for reaching provider hosts, not the user's own — the
                  section labels it "platform" and masks it for that reason.
                  `POST /ssh/keygen` now requires admin, so showing this to
                  everyone would offer a button that answers 403, which is how a
                  guard gets reverted instead of respected. */}
              {canManagePlatformKey ? (
                <Button variant="outline" size="sm" onClick={onGenerateSsh} disabled={generatingSsh}>
                  {generatingSsh ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Plus className="h-3.5 w-3.5" />}
                  {sshPubKey ? t("dash.settings.regen_keypair") : t("dash.settings.gen_keypair")}
                </Button>
              ) : null}
            </div>
            </div>
          </SettingsSection>
        </StaggerItem>
      </StaggerList>
    </SettingsTabPanel>
  );
}

/** Individual SSH key card with reveal/copy/delete */
function SshKeyCard({
  keyData, onDelete, copiedId, onCopy,
}: {
  keyData: UserSshKey;
  onDelete: (id: string) => void;
  copiedId: string | null;
  onCopy: (text: string, id: string) => void;
}) {
  const [revealed, setRevealed] = useState(false);

  return (
    <div className="group rounded-lg border border-border/60 bg-navy-light/30 overflow-hidden transition-all hover:border-border hover:bg-surface-hover">
      <div className="flex items-center gap-3 p-3">
        <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg bg-emerald/8 ring-1 ring-emerald/15">
          <Terminal className="h-4 w-4 text-emerald" />
        </div>
        <div className="min-w-0 flex-1">
          <p className="text-sm font-medium truncate">{keyData.name}</p>
          <div className="flex items-center gap-1.5 mt-0.5">
            <code className="text-xs text-text-muted font-mono truncate">
              {revealed ? keyData.fingerprint : keyData.fingerprint.slice(0, 12) + "***" + keyData.fingerprint.slice(-6)}
            </code>
            <button
              onClick={() => setRevealed(!revealed)}
              className="shrink-0 text-text-muted hover:text-text-secondary transition-colors"
              title={revealed ? "Hide" : "Reveal"}
            >
              {revealed ? <EyeOff className="h-3 w-3" /> : <Eye className="h-3 w-3" />}
            </button>
          </div>
        </div>
        <div className="flex shrink-0 items-center gap-1 opacity-60 group-hover:opacity-100 transition-opacity">
          <button
            onClick={() => onCopy(keyData.fingerprint, keyData.id)}
            className={cn(
              "flex h-8 w-8 items-center justify-center rounded-lg transition-colors",
              copiedId === keyData.id ? "text-emerald bg-emerald/10" : "text-text-muted hover:text-text-primary hover:bg-surface-hover",
            )}
            title="Copy fingerprint"
          >
            {copiedId === keyData.id ? <CheckCircle className="h-3.5 w-3.5" /> : <Copy className="h-3.5 w-3.5" />}
          </button>
          <button
            onClick={() => onDelete(keyData.id)}
            className="flex h-8 w-8 items-center justify-center rounded-lg text-text-muted hover:text-accent-red hover:bg-accent-red/10 transition-colors"
            title="Remove key"
          >
            <Trash2 className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>
    </div>
  );
}

// ═════════════════════════════════════���══════════════════════════════
// ── Team Tab ────────────────────────────────────────────────────────
// ══════════════════════════════════��═════════════════════════════════

function TeamTab({
  t, email, teams, activeTeam, teamMembers,
  newTeamName, setNewTeamName, inviteEmail, setInviteEmail,
  inviteRole, setInviteRole, creatingTeam, inviting,
  removeTarget, setRemoveTarget, deletingTeam,
  deleteTeamConfirm, setDeleteTeamConfirm,
  onViewTeam, onCreateTeam, onInvite, onRemoveMember,
  onDeleteTeam, onRoleChange,
}: {
  t: (k: string, vars?: Record<string, string>) => string;
  email: string;
  teams: TeamInfo[]; activeTeam: TeamInfo | null; teamMembers: TeamMember[];
  newTeamName: string; setNewTeamName: (v: string) => void;
  inviteEmail: string; setInviteEmail: (v: string) => void;
  inviteRole: string; setInviteRole: (v: string) => void;
  creatingTeam: boolean; inviting: boolean;
  removeTarget: string | null; setRemoveTarget: (v: string | null) => void;
  deletingTeam: boolean;
  deleteTeamConfirm: boolean; setDeleteTeamConfirm: (v: boolean) => void;
  onViewTeam: (t: TeamInfo) => void;
  onCreateTeam: () => void;
  onInvite: () => void; onRemoveMember: (e: string) => void;
  onDeleteTeam: () => void; onRoleChange: (e: string, r: string) => void;
}) {
  return (
    <SettingsTabPanel>
      <StaggerList className="space-y-5">
        <StaggerItem>
          <SettingsSection
            icon={Users}
            title={t("dash.settings.team")}
            description={t("dash.settings.team_desc")}
            accent="emerald"
            highlight
            className="scroll-mt-6"
          >
            <div id="team" className="space-y-4">
            {teams.length === 0 ? (
              <div className="space-y-3">
                <p className="text-sm text-text-muted">{t("dash.settings.team_none")}</p>
                <div className="flex gap-2">
                  <Input placeholder={t("dash.settings.team_name_placeholder")} value={newTeamName} onChange={(e) => setNewTeamName(e.target.value)} className="flex-1" />
                  <Button variant="outline" size="sm" onClick={onCreateTeam} disabled={!newTeamName.trim() || creatingTeam}>
                    {creatingTeam ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Plus className="h-3.5 w-3.5" />}
                    {t("dash.settings.team_create")}
                  </Button>
                </div>
              </div>
            ) : (
              <>
                {/* No "Active workspace" block: the top bar's switcher is the one
                    place the workspace is shown and changed. Someone in more than
                    one team picks which to manage here, without switching. */}
                {teams.length > 1 && (
                  <div className="space-y-2">
                    <Label htmlFor="settings-team-manage">{t("dash.settings.team_manage")}</Label>
                    <Select
                      id="settings-team-manage"
                      value={activeTeam?.team_id || ""}
                      onChange={(e) => {
                        const next = teams.find((team) => team.team_id === e.target.value);
                        if (next) onViewTeam(next);
                      }}
                    >
                      {teams.map((team) => (
                        <option key={team.team_id} value={team.team_id}>{team.name}</option>
                      ))}
                    </Select>
                  </div>
                )}

                {activeTeam && (
                  <div className="space-y-4">
                    <div className="flex items-center justify-between rounded-lg border border-border/60 bg-navy-light/30 p-3">
                      <div>
                        <p className="text-sm font-medium">{activeTeam.name}</p>
                        <p className="text-xs text-text-muted">
                          {teamMembers.length}/{activeTeam.max_members} members
                        </p>
                      </div>
                      <div className="flex items-center gap-2">
                        <span className="text-xs font-mono text-text-muted">{activeTeam.team_id}</span>
                        {activeTeam.owner_email === email && (
                          <Button variant="ghost" size="sm" onClick={() => setDeleteTeamConfirm(true)} className="text-accent-red hover:text-accent-red" title="Delete team">
                            <Trash2 className="h-3.5 w-3.5" />
                          </Button>
                        )}
                      </div>
                    </div>

                    {/* Members */}
                    <div className="space-y-2">
                      <p className="text-xs font-medium text-text-muted uppercase tracking-wider">{t("dash.settings.team_members")}</p>
                      {teamMembers.map((m) => {
                        const isOwner = m.email === activeTeam.owner_email;
                        const iAmAdmin = teamMembers.find((x) => x.email === email)?.role === "admin";
                        return (
                          <div key={m.email} className="flex items-center justify-between rounded-lg border border-border/60 bg-navy-light/30 p-3 transition-colors hover:bg-surface-hover">
                            <div className="flex items-center gap-3">
                              <div className="flex h-8 w-8 items-center justify-center rounded-full bg-accent-cyan/15 text-xs font-bold text-accent-cyan ring-1 ring-accent-cyan/20">
                                {m.email.charAt(0).toUpperCase()}
                              </div>
                              <div>
                                <p className="text-sm">{m.email}{isOwner && <span className="ml-1.5 text-[10px] text-accent-gold font-medium">{t("dash.settings.team_owner_badge")}</span>}</p>
                                {iAmAdmin && !isOwner ? (
                                  <Select value={m.role} onChange={(e) => onRoleChange(m.email, e.target.value)} className="mt-0.5 h-6 w-24 text-xs py-0">
                                    <option value="admin">{t("dash.settings.team_role_admin")}</option>
                                    <option value="member">{t("dash.settings.team_role_member")}</option>
                                    <option value="viewer">{t("dash.settings.team_role_viewer")}</option>
                                  </Select>
                                ) : (
                                  <p className="text-xs text-text-muted capitalize">{m.role}</p>
                                )}
                              </div>
                            </div>
                            {iAmAdmin && m.email !== email && !isOwner && (
                              <Button variant="ghost" size="sm" onClick={() => setRemoveTarget(m.email)} className="text-accent-red hover:text-accent-red">
                                <UserMinus className="h-3.5 w-3.5" />
                              </Button>
                            )}
                          </div>
                        );
                      })}
                    </div>

                    {/* Invite */}
                    <div className="flex gap-2">
                      <Input type="email" autoComplete="email" placeholder={t("dash.settings.team_invite_email")} value={inviteEmail} onChange={(e) => setInviteEmail(e.target.value)} className="flex-1" />
                      <Select value={inviteRole} onChange={(e) => setInviteRole(e.target.value)} className="w-28">
                        <option value="member">{t("dash.settings.team_role_member")}</option>
                        <option value="admin">{t("dash.settings.team_role_admin")}</option>
                        <option value="viewer">{t("dash.settings.team_role_viewer")}</option>
                      </Select>
                      <Button variant="outline" size="sm" onClick={onInvite} disabled={!inviteEmail.trim() || inviting}>
                        {inviting ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <UserPlus className="h-3.5 w-3.5" />}
                        {t("dash.settings.team_invite")}
                      </Button>
                    </div>
                  </div>
                )}
              </>
            )}
            </div>
          </SettingsSection>
        </StaggerItem>

      <ConfirmDialog
        open={removeTarget !== null}
        title={t("dash.settings.remove_member_title")}
        description={t("dash.settings.remove_member_desc", { email: removeTarget || "" })}
        confirmLabel={t("dash.settings.remove_member_confirm")}
        cancelLabel={t("common.cancel")}
        variant="danger"
        onConfirm={() => removeTarget && onRemoveMember(removeTarget)}
        onCancel={() => setRemoveTarget(null)}
      />
      <ConfirmDialog
        open={deleteTeamConfirm}
        title={t("dash.settings.team_delete_title")}
        description={t("dash.settings.team_delete_desc", { name: activeTeam?.name || "" })}
        confirmLabel={deletingTeam ? t("dash.settings.team_deleteing") : t("dash.settings.team_delete_confirm")}
        cancelLabel={t("common.cancel")}
        variant="danger"
        onConfirm={onDeleteTeam}
        onCancel={() => setDeleteTeamConfirm(false)}
      />
      </StaggerList>
    </SettingsTabPanel>
  );
}

// ═════════════════════════════════��══════════════════════════════════
// ── Privacy Tab ─────────────────────────────────────────────────────
// ══════════════════════════��═════════════════════════════���═══════════

function PrivacyTab({
  t, consentTypes, consentLabels, hasConsent, toggleConsent,
  deleteConfirm, setDeleteConfirm, deleting, onDeleteAccount, userId,
}: {
  t: (k: string) => string;
  consentTypes: string[];
  consentLabels: Record<string, { label: string; desc: string }>;
  hasConsent: (type: string) => boolean;
  toggleConsent: (type: string) => void;
  deleteConfirm: string; setDeleteConfirm: (v: string) => void;
  deleting: boolean; onDeleteAccount: () => void;
  userId: string;
}) {
  const [exportConfirmOpen, setExportConfirmOpen] = useState(false);
  const [exporting, setExporting] = useState(false);

  const handleExport = async () => {
    setExporting(true);
    try {
      const now = Math.floor(Date.now() / 1000);
      const blob = await api.downloadInvoice(userId, "csv", now - 365 * 86400, now);
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = "xcelsior-data-export.csv";
      a.click();
      URL.revokeObjectURL(url);
      toast.success("Data exported");
    } catch {
      toast.error("Export failed");
    } finally {
      setExporting(false);
      setExportConfirmOpen(false);
    }
  };
  return (
    <SettingsTabPanel>
      <StaggerList className="space-y-5">
        <StaggerItem>
          <SettingsSection
            icon={ShieldCheck}
            title={t("dash.settings.privacy_title")}
            description={t("dash.settings.privacy_desc")}
            accent="cyan"
            highlight
          >
            <div className="space-y-3">
            {consentTypes.map((type) => {
              const info = consentLabels[type];
              const enabled = hasConsent(type);
              return (
                <SettingsToggleRow
                  key={type}
                  title={info?.label || type}
                  description={info?.desc || ""}
                  enabled={enabled}
                  onToggle={() => toggleConsent(type)}
                />
              );
            })}
            </div>
          </SettingsSection>
        </StaggerItem>

        <StaggerItem>
          <SettingsSection
            icon={Trash2}
            title="Danger Zone"
            description="Export your data or permanently delete your account"
            accent="red"
          >
            <div className="space-y-4">
            <div className="flex items-center justify-between rounded-lg border border-border/60 bg-navy-light/30 p-3">
              <div>
                <p className="text-sm font-medium">Export Data</p>
                <p className="text-xs text-text-secondary">Download all your billing data as CSV</p>
              </div>
              <Button variant="outline" size="sm" onClick={() => setExportConfirmOpen(true)} disabled={exporting}>
                {exporting ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Download className="h-3.5 w-3.5" />}
                Export
              </Button>
            </div>

            <div className="rounded-lg border border-accent-red/30 bg-accent-red/5 p-4">
              <p className="text-sm font-medium text-accent-red mb-2">Delete Account</p>
              <p className="text-xs text-text-secondary mb-3">
                This starts permanent deletion across Xcelsior&apos;s data stores.
                You&apos;ll receive a tracking receipt; legally retained records and
                held artifacts remain clearly identified until their retention ends.
              </p>
              <div className="flex gap-2">
                <Input autoComplete="off" autoCapitalize="none" autoCorrect="off" spellCheck={false}
                  placeholder='Type "DELETE" to confirm'
                  value={deleteConfirm}
                  onChange={(e) => setDeleteConfirm(e.target.value)}
                  className="flex-1"
                />
                <Button
                  variant="outline"
                  onClick={onDeleteAccount}
                  disabled={deleteConfirm !== "DELETE" || deleting}
                  className="text-accent-red border-accent-red/30 hover:bg-accent-red/10"
                >
                  {deleting ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Trash2 className="h-3.5 w-3.5" />}
                  Start deletion
                </Button>
              </div>
            </div>
            </div>
          </SettingsSection>
        </StaggerItem>

      <ConfirmDialog
        open={exportConfirmOpen}
        title="Export billing data?"
        description="Download all your billing data from the last 12 months as a CSV file."
        confirmLabel="Export"
        cancelLabel={t("common.cancel")}
        onConfirm={handleExport}
        onCancel={() => setExportConfirmOpen(false)}
      />
      </StaggerList>
    </SettingsTabPanel>
  );
}
