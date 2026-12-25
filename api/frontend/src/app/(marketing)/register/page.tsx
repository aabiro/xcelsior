"use client";

import { Suspense, useEffect, useState } from "react";
import Link from "next/link";
import { useRouter, useSearchParams } from "next/navigation";
import { CheckCircle, Eye, EyeOff, Mail } from "lucide-react";
import { PasswordRequirements } from "@/components/auth/password-requirements";
import { SiteAuthAlert, SiteAuthCard, SiteAuthDivider, SiteAuthHeader } from "@/components/marketing/SiteAuthShell";
import { Dialog } from "@/components/ui/dialog";
import { ProviderLogo } from "@/components/ui/provider-logo";
import { PrivacyContent } from "../privacy/content";
import { TermsContent } from "../terms/content";
import {
  normalizeAuthRedirectPath,
  oauthInitiate,
  register as apiRegister,
  resendVerification,
  usernameRefusalReason,
} from "@/lib/api";
import { UsernameHint, useUsernameCheck, useUsernameReasonText } from "@/components/profile/username-check";
import { useAuth } from "@/lib/auth";
import { useLocale } from "@/lib/locale";
import { emailUsesSso, useOAuthSignIn } from "@/lib/use-oauth-providers";
import {
  PASSWORD_MAX_LENGTH,
  PASSWORD_MIN_LENGTH,
  getPasswordValidation,
  passwordsMatch,
} from "@/lib/password-validation";
import posthog from "posthog-js";


function RegisterPageContent() {
  const { providers: oauthProviders, ssoDomains } = useOAuthSignIn();
  const router = useRouter();
  const searchParams = useSearchParams();
  const { user, loading: authLoading, login } = useAuth();
  const { t } = useLocale();
  const redirectTarget = normalizeAuthRedirectPath(searchParams.get("redirect"), "/dashboard");
  const inviteToken = searchParams.get("invite") ?? "";
  const [name, setName] = useState("");
  const [username, setUsername] = useState("");
  const [email, setEmail] = useState(searchParams.get("email") ?? "");
  const [password, setPassword] = useState("");
  const [confirmPassword, setConfirmPassword] = useState("");
  const [showPw, setShowPw] = useState(false);
  const [showConfirmPw, setShowConfirmPw] = useState(false);
  const [agreedToTerms, setAgreedToTerms] = useState(false);
  // The documents open over the form: leaving the page would clear what was typed.
  const [legalDoc, setLegalDoc] = useState<"terms" | "privacy" | null>(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);
  const [verificationSent, setVerificationSent] = useState(false);
  const [resending, setResending] = useState(false);
  const [resendSuccess, setResendSuccess] = useState(false);
  const passwordValidation = getPasswordValidation(password);
  const matchingPasswords = passwordsMatch(password, confirmPassword);
  const usernameCheck = useUsernameCheck(username);
  const usernameReasonText = useUsernameReasonText();
  // The server decides what a handle may be; submit waits for its yes.
  const usernameReady = usernameCheck.status === "available";
  const canSubmit =
    Boolean(email) && usernameReady && passwordValidation.isValid && matchingPasswords && agreedToTerms;
  const passwordRequirements = [
    { key: "length", label: t("auth.pw_min"), satisfied: passwordValidation.hasValidLength },
    { key: "letter", label: t("auth.pw_rule_letter"), satisfied: passwordValidation.hasLetter },
    { key: "number", label: t("auth.pw_rule_number"), satisfied: passwordValidation.hasNumber },
    { key: "symbol", label: t("auth.pw_rule_symbol"), satisfied: passwordValidation.hasSupportedSymbol },
    { key: "match", label: t("auth.pw_match"), satisfied: matchingPasswords },
  ];

  async function completeBrowserLogin() {
    await login().catch(() => {});
    if (inviteToken) {
      router.replace(`/accept-invite?token=${encodeURIComponent(inviteToken)}`);
    } else {
      router.replace(`/onboarding/account?redirect=${encodeURIComponent(redirectTarget)}`);
    }
  }

  async function handleRegister(e: React.FormEvent) {
    e.preventDefault();
    if (!passwordValidation.isValid || !matchingPasswords) {
      setError(password !== confirmPassword ? t("auth.reset_mismatch") : t("auth.pw_policy_error"));
      return;
    }
    if (!agreedToTerms) {
      setError(t("auth.register_agree_error"));
      return;
    }
    if (!usernameReady) {
      setError(
        usernameCheck.status === "unavailable"
          ? usernameReasonText(usernameCheck.result.reason)
          : t("auth.username.claim_title"),
      );
      return;
    }
    setError("");
    setLoading(true);
    try {
      if (emailUsesSso(email, ssoDomains) && oauthProviders.includes("okta")) {
        await handleOAuth("okta", email);
        return;
      }
      const res = await apiRegister(email, password, name || undefined, username.trim());
      if (res.email_verification_required) {
        posthog.capture("user_registered", {
          method: "email",
          email_verification_required: true,
          has_name: Boolean(name),
          has_invite: Boolean(inviteToken),
        });
        setVerificationSent(true);
        return;
      }
      posthog.capture("user_registered", {
        method: "email",
        email_verification_required: false,
        has_name: Boolean(name),
        has_invite: Boolean(inviteToken),
      });
      await completeBrowserLogin();
    } catch (err) {
      const reason = usernameRefusalReason(err);
      if (reason) {
        // Someone took the handle between the check and the submit.
        setError(usernameReasonText(reason));
        return;
      }
      posthog.captureException(err instanceof Error ? err : new Error(String(err)));
      setError(err instanceof Error ? err.message : "Registration failed");
    } finally {
      setLoading(false);
    }
  }

  async function handleResend() {
    setResending(true);
    setResendSuccess(false);
    try {
      await resendVerification(email);
      setResendSuccess(true);
    } catch {
      // silent, don't reveal if email exists
    } finally {
      setResending(false);
    }
  }

  async function handleOAuth(provider: string, loginHint?: string) {
    posthog.capture("oauth_initiated", { provider, context: "register" });
    try {
      const res = await oauthInitiate(provider, redirectTarget, loginHint);
      window.location.href = res.auth_url;
    } catch (err) {
      posthog.captureException(err instanceof Error ? err : new Error(String(err)));
      setError(err instanceof Error ? err.message : "OAuth failed");
    }
  }

  useEffect(() => {
    if (authLoading || !user) return;
    router.replace(
      user.profile_complete === false
        ? `/onboarding/account?redirect=${encodeURIComponent(redirectTarget)}`
        : redirectTarget,
    );
  }, [authLoading, redirectTarget, router, user]);

  if (!authLoading && user) {
    return null;
  }

  if (verificationSent) {
    return (
      <SiteAuthCard>
        <div className="site-auth-section site-auth-stack">
          <SiteAuthHeader
            title={t("auth.verify_check_email")}
            subtitle={
              <>
                {t("auth.verify_sent_to")} <span className="site-auth-emphasis">{email}</span>
              </>
            }
          />
          <div className="site-auth-status-icon" data-tone="info" style={{ margin: "0 auto" }}>
            <Mail className="h-7 w-7" />
          </div>
          <p className="site-auth-footer" style={{ marginTop: 0 }}>{t("auth.verify_instructions")}</p>
          <div className="site-auth-actions">
            <button type="button" className="site-button site-button-ghost site-auth-button" onClick={handleResend} disabled={resending}>
              {resending ? t("auth.verify_resending") : t("auth.verify_resend")}
            </button>
            {resendSuccess ? <SiteAuthAlert tone="success">{t("auth.verify_resent")}</SiteAuthAlert> : null}
          </div>
          <p className="site-auth-footer">
            {t("auth.register_signin")} <Link href="/login" className="site-auth-link">{t("auth.register_signin_link")}</Link>
          </p>
        </div>
      </SiteAuthCard>
    );
  }

  return (
    <SiteAuthCard>
      <SiteAuthHeader title={t("auth.register_title")} subtitle={t("auth.register_subtitle")} />
      <div className="site-auth-section">
        <div className="site-auth-provider-list">
          {oauthProviders.map((provider) => {
            const labels = {
              github: t("auth.github"),
              google: t("auth.google"),
              huggingface: t("auth.huggingface"),
              facebook: t("auth.facebook"),
              okta: t("auth.okta"),
            };
            return (
              <button key={provider} type="button" className="site-auth-provider" onClick={() => handleOAuth(provider)}>
                <ProviderLogo provider={provider} framed size={22} className="site-auth-provider-logo" />
                <span className="site-auth-provider-label">{labels[provider]}</span>
              </button>
            );
          })}
        </div>

        <SiteAuthDivider label={t("auth.or")} />

        <form onSubmit={handleRegister} className="site-auth-form">
          {error ? <SiteAuthAlert>{error}</SiteAuthAlert> : null}

          <label htmlFor="name" className="site-field-wrap site-auth-field-wrap">
            <span className="site-auth-label">{t("auth.name")}</span>
            <input
              id="name"
              value={name}
              onChange={(e) => setName(e.target.value)}
              placeholder={t("auth.name_placeholder")}
              autoComplete="name"
              className="site-field site-auth-field"
            />
          </label>

          <div className="site-field-wrap site-auth-field-wrap">
            <label htmlFor="username" className="site-auth-label">
              {t("auth.username.label")}
            </label>
            <input
              id="username"
              name="username"
              value={username}
              onChange={(e) => setUsername(e.target.value)}
              required
              maxLength={64}
              placeholder={t("auth.username.placeholder")}
              autoComplete="username"
              autoCapitalize="none"
              autoCorrect="off"
              spellCheck={false}
              aria-describedby="username-hint"
              aria-invalid={usernameCheck.status === "unavailable"}
              className="site-field site-auth-field"
            />
            {usernameCheck.status === "idle" ? (
              <p id="username-hint" className="text-xs text-text-muted">
                {t("auth.username.help")}
              </p>
            ) : (
              <UsernameHint id="username-hint" state={usernameCheck} onPick={setUsername} />
            )}
          </div>

          <label htmlFor="email" className="site-field-wrap site-auth-field-wrap">
            <span className="site-auth-label">{t("auth.email")}</span>
            <input
              id="email"
              type="email"
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              required
              placeholder={t("auth.email_placeholder")}
              autoComplete="email"
              className="site-field site-auth-field"
            />
          </label>

          <label htmlFor="password" className="site-field-wrap site-auth-field-wrap">
            <span className="site-auth-label">{t("auth.password")}</span>
            <div className="site-auth-input-wrap">
              <input
                id="password"
                type={showPw ? "text" : "password"}
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                required
                minLength={PASSWORD_MIN_LENGTH}
                maxLength={PASSWORD_MAX_LENGTH}
                placeholder={t("auth.pw_min")}
                autoComplete="new-password"
                className="site-field site-auth-field"
              />
              <button type="button" onClick={() => setShowPw(!showPw)} className="site-auth-input-action" tabIndex={-1}>
                {showPw ? <EyeOff className="h-4 w-4" /> : <Eye className="h-4 w-4" />}
              </button>
            </div>
          </label>

          <label htmlFor="confirm-password" className="site-field-wrap site-auth-field-wrap">
            <span className="site-auth-label">{t("auth.confirm_password")}</span>
            <div className="site-auth-input-wrap">
              <input
                id="confirm-password"
                type={showConfirmPw ? "text" : "password"}
                value={confirmPassword}
                onChange={(e) => setConfirmPassword(e.target.value)}
                required
                maxLength={PASSWORD_MAX_LENGTH}
                autoComplete="new-password"
                className="site-field site-auth-field"
              />
              <button type="button" onClick={() => setShowConfirmPw(!showConfirmPw)} className="site-auth-input-action" tabIndex={-1}>
                {showConfirmPw ? <EyeOff className="h-4 w-4" /> : <Eye className="h-4 w-4" />}
              </button>
            </div>
          </label>

          <PasswordRequirements items={passwordRequirements} className="site-auth-requirements" />

          <label htmlFor="agree-terms" className="site-auth-checkbox-row">
            <span className="site-auth-checkbox">
              <input
                id="agree-terms"
                type="checkbox"
                required
                checked={agreedToTerms}
                onChange={(e) => setAgreedToTerms(e.target.checked)}
              />
              <span className="site-auth-checkbox-box" />
            </span>
            <span>
              {t("auth.register_agree_prefix")}{" "}
              <LegalLink href="/terms" onOpen={() => setLegalDoc("terms")}>
                {t("footer.terms")}
              </LegalLink>{" "}
              {t("auth.register_agree_and")}{" "}
              <LegalLink href="/privacy" onOpen={() => setLegalDoc("privacy")}>
                {t("footer.privacy")}
              </LegalLink>
            </span>
          </label>

          <Dialog
            open={legalDoc !== null}
            onClose={() => setLegalDoc(null)}
            title={legalDoc === "privacy" ? t("footer.privacy") : t("footer.terms")}
            maxWidth="max-w-3xl"
          >
            {legalDoc === "privacy" ? <PrivacyContent embedded /> : <TermsContent embedded />}
          </Dialog>

          <button type="submit" className="site-button site-button-primary site-auth-button" disabled={loading || !canSubmit}>
            {loading ? t("auth.register_loading") : t("auth.register_button")}
          </button>
        </form>

        <p className="site-auth-footer">
          {t("auth.register_signin")} <Link href="/login" className="site-auth-link">{t("auth.register_signin_link")}</Link>
        </p>
      </div>
    </SiteAuthCard>
  );
}

/** A plain click opens the document in a dialog; a modified or middle click still opens the page. */
function LegalLink({ href, onOpen, children }: { href: string; onOpen: () => void; children: React.ReactNode }) {
  return (
    <Link
      href={href}
      className="site-auth-link"
      onClick={(e) => {
        if (e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
        e.preventDefault();
        onOpen();
      }}
    >
      {children}
    </Link>
  );
}

export default function RegisterPage() {
  return (
    <Suspense fallback={null}>
      <RegisterPageContent />
    </Suspense>
  );
}
