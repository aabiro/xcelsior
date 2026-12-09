"use client";

import Link from "next/link";
import { useState, type FormEvent } from "react";
import { Check, Loader2, X } from "lucide-react";
import { UsernameClaimForm } from "@/components/profile/UsernameClaimForm";
import { useAuth } from "@/lib/auth";
import { useLocale } from "@/lib/locale";
import { messagesApi, messagingErrorCode, messagingErrorMax } from "@/lib/messages-api";
import "@/features/profile/record/pgx.css";
import "./composer.css";
import { numberLocale } from "@/features/profile/format";

type T = (key: string, vars?: Record<string, string | number>) => string;
type Phase = { kind: "draft" } | { kind: "sending" } | { kind: "sent"; conversationId: string };

/** What to tell a visitor whose message did not go. */
export function composerErrorText(t: T, err: unknown, name: string, locale: string): string {
  switch (messagingErrorCode(err)) {
    case "cannot_message":
      return t("messages.cannot_message", { name });
    case "body_length": {
      const max = messagingErrorMax(err);
      return max
        ? t("messages.too_long", { max: max.toLocaleString(numberLocale(locale)) })
        : t("messages.too_long_plain");
    }
    case "rate_limited":
      return t("messages.rate_limited");
    case "new_conversation_limit":
      return t("messages.new_conversation_limit");
    case "self":
      return t("messages.self");
    case "not_found":
      return t("messages.not_found");
    default:
      return t("messages.failed");
  }
}

/**
 * The Message box on a public profile (`/@handle`). A visitor who is signed
 * out is sent to sign in and back; one without a handle claims one first (the
 * API refuses messages from an account without one); everyone else writes,
 * sends, and gets a link to the conversation in their inbox.
 */
export default function MessageComposer({
  handle,
  displayName,
  onClose,
}: {
  handle: string;
  displayName: string;
  onClose: () => void;
}) {
  const { user, loading, refreshUser } = useAuth();
  const { t, locale } = useLocale();
  const [body, setBody] = useState("");
  const [phase, setPhase] = useState<Phase>({ kind: "draft" });
  const [error, setError] = useState<string | null>(null);
  const [needsHandle, setNeedsHandle] = useState(false);
  const name = displayName || handle;
  const inputId = `dm-compose-${handle}`;
  const sending = phase.kind === "sending";

  const send = async (e: FormEvent) => {
    e.preventDefault();
    const text = body.trim();
    if (!text || sending) return;
    setPhase({ kind: "sending" });
    setError(null);
    try {
      const opened = await messagesApi.open(handle);
      const conversationId = opened.conversation.conversation_id;
      await messagesApi.send(conversationId, text);
      setBody("");
      setPhase({ kind: "sent", conversationId });
    } catch (err) {
      setPhase({ kind: "draft" });
      if (messagingErrorCode(err) === "username_required") {
        setNeedsHandle(true);
        return;
      }
      setError(composerErrorText(t, err, name, locale));
    }
  };

  let content;
  if (loading) {
    content = (
      <p role="status" className="dm-composer-body">
        {t("messages.loading")}
      </p>
    );
  } else if (!user) {
    content = (
      <>
        <p className="dm-composer-title">{t("messages.sign_in_title", { name })}</p>
        <Link href={`/login?redirect=/@${encodeURIComponent(handle)}`} className="pgx-btn pgx-btn-pri">
          {t("messages.sign_in")}
        </Link>
      </>
    );
  } else if (!user.username || needsHandle) {
    content = (
      <>
        <p className="dm-composer-title">{t("messages.claim_title", { name })}</p>
        <p className="dm-composer-body">{t("messages.claim_body")}</p>
        <UsernameClaimForm
          initial={user.username_suggestion ?? ""}
          current={user.username ?? null}
          submitLabel={t("messages.claim_submit")}
          busyLabel={t("messages.claim_busy")}
          inputId={`${inputId}-claim`}
          autoFocus
          onClaimed={async () => {
            await refreshUser();
            setNeedsHandle(false);
          }}
        />
      </>
    );
  } else if (user.username === handle) {
    content = <p className="dm-composer-body">{t("messages.self")}</p>;
  } else if (phase.kind === "sent") {
    content = (
      <div className="dm-composer-sent" role="status">
        <span className="dm-composer-check">
          <Check size={16} strokeWidth={2.4} aria-hidden="true" />
        </span>
        <span className="dm-composer-sent-text">
          <span className="dm-composer-sent-title">{t("messages.sent_title", { name })}</span>
          <Link href={`/dashboard/messages/${phase.conversationId}`} className="pgx-mono dm-composer-link">
            {t("messages.open_thread")}
          </Link>
        </span>
      </div>
    );
  } else {
    content = (
      <form onSubmit={send}>
        <label htmlFor={inputId} className="pgx-mono dm-composer-label">
          {t("messages.ask_label", { name })}
        </label>
        <textarea
          id={inputId}
          rows={3}
          className="dm-composer-input"
          value={body}
          onChange={(e) => setBody(e.target.value)}
          placeholder={t("messages.placeholder")}
          disabled={sending}
          autoFocus
        />
        {error && (
          <p className="dm-composer-error" role="alert">
            {error}
          </p>
        )}
        <div className="dm-composer-foot">
          <span className="pgx-mono dm-composer-hint">{t("messages.sla_hint")}</span>
          <button
            type="submit"
            className="pgx-btn pgx-btn-pri"
            style={{ minHeight: 40 }}
            disabled={!body.trim() || sending}
          >
            {sending && <Loader2 size={14} className="animate-spin" aria-hidden="true" />}
            {t(sending ? "messages.sending" : "messages.send")}
          </button>
        </div>
      </form>
    );
  }

  return (
    <div className="pgx dm-composer" data-testid="message-composer">
      <button type="button" className="dm-composer-close" onClick={onClose} aria-label={t("messages.close")}>
        <X size={16} aria-hidden="true" />
      </button>
      {content}
    </div>
  );
}
