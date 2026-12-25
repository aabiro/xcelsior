"use client";

import { Fragment } from "react";
import { useMounted } from "@/hooks/useMounted";

const EMAIL = /[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}/i;

/**
 * Cloudflare Email Obfuscation rewrites mailto text in the HTML edge response
 * after SSR, causing React #418 on legal pages. Render link text only after mount
 * so server HTML and the initial hydration pass stay aligned.
 */
export function ObfuscationSafeMailto({
  href,
  children,
  className,
}: {
  href: string;
  children: React.ReactNode;
  className?: string;
}) {
  const mounted = useMounted();

  if (!mounted) {
    return (
      <span className={className} aria-hidden="true">
        {"\u00a0"}
      </span>
    );
  }

  return (
    <a href={href} className={className}>
      {children}
    </a>
  );
}

/**
 * The same rewrite hits a bare address in ordinary text. Keep the address out
 * of the server HTML, then put it back after mount.
 */
export function ObfuscationSafeEmail({ email }: { email: string }) {
  const mounted = useMounted();
  if (!mounted) {
    return <span aria-hidden="true">{"\u00a0"}</span>;
  }
  return <>{email}</>;
}

/** Plain text with every email address kept out of the server HTML. */
export function TextWithSafeEmails({ text }: { text: string }) {
  const parts = text.split(/([A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,})/gi);
  return (
    <>
      {parts.map((part, index) =>
        EMAIL.test(part) ? (
          <ObfuscationSafeEmail key={index} email={part} />
        ) : (
          <Fragment key={index}>{part}</Fragment>
        ),
      )}
    </>
  );
}
