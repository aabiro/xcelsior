/**
 * /faq must hydrate even after Cloudflare rewrites bare email addresses.
 *
 * Production HTML for /faq contains Cloudflare's email-protection links where
 * the answers named support@ or security@. React then hydrates the original
 * address and throws minified error #418. The same rewrite already broke
 * /privacy and /terms until mailto text waited for mount.
 */
import { act } from "react";
import { hydrateRoot } from "react-dom/client";
import { renderToString } from "react-dom/server";
import { afterEach, describe, expect, it } from "vitest";
import { TextWithSafeEmails } from "@/components/marketing/ObfuscationSafeMailto";

afterEach(() => {
  document.body.innerHTML = "";
});

const COPY = "Only staff can lift this hold: open a ticket or email support@xcelsior.ca.";

describe("/faq email text", () => {
  it("keeps the address out of the server HTML, then hydrates with no recoverable error", async () => {
    const html = renderToString(<TextWithSafeEmails text={COPY} />);
    expect(html).not.toContain("support@xcelsior.ca");
    expect(html).toContain("open a ticket or email");

    const container = document.createElement("div");
    container.innerHTML = html;
    document.body.appendChild(container);

    const recoverable: unknown[] = [];
    await act(async () => {
      hydrateRoot(container, <TextWithSafeEmails text={COPY} />, {
        onRecoverableError: (error) => recoverable.push(error),
      });
    });

    expect(recoverable, "hydration disagreed with the server's markup").toEqual([]);
    expect(container.textContent).toContain("support@xcelsior.ca");
  });
});
