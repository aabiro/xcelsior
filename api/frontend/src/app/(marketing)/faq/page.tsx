import type { Metadata } from "next";
import enPublic from "@/lib/i18n/en-public";
import { FAQ_ENTRIES, faqFacts } from "@/lib/faq";
import { withMcpToolCount } from "@/lib/mcp-tool-count";
import { FaqContent } from "./content";

export const metadata: Metadata = {
  title: "Help & FAQ",
  description:
    "Answers for Xcelsior hosts and renters: connecting a GPU, verification and the network test, pauses, payouts, billing, refunds and your account. Search, or open a ticket.",
  alternates: { canonical: "https://xcelsior.ca/faq" },
  openGraph: {
    title: "Help & FAQ | Xcelsior",
    description:
      "Connecting a GPU, verification, payouts, billing and refunds, answered. Search, or open a ticket.",
    url: "https://xcelsior.ca/faq",
  },
  twitter: {
    title: "Help & FAQ | Xcelsior",
    description:
      "Connecting a GPU, verification, payouts, billing and refunds, answered. Search, or open a ticket.",
  },
};

/** The English answers as search engines read them: the same copy and figures the page shows. */
function faqJsonLd(): string {
  const vars = faqFacts("en", { everyDay: enPublic["faq.every_day"], minutes: enPublic["faq.minutes"] });
  const fill = (key: string) => {
    let text = withMcpToolCount(enPublic[key] ?? "");
    for (const [name, value] of Object.entries(vars)) text = text.replaceAll(`{${name}}`, value);
    return text.replaceAll("`", "").replace(/\n- /g, "\n").replace(/\s*\n\s*/g, " ").trim();
  };
  const data = {
    "@context": "https://schema.org",
    "@type": "FAQPage",
    mainEntity: FAQ_ENTRIES.map((entry) => ({
      "@type": "Question",
      name: fill(entry.qKey),
      acceptedAnswer: { "@type": "Answer", text: fill(entry.aKey) },
    })),
  };
  // Safe inside a <script>: no `<` can close the tag early.
  return JSON.stringify(data).replace(/</g, "\\u003c");
}

export default function FaqPage() {
  return (
    <>
      <script type="application/ld+json" dangerouslySetInnerHTML={{ __html: faqJsonLd() }} />
      <FaqContent />
    </>
  );
}
