import type { Metadata } from "next";
import dynamic from "next/dynamic";
import { loadPricing } from "./rates";
import { CURRENCY } from "@/lib/currency";

const PricingContent = dynamic(
  () => import("./content").then((mod) => mod.PricingContent),
  { loading: () => <div className="min-h-[40vh]" aria-hidden /> },
);

export const metadata: Metadata = {
  title: "GPU Rental Pricing",
  description: "GPU rental prices per hour. One published rate per GPU model, the same on every host, billed by the second and locked for the run.",
  alternates: { canonical: "https://xcelsior.ca/pricing" },
  openGraph: {
    title: "Pricing | Xcelsior",
    description: "GPU rental at one published rate per GPU model, billed by the second and locked for the run.",
    url: "https://xcelsior.ca/pricing",
  },
  twitter: {
    title: "Pricing | Xcelsior",
    description: "GPU rental at one published rate per GPU model, billed by the second and locked for the run.",
  },
};

export default async function PricingPage() {
  const { rows: gpus, fleet, readAt } = await loadPricing();

  const productJsonLd = {
    "@context": "https://schema.org",
    "@type": "Product",
    name: "Xcelsior GPU Compute",
    description: "GPU compute marketplace. One published on-demand rate per GPU model, billed by the second.",
    brand: { "@type": "Brand", name: "Xcelsior" },
    offers: gpus.map((g) => ({
      "@type": "Offer",
      name: `${g.model} On-Demand`,
      price: g.onDemand.toFixed(2),
      priceCurrency: CURRENCY,
      unitText: "per hour",
      // In stock only when the live fleet has one free right now.
      availability: fleet[g.model] ? "https://schema.org/InStock" : "https://schema.org/OutOfStock",
    })),
  };

  // The page itself, with when its rates were read, so an answer engine can
  // tell today's price from a copy it cached last month.
  const pageJsonLd = {
    "@context": "https://schema.org",
    "@type": "WebPage",
    "@id": "https://xcelsior.ca/pricing#webpage",
    url: "https://xcelsior.ca/pricing",
    name: "GPU Rental Pricing | Xcelsior",
    publisher: { "@id": "https://xcelsior.ca/#organization" },
    ...(readAt ? { dateModified: readAt } : {}),
  };

  const faqJsonLd = {
    "@context": "https://schema.org",
    "@type": "FAQPage",
    mainEntity: [
      {
        "@type": "Question",
        name: "How are rates shown?",
        acceptedAnswer: { "@type": "Answer", text: "Rates are shown per hour (/hr)." },
      },
      {
        "@type": "Question",
        name: "How is usage billed?",
        acceptedAnswer: {
          "@type": "Answer",
          text: "By the second, from your prepaid wallet. A run keeps the rate it started at, and once it starts no host and no other customer can take its GPU away.",
        },
      },
    ],
  };

  return (
    <>
      <script
        type="application/ld+json"
        dangerouslySetInnerHTML={{ __html: JSON.stringify(productJsonLd) }}
      />
      <script
        type="application/ld+json"
        dangerouslySetInnerHTML={{ __html: JSON.stringify(faqJsonLd) }}
      />
      <script
        type="application/ld+json"
        dangerouslySetInnerHTML={{ __html: JSON.stringify(pageJsonLd) }}
      />
      <PricingContent gpus={gpus} readAt={readAt} />
    </>
  );
}
