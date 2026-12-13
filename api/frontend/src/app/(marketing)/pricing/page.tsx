import type { Metadata } from "next";
import dynamic from "next/dynamic";
import { loadPricing } from "./rates";
import { CURRENCY } from "@/lib/currency";

const PricingContent = dynamic(
  () => import("./content").then((mod) => mod.PricingContent),
  { loading: () => <div className="min-h-[40vh]" aria-hidden /> },
);

/** The spot figure in the description comes from the rate card, like the page's own. */
function describe(spot: number | null): string {
  return spot ? `One published rate per GPU, spot up to ${spot}% off.` : "One published rate per GPU.";
}

export async function generateMetadata(): Promise<Metadata> {
  const { maxSpotSaving } = await loadPricing();
  const summary = describe(maxSpotSaving);
  return {
    title: "Pricing",
    description: `GPU compute pricing. ${summary}`,
    alternates: { canonical: "https://xcelsior.ca/pricing" },
    openGraph: {
      title: "Pricing | Xcelsior",
      description: `GPU compute at ${summary.charAt(0).toLowerCase()}${summary.slice(1)}`,
      url: "https://xcelsior.ca/pricing",
    },
    twitter: {
      title: "Pricing | Xcelsior",
      description: `GPU compute at ${summary.charAt(0).toLowerCase()}${summary.slice(1)}`,
    },
  };
}

export default async function PricingPage() {
  const { rows: gpus, fleet } = await loadPricing();

  const productJsonLd = {
    "@context": "https://schema.org",
    "@type": "Product",
    name: "Xcelsior GPU Compute",
    description: "GPU compute marketplace. On-demand and spot rates, billed by the second.",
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
          text: "By the second, from your prepaid wallet. An on-demand run keeps the rate it was placed at; a spot run keeps the rate it was submitted at and can be preempted.",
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
      <PricingContent gpus={gpus} />
    </>
  );
}
