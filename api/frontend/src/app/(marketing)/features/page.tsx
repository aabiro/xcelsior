import type { Metadata } from "next";
import dynamic from "next/dynamic";

const FeaturesContent = dynamic(
  () => import("./content").then((mod) => mod.FeaturesContent),
  { loading: () => <div className="min-h-[40vh]" aria-hidden /> },
);

export const metadata: Metadata = {
  title: "Features",
  description:
    "GPU instances, serverless inference, an MCP server for AI agents, persistent volumes and provider hosting, at one published rate per GPU model.",
  alternates: { canonical: "https://xcelsior.ca/features" },
  openGraph: {
    title: "Features | Xcelsior",
    description:
      "Native MCP for AI agents, host health monitoring, transparent pricing, and provider tooling.",
    url: "https://xcelsior.ca/features",
  },
  twitter: {
    title: "Features | Xcelsior",
    description:
      "Native MCP for AI agents, host health monitoring, transparent pricing, and provider tooling.",
  },
};

export default function FeaturesPage() {
  return <FeaturesContent />;
}
