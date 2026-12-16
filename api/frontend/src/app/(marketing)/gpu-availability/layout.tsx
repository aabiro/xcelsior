import type { Metadata } from "next";

export const metadata: Metadata = {
  title: "GPU Availability",
  description:
    "Live GPU availability and pricing across the Xcelsior network. See the published on-demand rate for each GPU, regions, and deploy when capacity is open.",
  alternates: { canonical: "https://xcelsior.ca/gpu-availability" },
  openGraph: {
    title: "GPU Availability | Xcelsior",
    description: "Live GPU availability and transparent pricing across the Xcelsior marketplace.",
    url: "https://xcelsior.ca/gpu-availability",
  },
  robots: { index: true, follow: true },
};

export default function GPUAvailabilityLayout({ children }: { children: React.ReactNode }) {
  return children;
}
