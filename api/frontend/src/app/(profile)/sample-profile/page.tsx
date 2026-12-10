import type { Metadata } from "next";
import SampleProfileGate from "./sample-profile-gate";

export const metadata: Metadata = {
  title: "Sample profile",
  robots: { index: false, follow: false },
};

/** Admins only: the profile page with nothing held back (core/sample_profiles.py). */
export default function SampleProfileRoute() {
  return <SampleProfileGate />;
}
