"use client";

/**
 * Only an admin opens the sample profiles. Anyone else is sent on: to sign
 * in, or home. The samples' code loads only once the account is an admin's.
 */
import { useEffect } from "react";
import dynamic from "next/dynamic";
import { useRouter } from "next/navigation";
import { useAuth } from "@/lib/auth";

const SampleProfiles = dynamic(() => import("@/features/profile/sample/SampleProfiles"), { ssr: false });

export const SAMPLE_PROFILE_PATH = "/sample-profile";

export default function SampleProfileGate() {
  const { user, loading } = useAuth();
  const router = useRouter();
  const isAdmin = !!user && (!!user.is_admin || user.role === "admin");

  useEffect(() => {
    if (loading) return;
    if (!user) router.replace(`/login?redirect=${encodeURIComponent(SAMPLE_PROFILE_PATH)}`);
    else if (!isAdmin) router.replace("/");
  }, [loading, user, isAdmin, router]);

  return isAdmin ? <SampleProfiles /> : null;
}
