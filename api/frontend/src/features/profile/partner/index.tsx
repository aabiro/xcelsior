"use client";

/**
 * A partner's profile (Partner.dc.html): the facility hero, the fleet drawn
 * from its hosts' GPUs, what jobs observed beside what the partner declares,
 * the five layers of protection across its hosts, and its record. Rendered
 * by the profile page instead of the member layout when `kind === "partner"`.
 * Nothing here calls a scheduler or streams telemetry: every figure comes from
 * the profile, `/pod`, `/record` and `/reviews`.
 */
import { useMemo, useState } from "react";
import Link from "next/link";
import type { PublicProfile } from "@/lib/profile-api";
import { useLocale } from "@/lib/locale";
import { ProtectionSection } from "../protection";
import { useReducedMotion } from "../record/kit";
import { buildFleet } from "./fleet";
import { FacilitySection } from "./FacilitySection";
import { FleetSection, useOwnerHosts } from "./FleetSection";
import { PartnerHero } from "./PartnerHero";
import { PartnerRecord } from "./PartnerRecord";
import { usePod } from "./usePod";
import "../record/pgx.css";
import "./partner.css";

export { buildFleet, toneOf, layout, rackName } from "./fleet";
export { PROFILE_LAUNCH_EVENT, requestLaunch, launchHref } from "./launch";
export { factProblems, factLabel } from "./FacilitySection";

export function PartnerProfile({ profile }: { profile: PublicProfile }) {
  const { t } = useLocale();
  const reduce = useReducedMotion();
  const { pod, failed, reload } = usePod(profile.handle);
  const [hostTick, setHostTick] = useState(0);
  const hosts = useOwnerHosts(profile.is_owner, hostTick);
  const draining = useMemo(
    () => new Set((hosts ?? []).filter((h) => h.status === "draining").map((h) => h.host_id)),
    [hosts],
  );
  const fleet = useMemo(() => (pod ? buildFleet(Object.values(pod.gpus), draining) : null), [pod, draining]);

  const toFleet = () => document.getElementById("fleet")?.scrollIntoView({ behavior: reduce ? "auto" : "smooth", block: "start" });
  const changed = () => {
    reload();
    setHostTick((n) => n + 1);
  };

  return (
    <div className={`pgx pgx-pt${reduce ? "" : " is-motion"}`} data-testid="partner-profile">
      <PartnerHero profile={profile} pod={pod} fleet={fleet} onLaunch={toFleet} />
      <FleetSection profile={profile} fleet={fleet} failed={failed} drainingHosts={draining} hosts={hosts} onChanged={changed} />
      <FacilitySection profile={profile} fleet={fleet} />
      <ProtectionSection profile={profile} code="03" variant="partner" />
      <PartnerRecord profile={profile} />
      {!profile.is_owner ? (
        <section className="pgx-pt-cta">
          <h2>
            {t("profile.partner.cta_a")} <span className="pgx-clip" style={{ backgroundImage: "var(--pg-grad-brand)" }}>{t("profile.partner.cta_b")}</span>
          </h2>
          <div className="pgx-pt-cta-btns">
            <Link href="/support" className="pgx-btn pgx-btn-pri">
              {t("profile.partner.become")}
            </Link>
            <Link href="/register" className="pgx-btn pgx-btn-sec">
              {t("profile.partner.start_hosting")}
            </Link>
          </div>
        </section>
      ) : null}
    </div>
  );
}

export default PartnerProfile;
