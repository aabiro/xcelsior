"use client";

/**
 * The admin's sample profiles: Kestrel, one person's home pod, and Fennick
 * Compute, a partner's data centre, at the top of everything. The page is the
 * real profile page; `sample-api.ts` answers its calls, so the admin sees it
 * whole, as the owner or as a visitor, and can try it: star, rack and pause
 * GPUs, launch one, edit the card, reply to a review, drain a node. Nothing is
 * saved or sent, and links to people or runs that don't exist stay closed.
 */
import { useCallback, useEffect, useRef, useState, type MouseEvent } from "react";
import { Building2, FlaskConical, PartyPopper, RotateCcw, User, UserRound } from "lucide-react";
import { toast } from "sonner";
import { ApiError, apiFetch } from "@/lib/api";
import ProfilePage from "@/features/profile/ProfilePage";
import { replayTierUnlock } from "@/features/profile/UnlockOverlay";
import {
  sampleProfile,
  setSampleView,
  useSampleApi,
  type SampleHandle,
  type SampleViewer,
  type SampleWorlds,
} from "./sample-api";
import "./sample.css";

const WHO: { key: SampleHandle; label: string; sub: string; icon: typeof User }[] = [
  { key: "kestrel", label: "Kestrel", sub: "Individual", icon: UserRound },
  { key: "fennick", label: "Fennick Compute", sub: "Company", icon: Building2 },
];

/** Who the sample opens for. Not the page's own "As a visitor" preview: a visitor here can star, message and launch. */
const AS: { key: SampleViewer; label: string }[] = [
  { key: "owner", label: "Owner" },
  { key: "visitor", label: "Visitor" },
];

/** Links a sample cannot follow: other people's profiles, and runs it only pretended to start. */
function closedLink(href: string): boolean {
  return /^\/(@|%40|u\/)/.test(href) || href.includes("/dashboard/instances/sample-run-");
}

export default function SampleProfiles() {
  const [worlds, setWorlds] = useState<SampleWorlds | null>(null);
  const [failed, setFailed] = useState<string | null>(null);
  const [attempt, setAttempt] = useState(0);
  const [who, setWho] = useState<SampleHandle>("kestrel");
  const [as, setAs] = useState<SampleViewer>("owner");
  const [run, setRun] = useState(0);
  const ready = useSampleApi(worlds, who, as);
  const loaded = useRef(-1);

  useEffect(() => {
    if (loaded.current === attempt) return;
    loaded.current = attempt;
    let live = true;
    apiFetch<SampleWorlds>("/api/admin/profiles/sample").then(
      (w) => {
        if (!live) return;
        setFailed(null);
        setWorlds(w);
      },
      (err: unknown) => {
        if (live) setFailed(err instanceof ApiError ? err.message : "The samples could not be read.");
      },
    );
    return () => {
      live = false;
    };
  }, [attempt]);

  const guard = useCallback((e: MouseEvent<HTMLDivElement>) => {
    const a = (e.target as HTMLElement).closest("a[href]");
    const href = a?.getAttribute("href") ?? "";
    if (!a || !closedLink(href)) return;
    e.preventDefault();
    e.stopPropagation();
    toast.info("That page belongs to someone in the sample, so it stays closed here.");
  }, []);

  const show = (nextWho: SampleHandle, nextAs: SampleViewer) => {
    // Before the page mounts again, so its first reads already answer for this view.
    setSampleView(nextWho, nextAs);
    setWho(nextWho);
    setAs(nextAs);
  };

  const profile = ready ? sampleProfile(who, as) : null;
  const member = profile?.kind === "member";
  // The moment the sample reached the tier it holds, from the one below it.
  const steps = profile?.ladder?.steps ?? [];
  const held = steps.findIndex((s) => s.status === "current");
  const top = held > 0 ? steps[held].key : undefined;
  const below = held > 0 ? steps[held - 1].key : undefined;

  const replay = () => {
    if (!profile || !top || !below) return;
    replayTierUnlock(profile.handle, below, top);
    setRun((n) => n + 1);
  };

  const startOver = () => {
    setWorlds(null);
    setRun((n) => n + 1);
    setAttempt((n) => n + 1);
  };

  return (
    <div className="sample-page" data-testid="sample-profiles">
      <div className="sample-bar" role="region" aria-label="Sample profile controls">
        <div className="sample-bar__id">
          <FlaskConical className="sample-bar__icon" aria-hidden />
          <span>
            <strong>Sample profile</strong>
            <span className="sample-bar__note">Admins only. Nothing here is saved or sent.</span>
          </span>
        </div>
        <div className="sample-seg" role="group" aria-label="Which sample">
          {WHO.map(({ key, label, sub, icon: Icon }) => (
            <button key={key} type="button" aria-pressed={who === key} onClick={() => show(key, as)}>
              <Icon className="sample-seg__icon" aria-hidden />
              {label}
              <span className="sample-seg__sub">{sub}</span>
            </button>
          ))}
        </div>
        <div className="sample-seg" role="group" aria-label="Open as">
          <span className="sample-seg__label" aria-hidden>
            Open as
          </span>
          {AS.map(({ key, label }) => (
            <button key={key} type="button" aria-pressed={as === key} onClick={() => show(who, key)}>
              {label}
            </button>
          ))}
        </div>
        <div className="sample-bar__acts">
          {member && as === "owner" && top && below ? (
            <button type="button" className="sample-btn" onClick={replay}>
              <PartyPopper className="sample-seg__icon" aria-hidden />
              Replay the unlock
            </button>
          ) : null}
          <button type="button" className="sample-btn" onClick={startOver}>
            <RotateCcw className="sample-seg__icon" aria-hidden />
            Start over
          </button>
        </div>
      </div>

      {failed ? (
        <div className="sample-msg" role="alert">
          <p>{failed}</p>
          <button type="button" className="sample-btn" onClick={() => setAttempt((n) => n + 1)}>
            Try again
          </button>
        </div>
      ) : null}

      <div onClickCapture={guard}>
        {profile ? <ProfilePage key={`${who}:${as}:${run}`} initial={profile} /> : null}
      </div>
    </div>
  );
}
