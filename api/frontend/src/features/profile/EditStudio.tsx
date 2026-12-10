"use client";

/**
 * Edit profile: the owner's studio under the hero. Every pick saves at once and
 * shows on the card before the API answers; a text field saves when it loses
 * focus. A save the API refuses is undone and says so. Options the owner has
 * not unlocked stay visible, locked, with what unlocks them. The About text is
 * edited where it shows, in the About section (owner, 2026-12-10); Done, at the
 * studio's bottom right, closes it.
 */
import { useCallback, useEffect, useRef, useState, type KeyboardEvent, type ReactNode } from "react";
import { Check, Globe, Lock } from "lucide-react";
import { GithubIcon } from "@/features/profile/GithubIcon";
import { HuggingFaceIcon } from "@/features/profile/HuggingFaceIcon";
import { toast } from "sonner";
import { useLocale } from "@/lib/locale";
import { profileApi, type MyProfile, type ProfileLinks, type ProfilePatch, type PublicProfile } from "@/lib/profile-api";
import BadgeArt from "@/features/profile/BadgeArt";
import { BACKDROPS, FRAMES, badgeVisual } from "@/features/profile/badge-catalog";
import {
  LINK_LIMITS,
  TAGLINE_MAX,
  linkProblem,
  normaliseLink,
  toggleShowcase,
  type LinkKey,
} from "@/features/profile/format";
import { badgeName, badgeTitle, tf, tierName, type Translate } from "@/features/profile/text";

type Options = MyProfile["options"];
type PatchKey = keyof ProfilePatch;

const LINK_FIELDS: { key: LinkKey; label: string; placeholder: string; Icon: typeof Globe }[] = [
  { key: "github", label: "profile.studio.github", placeholder: "profile.studio.username_ph", Icon: GithubIcon },
  { key: "huggingface", label: "profile.studio.hf", placeholder: "profile.studio.username_ph", Icon: HuggingFaceIcon },
  { key: "website", label: "profile.studio.website", placeholder: "profile.studio.website_ph", Icon: Globe },
];

/** GitHub and Hugging Face links are a username after a fixed address; the API stores the username. */
const LINK_PREFIX: Partial<Record<LinkKey, string>> = { github: "github.com/", huggingface: "huggingface.co/" };

/** What the owner types into a link field: a pasted address becomes the bare username at once. */
export function typedLink(key: LinkKey, raw: string): string {
  if (!LINK_PREFIX[key]) return raw;
  return /[/:@]/.test(raw) ? normaliseLink(key, raw) : raw;
}

/** The patch, applied to a profile the way the API will store it. */
export function applyPatch(profile: PublicProfile, patch: ProfilePatch): PublicProfile {
  const next: PublicProfile = { ...profile };
  if (patch.is_public !== undefined) next.is_public = patch.is_public;
  if (patch.tagline !== undefined) next.tagline = patch.tagline;
  if (patch.about !== undefined) next.about = patch.about;
  if (patch.title !== undefined) next.title = patch.title;
  if (patch.backdrop !== undefined) next.backdrop = patch.backdrop;
  if (patch.frame !== undefined) next.frame = patch.frame;
  if (patch.show_earnings !== undefined) next.show_earnings = patch.show_earnings;
  if (patch.showcase !== undefined) next.showcase = patch.showcase;
  if (patch.links !== undefined) next.links = { ...profile.links, ...patch.links };
  if (patch.show_presence !== undefined) {
    // The owner is on the page, so presence they turn on reads online.
    next.presence = patch.show_presence
      ? { state: profile.presence.state === "hidden" ? "online" : profile.presence.state, last_seen_at: profile.presence.last_seen_at }
      : { state: "hidden", last_seen_at: null };
  }
  return next;
}

/** The same fields as `patch`, read back from `profile`: to undo, or to take the API's answer. */
export function patchFrom(profile: PublicProfile, patch: ProfilePatch): ProfilePatch {
  const out: ProfilePatch = {};
  for (const key of Object.keys(patch) as PatchKey[]) {
    switch (key) {
      case "is_public":
        out.is_public = profile.is_public;
        break;
      case "tagline":
        out.tagline = profile.tagline;
        break;
      case "about":
        out.about = profile.about;
        break;
      case "title":
        if (profile.title) out.title = profile.title;
        break;
      case "backdrop":
        out.backdrop = profile.backdrop;
        break;
      case "frame":
        out.frame = profile.frame;
        break;
      case "show_earnings":
        out.show_earnings = profile.show_earnings;
        break;
      case "show_presence":
        out.show_presence = profile.presence.state !== "hidden";
        break;
      case "showcase":
        out.showcase = profile.showcase;
        break;
      case "links": {
        const links: Partial<PublicProfile["links"]> = {};
        for (const k of Object.keys(patch.links ?? {}) as LinkKey[]) links[k] = profile.links[k];
        out.links = links;
        break;
      }
    }
  }
  return out;
}

function LockedTip({ locked, tip, children }: { locked: boolean; tip: string; children: ReactNode }) {
  return (
    <div className="pf-tipw">
      {children}
      {locked ? (
        <span className="pf-tip" role="tooltip">
          {tip}
        </span>
      ) : null}
    </div>
  );
}

function Switch({ on, label, onToggle, tip }: { on: boolean; label: string; onToggle: () => void; tip?: string }) {
  return (
    <button type="button" role="switch" aria-checked={on} className={`pf-switch${tip ? " pf-tipw" : ""}`} onClick={onToggle}>
      <span className="pf-switch__track" aria-hidden="true">
        <span className="pf-switch__knob" />
      </span>
      <span className="pf-mono">{label}</span>
      {tip ? (
        <span className="pf-tip pf-tip--wrap" role="tooltip">
          {tip}
        </span>
      ) : null}
    </button>
  );
}

function Counter({ value, max, t }: { value: string; max: number; t: Translate }) {
  const left = max - value.length;
  if (left > Math.max(10, Math.round(max * 0.15))) return null;
  return (
    <span className={`pf-label__count${left < 0 ? " pf-label__count--over" : ""}`} aria-live="polite">
      {left < 0 ? tf(t, "profile.studio.too_long", { n: -left }) : tf(t, "profile.studio.chars_left", { n: left })}
    </span>
  );
}

export interface EditStudioProps {
  profile: PublicProfile;
  onProfileChange: (next: PublicProfile) => void;
  /** Closes the studio (its Done button). */
  onDone?: () => void;
}

export default function EditStudio({ profile, onProfileChange, onDone }: EditStudioProps) {
  const { t: rawT } = useLocale();
  const t = rawT as Translate;
  const [options, setOptions] = useState<Options | null>(null);
  const [loadState, setLoadState] = useState<"loading" | "ready" | "failed">("loading");
  const [attempt, setAttempt] = useState(0);
  const [tagline, setTagline] = useState(profile.tagline);
  const [links, setLinks] = useState<Record<LinkKey, string>>({
    ...profile.links,
    github: normaliseLink("github", profile.links.github || ""),
    huggingface: normaliseLink("huggingface", profile.links.huggingface || ""),
  });
  const [linkErrors, setLinkErrors] = useState<Partial<Record<LinkKey, boolean>>>({});

  // The latest profile, so a save that fails undoes only its own fields.
  const latest = useRef(profile);
  useEffect(() => {
    latest.current = profile;
  }, [profile]);

  useEffect(() => {
    let live = true;
    profileApi
      .me()
      .then((me) => {
        if (!live) return;
        setOptions(me.options);
        setLoadState("ready");
      })
      .catch(() => {
        if (live) setLoadState("failed");
      });
    return () => {
      live = false;
    };
  }, [attempt]);

  const save = useCallback(
    async (patch: ProfilePatch) => {
      const before = patchFrom(latest.current, patch);
      const optimistic = applyPatch(latest.current, patch);
      latest.current = optimistic;
      onProfileChange(optimistic);
      try {
        const me = await profileApi.update(patch);
        setOptions(me.options);
        if (me.profile) {
          const saved = applyPatch(latest.current, patchFrom(me.profile, patch));
          latest.current = saved;
          onProfileChange(saved);
        }
        const message =
          patch.is_public === undefined
            ? t("profile.studio.saved")
            : patch.is_public
              ? t("profile.studio.published")
              : t("profile.studio.unpublished");
        toast.success(message, { id: "profile-save" });
        return true;
      } catch {
        const undone = applyPatch(latest.current, before);
        latest.current = undone;
        onProfileChange(undone);
        toast.error(t("profile.studio.save_failed"), { id: "profile-save" });
        return false;
      }
    },
    [onProfileChange, t],
  );

  const saveTagline = async (value: string) => {
    const text = value.trim();
    if (text.length > TAGLINE_MAX || text === latest.current.tagline) return;
    const ok = await save({ tagline: text });
    if (!ok) setTagline(latest.current.tagline);
  };

  const saveLink = async (key: LinkKey) => {
    const value = normaliseLink(key, links[key]);
    setLinks((l) => ({ ...l, [key]: value }));
    const bad = value.length > LINK_LIMITS[key] || linkProblem(key, value) !== null;
    setLinkErrors((e) => ({ ...e, [key]: bad }));
    if (bad || value === normaliseLink(key, latest.current.links[key] || "")) return;
    const patch: Partial<ProfileLinks> = {};
    patch[key] = value;
    const ok = await save({ links: patch });
    if (!ok) setLinks((l) => ({ ...l, [key]: latest.current.links[key] }));
  };

  const blurOnEnter = (e: KeyboardEvent<HTMLInputElement>) => {
    if (e.key === "Enter") e.currentTarget.blur();
  };

  const presenceOn = profile.presence.state !== "hidden";
  const requirement = (requires: string | null) =>
    requires === "pod"
      ? t("profile.studio.requires_pod")
      : requires
        ? tf(t, "profile.studio.requires_tier", { tier: t(`profile.tier.${requires}`) })
        : "";
  // On a locked tile the lock reads just the step that opens it, as designed ("Elite", "Pod").
  const requirementShort = (requires: string | null) =>
    requires === "pod" ? t("profile.studio.requires_pod_short") : requires ? t(`profile.tier.${requires}`) : "";

  return (
    <div id="pf-studio" className="pf-panel pf-studio pf-fa" role="group" aria-label={t("profile.studio.title")}>
      <div className="pf-studio__wide">
        <label htmlFor="pf-tagline" className="pf-label pf-mono">
          {t("profile.studio.tagline")}
          <Counter value={tagline} max={TAGLINE_MAX} t={t} />
        </label>
        <input
          id="pf-tagline"
          className="pf-input"
          type="text"
          value={tagline}
          aria-invalid={tagline.trim().length > TAGLINE_MAX || undefined}
          onChange={(e) => setTagline(e.target.value)}
          onBlur={() => saveTagline(tagline)}
          onKeyDown={blurOnEnter}
        />
      </div>

      <div className="pf-studio__wide pf-studio__row">
        <div className="pf-studio__switches">
          <Switch
            on={profile.is_public}
            label={t("profile.studio.public")}
            tip={t("profile.studio.public_tip")}
            onToggle={() => save({ is_public: !profile.is_public })}
          />
          {profile.host ? (
            <Switch
              on={profile.show_earnings}
              label={t("profile.studio.earnings")}
              onToggle={() => save({ show_earnings: !profile.show_earnings })}
            />
          ) : null}
          <Switch on={presenceOn} label={t("profile.studio.presence")} onToggle={() => save({ show_presence: !presenceOn })} />
        </div>
      </div>

      <div className="pf-studio__wide pf-studio__links">
        {LINK_FIELDS.map(({ key, label, placeholder, Icon }) => (
          <div key={key}>
            <label htmlFor={`pf-link-${key}`} className="pf-label pf-mono">
              <span className="pf-label__icon">
                <Icon size={14} aria-hidden="true" />
                {t(label)}
              </span>
            </label>
            <div className={`pf-input pf-input--mono pf-input--affix${linkErrors[key] ? " is-invalid" : ""}`}>
              {LINK_PREFIX[key] ? (
                <span className="pf-input__prefix" aria-hidden="true">
                  {LINK_PREFIX[key]}
                </span>
              ) : null}
              <input
                id={`pf-link-${key}`}
                className="pf-input__field"
                type="text"
                inputMode={key === "website" ? "url" : "text"}
                autoCapitalize="off"
                autoCorrect="off"
                spellCheck={false}
                value={links[key]}
                placeholder={t(placeholder)}
                aria-invalid={linkErrors[key] || undefined}
                aria-describedby={linkErrors[key] ? `pf-link-${key}-error` : undefined}
                onChange={(e) => {
                  const value = typedLink(key, e.target.value);
                  setLinks((l) => ({ ...l, [key]: value }));
                  if (linkErrors[key]) setLinkErrors((er) => ({ ...er, [key]: false }));
                }}
                onBlur={() => saveLink(key)}
                onKeyDown={blurOnEnter}
              />
            </div>
            {linkErrors[key] ? (
              <p id={`pf-link-${key}-error`} className="pf-field-error" role="alert">
                {t(`profile.studio.invalid_${key}`)}
              </p>
            ) : null}
          </div>
        ))}
      </div>

      {loadState !== "ready" || !options ? (
        <div className="pf-studio__wide">
          {loadState === "failed" ? (
            <p className="pf-note" role="alert">
              {t("profile.studio.load_failed")}{" "}
              <button
                type="button"
                className="pf-btn pf-btn--ghost"
                onClick={() => {
                  setLoadState("loading");
                  setAttempt((n) => n + 1);
                }}
              >
                {t("profile.studio.retry")}
              </button>
            </p>
          ) : (
            <p className="pf-note" role="status">
              {t("profile.studio.loading")}
            </p>
          )}
        </div>
      ) : (
        <>
          <div>
            <div className="pf-label pf-mono" id="pf-art-label">
              {t("profile.studio.card_art")}
            </div>
            <div className="pf-tiles" role="group" aria-labelledby="pf-art-label">
              {options.backdrops.map((o) => {
                const locked = !o.unlocked;
                const need = requirement(o.requires);
                return (
                  <LockedTip key={o.key} locked={locked} tip={need}>
                    <button
                      type="button"
                      className="pf-tile"
                      style={{ background: BACKDROPS[o.key]?.bg }}
                      aria-pressed={profile.backdrop === o.key}
                      aria-disabled={locked || undefined}
                      aria-label={locked ? `${t(`profile.backdrop.${o.key}`)} · ${t("profile.studio.locked")} · ${need}` : undefined}
                      data-testid={`backdrop-${o.key}`}
                      onClick={() => {
                        if (locked || profile.backdrop === o.key) return;
                        void save({ backdrop: o.key });
                      }}
                    >
                      {/* A locked art shows only the lock and what opens it, never its name over the tier (owner, 2026-12-10). */}
                      {locked ? (
                        <span className="pf-lk" aria-hidden="true">
                          <Lock size={13} strokeWidth={2.2} />
                          <span className="pf-mono">{requirementShort(o.requires)}</span>
                        </span>
                      ) : (
                        <span className="pf-tile__label pf-mono">{t(`profile.backdrop.${o.key}`)}</span>
                      )}
                    </button>
                  </LockedTip>
                );
              })}
            </div>
          </div>

          <div>
            <div className="pf-label pf-mono" id="pf-frame-label">
              {t("profile.studio.frame")}
            </div>
            <div className="pf-frames" role="group" aria-labelledby="pf-frame-label">
              {options.frames.map((f) => {
                const locked = !f.unlocked;
                const need = requirement(f.key);
                const name = tf(t, "profile.studio.frame_aria", { tier: tierName(t, f.key) });
                return (
                  <LockedTip key={f.key} locked={locked} tip={need}>
                    <button
                      type="button"
                      className="pf-frame"
                      style={{ background: FRAMES[f.key]?.bg }}
                      aria-pressed={profile.frame === f.key}
                      aria-disabled={locked || undefined}
                      aria-label={locked ? `${name} · ${t("profile.studio.locked")} · ${need}` : name}
                      data-testid={`frame-${f.key}`}
                      onClick={() => {
                        if (locked || profile.frame === f.key) return;
                        void save({ frame: f.key });
                      }}
                    >
                      <span className="pf-frame__inner" />
                      {locked ? (
                        <span className="pf-lk" aria-hidden="true">
                          <Lock size={13} strokeWidth={2.2} />
                        </span>
                      ) : null}
                    </button>
                  </LockedTip>
                );
              })}
            </div>
          </div>

          {options.titles.length ? (
            <div>
              <div className="pf-label pf-mono" id="pf-title-label">
                {t("profile.studio.title_label")}
              </div>
              <p className="pf-studio__hint" id="pf-title-hint">
                {tf(t, "profile.studio.title_hint", { tier: profile.tier ? tierName(t, profile.tier) : t("profile.tier.operator") })}
              </p>
              <div className="pf-chips" role="group" aria-labelledby="pf-title-label" aria-describedby="pf-title-hint">
                {options.titles.map((o) => {
                  const on = profile.title?.source === o.source && profile.title.key === o.key;
                  // The tier's own entry adds nothing after the tier: it is the "no title" choice.
                  const label = o.source === "tier" ? t("profile.studio.title_none") : badgeTitle(t, o.key);
                  return (
                    <button
                      key={`${o.source}:${o.key}`}
                      type="button"
                      className="pf-chip pf-mono"
                      aria-pressed={on}
                      onClick={() => {
                        if (!on) void save({ title: { source: o.source, key: o.key } });
                      }}
                    >
                      {label}
                    </button>
                  );
                })}
              </div>
            </div>
          ) : null}

          <div>
            <div className="pf-label pf-mono" id="pf-showcase-label">
              {t("profile.studio.showcase")}
            </div>
            {options.earned_badges.some((k) => badgeVisual(k)) ? (
              <div className="pf-pickers" role="group" aria-labelledby="pf-showcase-label">
                {options.earned_badges
                  .filter((k) => badgeVisual(k))
                  .map((key) => (
                    <button
                      key={key}
                      type="button"
                      className="pf-picker"
                      aria-pressed={profile.showcase.includes(key)}
                      aria-label={badgeName(t, key)}
                      data-testid={`showcase-${key}`}
                      onClick={() => void save({ showcase: toggleShowcase(latest.current.showcase, key) })}
                    >
                      <BadgeArt badgeKey={key} size={38} />
                    </button>
                  ))}
              </div>
            ) : (
              <p className="pf-note">{t("profile.studio.no_badges")}</p>
            )}
          </div>
        </>
      )}

      {onDone ? (
        <div className="pf-studio__wide pf-studio__foot">
          <button type="button" className="pf-btn pf-btn--pri" onClick={onDone} data-testid="studio-done">
            <Check size={15} strokeWidth={2.4} aria-hidden="true" />
            {t("profile.action.done")}
          </button>
        </div>
      ) : null}
    </div>
  );
}

export { EditStudio };
