"use client";

/**
 * 02 Facility: what jobs on the partner's hosts measured, kept apart from
 * what the partner says about itself. Declared facts stay labelled as
 * declared; the owner edits them here (PUT /api/profiles/me/partner/facts).
 */
import { useId, useState } from "react";
import { Check, PenLine, Plus, Trash2 } from "lucide-react";
import { toast } from "sonner";
import { profileApi, type PartnerSection, type PublicProfile } from "@/lib/profile-api";
import { useLocale } from "@/lib/locale";
import { fmtNumber, type UiLocale } from "../record/kit";
import { PARTNER_FACT_KEY, PARTNER_FACT_VALUE_MAX, PARTNER_FACTS_MAX } from "../reviews/limits";
import type { Fleet } from "./fleet";

type Fact = PartnerSection["declared"][number];

/** "storage_pb" reads "storage pb". */
export function factLabel(key: string): string {
  return key.replace(/_/g, " ");
}

export type FactProblem = "key" | "value" | "dup" | null;

/** What is wrong with each draft row, in order; null when the row can be saved. */
export function factProblems(rows: Fact[]): FactProblem[] {
  const seen = new Map<string, number>();
  rows.forEach((r) => seen.set(r.key.trim(), (seen.get(r.key.trim()) ?? 0) + 1));
  return rows.map((r) => {
    const key = r.key.trim();
    const value = r.value.trim();
    if (!PARTNER_FACT_KEY.test(key)) return "key";
    if (!value || value.length > PARTNER_FACT_VALUE_MAX) return "value";
    if ((seen.get(key) ?? 0) > 1) return "dup";
    return null;
  });
}

function shortModel(model: string): string {
  return model.replace(/NVIDIA\s*/i, "").replace(/GeForce\s*/i, "").trim();
}

export function FacilitySection({ profile, fleet, code = "02" }: { profile: PublicProfile; fleet: Fleet | null; code?: string }) {
  const { t, displayLocale } = useLocale();
  const locale = displayLocale as UiLocale;
  const pc = locale === "fr" ? "\u202f%" : "%";
  const uid = useId().replace(/[^a-zA-Z0-9_-]/g, "");
  const partner = profile.partner;
  const [declared, setDeclared] = useState<Fact[]>(partner?.declared ?? []);
  const [draft, setDraft] = useState<Fact[] | null>(null);
  const [saving, setSaving] = useState(false);
  if (!partner) return null;
  const obs = partner.observed;
  const isOwner = profile.is_owner;

  const perHost = new Map<string, number>();
  for (const nd of fleet?.nodes ?? []) perHost.set(nd.hostId, (perHost.get(nd.hostId) ?? 0) + nd.gpus.length);
  const perMachine = perHost.size ? Math.max(...perHost.values()) : null;
  const top = fleet?.models[0];
  const majority = top && top[1] * 2 > fleet!.counts.total ? top[0] : null;
  const jobs = t("profile.partner.ev_jobs");
  const worker = t("profile.partner.ev_worker");

  const observed: { key: string; k: string; v: string; e: string }[] = [
    {
      key: "gpus",
      k: t("profile.partner.o_gpus"),
      v: majority
        ? t("profile.partner.v_gpus_model", { n: fmtNumber(obs.gpus, locale), model: shortModel(majority) })
        : t("profile.partner.v_gpus", { n: fmtNumber(obs.gpus, locale) }),
      e: t("profile.partner.ev_verified", { n: fmtNumber(obs.gpus_verified, locale) }),
    },
    { key: "machines", k: t("profile.partner.o_machines"), v: fmtNumber(obs.hosts, locale), e: worker },
    ...(perMachine ? [{ key: "per", k: t("profile.partner.o_per_machine"), v: t("profile.partner.v_per_machine", { n: perMachine }), e: worker }] : []),
    ...(fleet && fleet.models.length > 1
      ? [
          {
            key: "models",
            k: t("profile.partner.o_models"),
            v: fleet.models
              .slice(0, 3)
              .map(([m, c]) => `${shortModel(m)} × ${fmtNumber(c, locale)}`)
              .join(" · "),
            e: worker,
          },
        ]
      : []),
    ...(obs.uptime_30d_pct != null
      ? [{ key: "uptime", k: t("profile.partner.o_uptime"), v: `${fmtNumber(obs.uptime_30d_pct, locale, 2)}${pc}`, e: jobs }]
      : []),
    ...(obs.job_success_pct != null
      ? [{ key: "success", k: t("profile.partner.o_success"), v: `${fmtNumber(obs.job_success_pct, locale, 1)}${pc}`, e: jobs }]
      : []),
    { key: "hours", k: t("profile.partner.o_hours"), v: t("profile.partner.v_hours", { n: fmtNumber(Math.round(obs.hours_served), locale) }), e: jobs },
  ];

  const problems = draft ? factProblems(draft) : [];
  const canSave = !!draft && draft.length <= PARTNER_FACTS_MAX && problems.every((p) => p === null);

  const save = async () => {
    if (!draft || !canSave || saving) return;
    setSaving(true);
    try {
      const res = await profileApi.setPartnerFacts(draft.map((r) => ({ key: r.key.trim(), value: r.value.trim() })));
      setDeclared(res.declared);
      setDraft(null);
      toast.success(t("profile.partner.saved"));
    } catch (e) {
      toast.error(e instanceof Error && e.message ? e.message : t("profile.partner.save_failed"));
    } finally {
      setSaving(false);
    }
  };

  const edit = (i: number, patch: Partial<Fact>) => setDraft((d) => (d ? d.map((r, j) => (j === i ? { ...r, ...patch } : r)) : d));
  const problemText = (p: FactProblem) =>
    p === "key"
      ? t("profile.partner.err_key")
      : p === "value"
        ? t("profile.partner.err_value", { max: PARTNER_FACT_VALUE_MAX })
        : p === "dup"
          ? t("profile.partner.err_dup")
          : "";

  return (
    <section id="facility" aria-labelledby={`pgx-fac-${uid}`}>
      <div id={`pgx-fac-${uid}`} className="pgx-mono pgx-sl">
        <b>[ {code} ]</b>
        <i />
        {t("profile.partner.facility_label")}
      </div>
      <div className="pgx-pt-two" style={{ marginTop: 32 }}>
        <div data-testid="facility-observed">
          <div className="pgx-mono pgx-pt-fhead is-observed">
            <Check size={16} strokeWidth={2.4} aria-hidden="true" />
            {t("profile.partner.observed_head")}
          </div>
          <dl className="pgx-pt-dl">
            {observed.map((o) => (
              <div key={o.key} className="pgx-pt-row" data-fact={o.key}>
                <dt className="pgx-mono">{o.k}</dt>
                <dd>{o.v}</dd>
                <span className="pgx-mono pgx-pt-ev">{o.e}</span>
              </div>
            ))}
          </dl>
        </div>

        <div data-testid="facility-declared">
          <div className="pgx-mono pgx-pt-fhead is-declared">
            <PenLine size={16} strokeWidth={2} aria-hidden="true" />
            {t("profile.partner.declared_head")}
          </div>
          {draft ? (
            <div className="pgx-pt-edit">
              {draft.map((r, i) => {
                const p = problems[i];
                const errId = `pgx-fact-err-${uid}-${i}`;
                return (
                  <div key={i} className="pgx-pt-edit-row">
                    <input
                      className="pgx-pt-input is-key"
                      value={r.key}
                      maxLength={40}
                      onChange={(e) => edit(i, { key: e.target.value.toLowerCase().replace(/[\s-]+/g, "_") })}
                      aria-label={t("profile.partner.edit_key")}
                      placeholder={t("profile.partner.edit_key_placeholder")}
                      aria-invalid={p === "key" || p === "dup"}
                      aria-describedby={p ? errId : undefined}
                    />
                    <input
                      className="pgx-pt-input"
                      value={r.value}
                      maxLength={PARTNER_FACT_VALUE_MAX}
                      onChange={(e) => edit(i, { value: e.target.value })}
                      aria-label={t("profile.partner.edit_value")}
                      aria-invalid={p === "value"}
                      aria-describedby={p ? errId : undefined}
                    />
                    <button
                      type="button"
                      className="pgx-btn pgx-btn-sec"
                      style={{ minHeight: 40, padding: "0 12px" }}
                      onClick={() => setDraft((d) => (d ? d.filter((_, j) => j !== i) : d))}
                      aria-label={t("profile.partner.remove_fact", { fact: factLabel(r.key) || String(i + 1) })}
                    >
                      <Trash2 size={14} strokeWidth={2} aria-hidden="true" />
                    </button>
                    {p && (r.key || r.value) ? (
                      <span id={errId} className="pgx-pt-edit-err">
                        {problemText(p)}
                      </span>
                    ) : null}
                  </div>
                );
              })}
              <div className="pgx-pt-edit-foot">
                <button
                  type="button"
                  className="pgx-btn pgx-btn-sec"
                  onClick={() => setDraft((d) => (d ? [...d, { key: "", value: "" }] : d))}
                  disabled={draft.length >= PARTNER_FACTS_MAX}
                  title={draft.length >= PARTNER_FACTS_MAX ? t("profile.partner.err_max", { max: PARTNER_FACTS_MAX }) : undefined}
                >
                  <Plus size={14} strokeWidth={2} aria-hidden="true" />
                  {t("profile.partner.add_fact")}
                </button>
                <span style={{ display: "flex", gap: 10 }}>
                  <button type="button" className="pgx-btn pgx-btn-sec" onClick={() => setDraft(null)} disabled={saving}>
                    {t("profile.partner.cancel")}
                  </button>
                  <button type="button" className="pgx-btn pgx-btn-pri" onClick={save} disabled={!canSave || saving}>
                    {t("profile.partner.save_facts")}
                  </button>
                </span>
              </div>
            </div>
          ) : (
            <>
              {declared.length ? (
                <dl className="pgx-pt-dl">
                  {declared.map((d) => (
                    <div key={d.key} className="pgx-pt-row is-declared" data-fact={d.key}>
                      <dt className="pgx-mono">{factLabel(d.key)}</dt>
                      <dd>{d.value}</dd>
                    </div>
                  ))}
                </dl>
              ) : (
                <p className="pgx-pt-fnote" style={{ textTransform: "none", letterSpacing: 0, fontSize: 14 }}>
                  {isOwner ? t("profile.partner.declared_empty_owner") : t("profile.partner.declared_empty")}
                </p>
              )}
              {declared.length ? <p className="pgx-mono pgx-pt-fnote">{t("profile.partner.declared_note")}</p> : null}
              {isOwner ? (
                <button
                  type="button"
                  className="pgx-btn pgx-btn-sec"
                  style={{ marginTop: 18 }}
                  onClick={() => setDraft(declared.length ? declared.map((d) => ({ ...d })) : [{ key: "", value: "" }])}
                >
                  <PenLine size={14} strokeWidth={2} aria-hidden="true" />
                  {t("profile.partner.edit_facts")}
                </button>
              ) : null}
            </>
          )}
        </div>
      </div>
    </section>
  );
}
