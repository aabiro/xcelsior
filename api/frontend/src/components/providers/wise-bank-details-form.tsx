"use client";

import { useCallback, useEffect, useMemo, useRef, useState, type FormEvent } from "react";
import { Landmark, Loader2, ShieldCheck } from "lucide-react";
import { toast } from "sonner";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import * as api from "@/lib/api";
import { errorMessage } from "@/lib/api-errors";
import { useLocale } from "@/lib/locale";

/**
 * Bank details for Wise payouts, in the form Wise defines for the currency.
 *
 * The fields come from Wise's account requirements, so a new currency or a
 * changed requirement needs no change here. A field Wise marks as changing the
 * form (person or business, country) asks Wise for the fields again. The
 * details go to Wise when saved; Xcelsior keeps only Wise's recipient id and a
 * masked summary. See `wise_payouts.set_bank_recipient`.
 *
 * Field names, choices and Wise's own error messages are Wise's words; the
 * form asks for them in the reader's language, and Wise answers in English
 * where it has no translation.
 */

const SELECT_TYPES = new Set(["select", "radio"]);

/** Wise lists the name among the fields (Accept-Minor-Version 1); a recipient carries it beside the details. */
const NAME_KEY = "accountHolderName";

/** Every recipient is a person's or a business's; asked here when a route's form does not ask. */
const LEGAL_TYPE_KEY = "legalType";

function legalTypeField(t: (key: string) => string): api.WiseRequirementField {
  return {
    key: LEGAL_TYPE_KEY,
    name: t("dash.wise.bank.recipient_type"),
    type: "select",
    required: true,
    refreshRequirementsOnChange: false,
    displayFormat: null,
    example: null,
    minLength: null,
    maxLength: null,
    validationRegexp: null,
    valuesAllowed: [
      { key: "PRIVATE", name: t("dash.wise.bank.person") },
      { key: "BUSINESS", name: t("dash.wise.bank.business") },
    ],
  };
}

function fieldsOf(type: api.WiseRequirementType | undefined, legalType: api.WiseRequirementField): api.WiseRequirementField[] {
  if (!type) return [];
  const fields = type.fields.flatMap((f) => f.group);
  return fields.some((f) => f.key === LEGAL_TYPE_KEY) ? fields : [legalType, ...fields];
}

/** Wise's regexes are written for Java; one JavaScript cannot read is skipped, and Wise still checks. */
function matches(pattern: string | null, value: string): boolean {
  if (!pattern) return true;
  try {
    return new RegExp(pattern).test(value);
  } catch {
    return true;
  }
}

function problemWith(
  field: api.WiseRequirementField,
  value: string,
  t: (key: string, vars?: Record<string, string | number>) => string,
): string | null {
  const vars = { field: field.name };
  if (!value) return field.required ? t("dash.wise.bank.required", vars) : null;
  if (field.minLength != null && value.length < field.minLength) return t("dash.wise.bank.too_short", vars);
  if (field.maxLength != null && value.length > field.maxLength) return t("dash.wise.bank.too_long", vars);
  if (!matches(field.validationRegexp, value)) return t("dash.wise.bank.bad_format", vars);
  return null;
}

/** Wise's error `path` names a field ("IBAN", "address.city", sometimes with a "details." prefix). */
function keyForPath(path: string, keys: string[]): string | null {
  const bare = path.replace(/^details[./]/i, "").replaceAll("/", ".").toLowerCase();
  return keys.find((key) => key.toLowerCase() === bare) ?? null;
}

function detailOf(err: unknown): { code?: unknown; field_errors?: unknown } | undefined {
  if (!(err instanceof api.ApiError)) return undefined;
  const detail = (err.body as { detail?: unknown } | undefined)?.detail;
  return detail && typeof detail === "object" ? (detail as { code?: unknown; field_errors?: unknown }) : undefined;
}

function fieldErrorsOf(err: unknown): api.WiseFieldError[] {
  const fieldErrors = detailOf(err)?.field_errors;
  return Array.isArray(fieldErrors) ? (fieldErrors as api.WiseFieldError[]) : [];
}

export function WiseBankDetailsForm({
  providerId,
  currencies,
  initialCurrency,
  onSaved,
  onCancel,
}: {
  providerId: string;
  currencies: string[];
  initialCurrency: string;
  onSaved: () => void | Promise<void>;
  onCancel?: () => void;
}) {
  const { t, displayLocale } = useLocale();
  const [currency, setCurrency] = useState(initialCurrency);
  const [types, setTypes] = useState<api.WiseRequirementType[]>([]);
  const [typeKey, setTypeKey] = useState("");
  const [holder, setHolder] = useState("");
  const [values, setValues] = useState<Record<string, string>>({});
  const [loading, setLoading] = useState(true);
  const [refreshing, setRefreshing] = useState(false);
  const [saving, setSaving] = useState(false);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [formError, setFormError] = useState<string | null>(null);
  const [fieldErrors, setFieldErrors] = useState<Record<string, string>>({});
  const [otherErrors, setOtherErrors] = useState<string[]>([]);
  const request = useRef(0);

  const legalType = useMemo(() => legalTypeField(t), [t]);
  const selected = useMemo(() => types.find((type) => type.type === typeKey) ?? types[0], [types, typeKey]);
  const fields = useMemo(() => fieldsOf(selected, legalType), [selected, legalType]);
  /** Wise's own name field, with its rules, when the form lists one; otherwise our own input. */
  const wiseNamesHolder = fields.some((f) => f.key === NAME_KEY);
  const holderName = (wiseNamesHolder ? (values[NAME_KEY] ?? "") : holder).trim();

  const accept = useCallback((next: api.WiseRequirementType[], preferred: string) => {
    setTypes(next);
    setTypeKey(next.some((type) => type.type === preferred) ? preferred : (next[0]?.type ?? ""));
  }, []);

  useEffect(() => {
    const id = ++request.current;
    setLoading(true);
    setLoadError(null);
    setValues({});
    setFieldErrors({});
    setOtherErrors([]);
    api
      .fetchWiseBankRequirements(providerId, currency, displayLocale)
      .then((res) => {
        if (id === request.current) accept(res.types, "");
      })
      .catch((err) => {
        if (id === request.current) {
          setTypes([]);
          // "" stands for the translated fallback, shown at render.
          setLoadError(errorMessage(err, ""));
        }
      })
      .finally(() => {
        if (id === request.current) setLoading(false);
      });
  }, [providerId, currency, displayLocale, accept]);

  /** Only the fields of the account type on screen go to Wise. */
  const detailsFor = useCallback(
    (from: Record<string, string>, shown: api.WiseRequirementField[]) => {
      const out: Record<string, string> = {};
      for (const field of shown) {
        if (field.key === NAME_KEY) continue;
        const value = (from[field.key] ?? "").trim();
        if (value) out[field.key] = value;
      }
      return out;
    },
    [],
  );

  const refresh = async (next: Record<string, string>) => {
    if (!selected) return;
    const id = ++request.current;
    setRefreshing(true);
    try {
      const res = await api.refreshWiseBankRequirements(providerId, {
        currency,
        type: selected.type,
        account_holder_name: (wiseNamesHolder ? (next[NAME_KEY] ?? "") : holder).trim() || undefined,
        details: detailsFor(next, fields),
        lang: displayLocale,
      });
      if (id === request.current) accept(res.types, selected.type);
    } catch (err) {
      if (id === request.current) setFormError(errorMessage(err, t("dash.wise.bank.refresh_error")));
    } finally {
      if (id === request.current) setRefreshing(false);
    }
  };

  const setValue = (field: api.WiseRequirementField, value: string) => {
    const next = { ...values, [field.key]: value };
    setValues(next);
    setFieldErrors((prev) => {
      if (!(field.key in prev)) return prev;
      const rest = { ...prev };
      delete rest[field.key];
      return rest;
    });
    if (field.refreshRequirementsOnChange && SELECT_TYPES.has(field.type)) void refresh(next);
  };

  const handleSubmit = async (event: FormEvent) => {
    event.preventDefault();
    if (!selected) return;
    setFormError(null);
    setOtherErrors([]);
    const problems: Record<string, string> = {};
    if (!wiseNamesHolder && holderName.length < 2) problems[NAME_KEY] = t("dash.wise.bank.holder_required");
    for (const field of fields) {
      const problem = problemWith(field, (values[field.key] ?? "").trim(), t);
      if (problem) problems[field.key] = problem;
    }
    setFieldErrors(problems);
    if (Object.keys(problems).length) {
      setFormError(t("dash.wise.bank.check_fields"));
      return;
    }
    setSaving(true);
    try {
      await api.setWiseBankRecipient(providerId, {
        currency,
        type: selected.type,
        account_holder_name: holderName,
        details: detailsFor(values, fields),
        lang: displayLocale,
      });
      toast.success(t("dash.wise.bank.saved"));
      setValues({});
      await onSaved();
    } catch (err) {
      const keys = [...fields.map((f) => f.key), NAME_KEY];
      const byField: Record<string, string> = {};
      const other: string[] = [];
      for (const fe of fieldErrorsOf(err)) {
        const key = keyForPath(fe.path, keys);
        if (key) byField[key] = fe.message || t("dash.wise.bank.rejected_value");
        else if (fe.message) other.push(fe.message);
      }
      setFieldErrors(byField);
      setOtherErrors(other);
      // Wise's own messages sit on the fields; the summary line is ours, in the reader's language.
      setFormError(
        detailOf(err)?.code === "invalid_bank_details"
          ? t("dash.wise.bank.check_fields")
          : errorMessage(err, t("dash.wise.bank.save_error")),
      );
    } finally {
      setSaving(false);
    }
  };

  const inputClass =
    "h-9 w-full rounded-md border bg-background px-3 text-sm text-text-primary disabled:opacity-60";

  return (
    <form className="space-y-3" onSubmit={handleSubmit} data-testid="wise-bank-form" noValidate>
      <div className="flex items-start gap-2 text-xs text-text-secondary">
        <Landmark className="mt-0.5 h-3.5 w-3.5 shrink-0" />
        <p>{t("dash.wise.bank.intro")}</p>
      </div>

      <label className="block space-y-1">
        <span className="text-xs font-medium text-text-primary">{t("dash.wise.bank.currency_label")}</span>
        <select
          aria-label={t("dash.wise.bank.currency_label")}
          className={`${inputClass} border-border`}
          value={currency}
          onChange={(e) => setCurrency(e.target.value)}
          disabled={saving}
        >
          {currencies.map((code) => (
            <option key={code} value={code}>
              {code}
            </option>
          ))}
        </select>
      </label>

      {loading ? (
        <p className="flex items-center gap-2 text-xs text-text-muted">
          <Loader2 className="h-3.5 w-3.5 animate-spin" /> {t("dash.wise.bank.loading")}
        </p>
      ) : loadError !== null ? (
        <p className="text-xs text-accent-red" data-testid="wise-bank-load-error">
          {loadError || t("dash.wise.bank.load_error")}
        </p>
      ) : !selected ? (
        <p className="text-xs text-text-secondary">{t("dash.wise.bank.no_route", { currency })}</p>
      ) : (
        <>
          {types.length > 1 && (
            <label className="block space-y-1">
              <span className="text-xs font-medium text-text-primary">{t("dash.wise.bank.type_label")}</span>
              <select
                aria-label={t("dash.wise.bank.type_label")}
                className={`${inputClass} border-border`}
                value={selected.type}
                onChange={(e) => {
                  setTypeKey(e.target.value);
                  setFieldErrors({});
                }}
                disabled={saving}
              >
                {types.map((type) => (
                  <option key={type.type} value={type.type}>
                    {type.title}
                  </option>
                ))}
              </select>
            </label>
          )}
          {selected.usageInfo && <p className="text-xs text-text-muted">{selected.usageInfo}</p>}

          {!wiseNamesHolder && (
            <label className="block space-y-1">
              <span className="text-xs font-medium text-text-primary">{t("dash.wise.holder_label")}</span>
              <Input
                required
                autoComplete="name"
                aria-label={t("dash.wise.holder_label")}
                aria-invalid={Boolean(fieldErrors[NAME_KEY])}
                className={fieldErrors[NAME_KEY] ? "border-accent-red" : undefined}
                value={holder}
                onChange={(e) => {
                  setHolder(e.target.value);
                  setFieldErrors((prev) => {
                    if (!(NAME_KEY in prev)) return prev;
                    const rest = { ...prev };
                    delete rest[NAME_KEY];
                    return rest;
                  });
                }}
                disabled={saving}
              />
              {fieldErrors[NAME_KEY] && <span className="block text-xs text-accent-red">{fieldErrors[NAME_KEY]}</span>}
            </label>
          )}

          {fields.map((field) => {
            const error = fieldErrors[field.key];
            const value = values[field.key] ?? "";
            const border = error ? "border-accent-red" : "border-border";
            const options = (field.valuesAllowed ?? []).filter((o) => o.key);
            return (
              <label key={field.key} className="block space-y-1">
                <span className="text-xs font-medium text-text-primary">
                  {field.name}
                  {!field.required && <span className="font-normal text-text-muted"> {t("dash.wise.bank.optional")}</span>}
                </span>
                {SELECT_TYPES.has(field.type) && options.length ? (
                  <select
                    aria-label={field.name}
                    aria-invalid={Boolean(error)}
                    className={`${inputClass} ${border}`}
                    value={value}
                    onChange={(e) => setValue(field, e.target.value)}
                    disabled={saving}
                  >
                    <option value="">{t("dash.wise.bank.choose")}</option>
                    {options.map((o) => (
                      <option key={o.key} value={o.key}>
                        {o.name}
                      </option>
                    ))}
                  </select>
                ) : (
                  <Input
                    type={field.type === "date" ? "date" : "text"}
                    aria-label={field.name}
                    aria-invalid={Boolean(error)}
                    className={error ? "border-accent-red" : undefined}
                    placeholder={field.example ?? undefined}
                    maxLength={field.maxLength ?? undefined}
                    autoComplete={field.key === NAME_KEY ? "name" : "off"}
                    spellCheck={false}
                    value={value}
                    onChange={(e) => setValue(field, e.target.value)}
                    onBlur={() => {
                      if (field.refreshRequirementsOnChange && value.trim()) void refresh(values);
                    }}
                    disabled={saving}
                  />
                )}
                {error && <span className="block text-xs text-accent-red">{error}</span>}
              </label>
            );
          })}

          {refreshing && (
            <p className="flex items-center gap-2 text-xs text-text-muted">
              <Loader2 className="h-3 w-3 animate-spin" /> {t("dash.wise.bank.refreshing")}
            </p>
          )}
          {otherErrors.map((message) => (
            <p key={message} className="text-xs text-accent-red">{message}</p>
          ))}
          {formError && <p className="text-xs text-accent-red" data-testid="wise-bank-error">{formError}</p>}

          <div className="flex gap-2">
            <Button type="submit" size="sm" className="flex-1" disabled={saving || refreshing}>
              {saving ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <ShieldCheck className="h-3.5 w-3.5" />}
              {t("dash.wise.bank.save")}
            </Button>
            {onCancel && (
              <Button type="button" variant="ghost" size="sm" onClick={onCancel} disabled={saving}>
                {t("common.cancel")}
              </Button>
            )}
          </div>
        </>
      )}
    </form>
  );
}
