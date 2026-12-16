"use client";

import { useCallback, useEffect, useMemo, useRef, useState, type FormEvent } from "react";
import { Landmark, Loader2, ShieldCheck } from "lucide-react";
import { toast } from "sonner";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import * as api from "@/lib/api";
import { errorMessage } from "@/lib/api-errors";

/**
 * Bank details for Wise payouts, in the form Wise defines for the currency.
 *
 * The fields come from Wise's account requirements, so a new currency or a
 * changed requirement needs no change here. A field Wise marks as changing the
 * form (person or business, country) asks Wise for the fields again. The
 * details go to Wise when saved; Xcelsior keeps only Wise's recipient id and a
 * masked summary. See `wise_payouts.set_bank_recipient`.
 */

const SELECT_TYPES = new Set(["select", "radio"]);

/** Wise lists the name among the fields (Accept-Minor-Version 1); a recipient carries it beside the details. */
const NAME_KEY = "accountHolderName";

/** Every recipient is a person's or a business's; asked here when a route's form does not ask. */
const LEGAL_TYPE: api.WiseRequirementField = {
  key: "legalType",
  name: "Recipient type",
  type: "select",
  required: true,
  refreshRequirementsOnChange: false,
  displayFormat: null,
  example: null,
  minLength: null,
  maxLength: null,
  validationRegexp: null,
  valuesAllowed: [
    { key: "PRIVATE", name: "Person" },
    { key: "BUSINESS", name: "Business" },
  ],
};

function fieldsOf(type: api.WiseRequirementType | undefined): api.WiseRequirementField[] {
  if (!type) return [];
  const fields = type.fields.flatMap((f) => f.group);
  return fields.some((f) => f.key === LEGAL_TYPE.key) ? fields : [LEGAL_TYPE, ...fields];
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

function problemWith(field: api.WiseRequirementField, value: string): string | null {
  if (!value) return field.required ? `Enter ${field.name.toLowerCase()}` : null;
  if (field.minLength != null && value.length < field.minLength) return `${field.name} is too short`;
  if (field.maxLength != null && value.length > field.maxLength) return `${field.name} is too long`;
  if (!matches(field.validationRegexp, value)) return `${field.name} is not in the expected format`;
  return null;
}

/** Wise's error `path` names a field ("IBAN", "address.city", sometimes with a "details." prefix). */
function keyForPath(path: string, keys: string[]): string | null {
  const bare = path.replace(/^details[./]/i, "").replaceAll("/", ".").toLowerCase();
  return keys.find((key) => key.toLowerCase() === bare) ?? null;
}

function fieldErrorsOf(err: unknown): api.WiseFieldError[] {
  if (!(err instanceof api.ApiError)) return [];
  const detail = (err.body as { detail?: { field_errors?: unknown } } | undefined)?.detail;
  return Array.isArray(detail?.field_errors) ? (detail.field_errors as api.WiseFieldError[]) : [];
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

  const selected = useMemo(() => types.find((t) => t.type === typeKey) ?? types[0], [types, typeKey]);
  const fields = useMemo(() => fieldsOf(selected), [selected]);
  /** Wise's own name field, with its rules, when the form lists one; otherwise our own input. */
  const wiseNamesHolder = fields.some((f) => f.key === NAME_KEY);
  const holderName = (wiseNamesHolder ? (values[NAME_KEY] ?? "") : holder).trim();

  const accept = useCallback((next: api.WiseRequirementType[], preferred: string) => {
    setTypes(next);
    setTypeKey(next.some((t) => t.type === preferred) ? preferred : (next[0]?.type ?? ""));
  }, []);

  useEffect(() => {
    const id = ++request.current;
    setLoading(true);
    setLoadError(null);
    setValues({});
    setFieldErrors({});
    setOtherErrors([]);
    api
      .fetchWiseBankRequirements(providerId, currency)
      .then((res) => {
        if (id === request.current) accept(res.types, "");
      })
      .catch((err) => {
        if (id === request.current) {
          setTypes([]);
          setLoadError(errorMessage(err, "Wise's bank details form could not be loaded."));
        }
      })
      .finally(() => {
        if (id === request.current) setLoading(false);
      });
  }, [providerId, currency, accept]);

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
      });
      if (id === request.current) accept(res.types, selected.type);
    } catch (err) {
      if (id === request.current) setFormError(errorMessage(err, "Wise's form could not be updated."));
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
    if (!wiseNamesHolder && holderName.length < 2) problems[NAME_KEY] = "Enter the account holder's full name";
    for (const field of fields) {
      const problem = problemWith(field, (values[field.key] ?? "").trim());
      if (problem) problems[field.key] = problem;
    }
    setFieldErrors(problems);
    if (Object.keys(problems).length) {
      setFormError("Check the highlighted fields.");
      return;
    }
    setSaving(true);
    try {
      await api.setWiseBankRecipient(providerId, {
        currency,
        type: selected.type,
        account_holder_name: holderName,
        details: detailsFor(values, fields),
      });
      toast.success("Bank account saved at Wise. We emailed you to confirm the change.");
      setValues({});
      await onSaved();
    } catch (err) {
      const keys = [...fields.map((f) => f.key), NAME_KEY];
      const byField: Record<string, string> = {};
      const other: string[] = [];
      for (const fe of fieldErrorsOf(err)) {
        const key = keyForPath(fe.path, keys);
        if (key) byField[key] = fe.message || "Wise did not accept this value";
        else if (fe.message) other.push(fe.message);
      }
      setFieldErrors(byField);
      setOtherErrors(other);
      setFormError(errorMessage(err, "The bank account could not be saved."));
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
        <p>
          Enter the bank account you want to be paid to. Wise checks and keeps these details;
          Xcelsior keeps only a masked summary. A new account waits a few days before its first
          payout, and we email you about every change.
        </p>
      </div>

      <label className="block space-y-1">
        <span className="text-xs font-medium text-text-primary">Currency you receive</span>
        <select
          aria-label="Currency you receive"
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
          <Loader2 className="h-3.5 w-3.5 animate-spin" /> Asking Wise which details this currency needs…
        </p>
      ) : loadError ? (
        <p className="text-xs text-accent-red" data-testid="wise-bank-load-error">{loadError}</p>
      ) : !selected ? (
        <p className="text-xs text-text-secondary">
          Wise does not offer bank payouts in {currency} to this route. Choose another currency.
        </p>
      ) : (
        <>
          {types.length > 1 && (
            <label className="block space-y-1">
              <span className="text-xs font-medium text-text-primary">Account details type</span>
              <select
                aria-label="Account details type"
                className={`${inputClass} border-border`}
                value={selected.type}
                onChange={(e) => {
                  setTypeKey(e.target.value);
                  setFieldErrors({});
                }}
                disabled={saving}
              >
                {types.map((t) => (
                  <option key={t.type} value={t.type}>
                    {t.title}
                  </option>
                ))}
              </select>
            </label>
          )}
          {selected.usageInfo && <p className="text-xs text-text-muted">{selected.usageInfo}</p>}

          {!wiseNamesHolder && (
            <label className="block space-y-1">
              <span className="text-xs font-medium text-text-primary">Account holder&apos;s full name</span>
              <Input
                required
                autoComplete="name"
                aria-label="Account holder's full name"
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
                  {!field.required && <span className="font-normal text-text-muted"> (optional)</span>}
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
                    <option value="">Choose…</option>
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
              <Loader2 className="h-3 w-3 animate-spin" /> Updating the form for your answers…
            </p>
          )}
          {otherErrors.map((message) => (
            <p key={message} className="text-xs text-accent-red">{message}</p>
          ))}
          {formError && <p className="text-xs text-accent-red" data-testid="wise-bank-error">{formError}</p>}

          <div className="flex gap-2">
            <Button type="submit" size="sm" className="flex-1" disabled={saving || refreshing}>
              {saving ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <ShieldCheck className="h-3.5 w-3.5" />}
              Save bank account
            </Button>
            {onCancel && (
              <Button type="button" variant="ghost" size="sm" onClick={onCancel} disabled={saving}>
                Cancel
              </Button>
            )}
          </div>
        </>
      )}
    </form>
  );
}
