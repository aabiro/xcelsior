"use client";

import { useCallback, useEffect, useMemo, useState } from "react";
import { AlertTriangle, Clock, History, RefreshCw, RotateCcw, SlidersHorizontal } from "lucide-react";
import { toast } from "sonner";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Badge } from "@/components/ui/badge";
import { Input, Select, TextArea } from "@/components/ui/input";
import { cn } from "@/lib/utils";
import * as api from "@/lib/api";
import { ApiError } from "@/lib/api";
import {
  type ConfigHistoryEntry,
  type ConfigPreview,
  type Draft,
  type DurationUnit,
  type PriceBookGpuType,
  type PricingConfigState,
  type SettingCatalogItem,
  type SettingValue,
  type SettingValues,
  changeKey,
  changesOf,
  describeRange,
  draftOf,
  durationUnitsFor,
  entryEditor,
  formatDollars,
  formatSetting,
  ruleInWords,
  sameValue,
  settingValues,
} from "@/lib/pricing-settings";

const SUFFIX: Partial<Record<string, string>> = { percent: "%", multiple: "×", days: "days", hours: "hours" };

function when(iso: string | null | undefined): string {
  if (!iso) return "—";
  return new Date(iso).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" });
}

function sentence(text: string): string {
  return text ? text[0].toUpperCase() + text.slice(1) : text;
}

function message(error: unknown, fallback: string): string {
  return error instanceof ApiError || error instanceof Error ? error.message : fallback;
}

export default function AdminBillingSettingsPage() {
  const [config, setConfig] = useState<PricingConfigState | null>(null);
  const [history, setHistory] = useState<ConfigHistoryEntry[] | null>(null);
  const [failed, setFailed] = useState<string | null>(null);
  const [drafts, setDrafts] = useState<Record<string, Draft>>({});
  const [preview, setPreview] = useState<{ key: string; changes: SettingValues; result: ConfigPreview } | null>(null);
  const [refusal, setRefusal] = useState<string | null>(null);
  const [reason, setReason] = useState("");
  const [busy, setBusy] = useState<"preview" | "save" | null>(null);
  const [gpuTypes, setGpuTypes] = useState<PriceBookGpuType[] | null>(null);

  const load = useCallback(async () => {
    try {
      const [state, past] = await Promise.all([api.fetchPricingConfig(), api.fetchPricingConfigHistory()]);
      setConfig(state);
      setHistory(past.configs);
      setFailed(null);
    } catch (error) {
      setFailed(message(error, "The billing settings could not be read."));
    }
  }, []);

  useEffect(() => {
    let active = true;
    Promise.all([api.fetchPricingConfig(), api.fetchPricingConfigHistory()])
      .then(([state, past]) => {
        if (!active) return;
        setConfig(state);
        setHistory(past.configs);
      })
      .catch((error) => {
        if (active) setFailed(message(error, "The billing settings could not be read."));
      });
    return () => {
      active = false;
    };
  }, []);

  const catalog = useMemo(() => config?.catalog ?? [], [config]);
  const labels = useMemo(() => Object.fromEntries(catalog.map((item) => [item.setting, item.label])), [catalog]);
  // A change is saved over the newest config: the one waiting for the publish, else the one in force.
  const base = useMemo(() => (config ? settingValues(catalog, config.waiting ?? config.in_force) : {}), [catalog, config]);
  // The config the fields are compared with, and so the one a save names as its base: a config
  // saved by someone else since the page read it is a conflict, never silently built on.
  const baseVersion = config ? (config.waiting ?? config.in_force).config_version : null;
  const inForce = useMemo(() => (config ? settingValues(catalog, config.in_force) : {}), [catalog, config]);
  const { changes, errors } = useMemo(() => changesOf(catalog, drafts, base), [catalog, drafts, base]);
  const changed = Object.keys(changes);
  const refused = Object.keys(errors).length > 0;
  const key = changeKey(changes);
  // A preview holds while the changes and the config they are made on are the ones it was made of:
  // a Refresh that reads a newer config asks for a new preview before anything is saved over it.
  const current = preview && preview.key === key && preview.result.based_on === baseVersion ? preview : null;

  // Unsaved edits are not lost to a closed tab without a warning.
  useEffect(() => {
    if (!changed.length) return;
    const warn = (event: BeforeUnloadEvent) => {
      event.preventDefault();
    };
    window.addEventListener("beforeunload", warn);
    return () => window.removeEventListener("beforeunload", warn);
  }, [changed.length]);

  const groups = useMemo(() => {
    const ordered: { group: string; items: SettingCatalogItem[] }[] = [];
    for (const item of catalog) {
      const last = ordered[ordered.length - 1];
      if (last && last.group === item.group) last.items.push(item);
      else ordered.push({ group: item.group, items: [item] });
    }
    return ordered;
  }, [catalog]);

  const edit = (item: SettingCatalogItem, update: (draft: Draft) => Draft) => {
    setRefusal(null);
    setDrafts((all) => ({ ...all, [item.setting]: update(all[item.setting] ?? draftOf(item, base[item.setting])) }));
  };
  const reset = (setting: string) =>
    setDrafts((all) => {
      const next = { ...all };
      delete next[setting];
      return next;
    });

  const runPreview = async () => {
    if (!changed.length || refused) return;
    setBusy("preview");
    setRefusal(null);
    try {
      const response = await api.previewPricingConfig(changes);
      if (response.preview.based_on !== baseVersion) {
        // Someone saved a config after this page read the settings: the fields were compared
        // with an older one, so read the settings again before anything is previewed over it.
        setPreview(null);
        toast.error(
          `Config ${response.preview.based_on} was saved after this page read the settings. They are read again: check your changes and preview again.`,
        );
        await load();
        return;
      }
      setPreview({ key, changes, result: response.preview });
      if (response.preview.price_rows.length && !gpuTypes) {
        api
          .fetchPriceBookGpuTypes()
          .then((found) => setGpuTypes(found.gpu_types))
          .catch(() => setGpuTypes([]));
      }
    } catch (error) {
      setPreview(null);
      if (error instanceof ApiError && error.status === 422) setRefusal(ruleInWords(error.message, labels));
      else toast.error(message(error, "The change could not be previewed."));
    } finally {
      setBusy(null);
    }
  };

  const save = async () => {
    if (!current || !reason.trim() || current.result.changes_nothing || baseVersion === null) return;
    setBusy("save");
    try {
      // The config the fields were compared with: the server refuses it (409) if another was saved since.
      const saved = await api.savePricingConfig(current.changes, baseVersion, reason.trim());
      toast.success(`Saved as config ${saved.config_version}. It takes effect ${when(saved.preview.takes_effect_at)}.`);
      setDrafts({});
      setPreview(null);
      setReason("");
      await load();
    } catch (error) {
      if (error instanceof ApiError && error.status === 409) {
        // Someone saved a config since this preview: read it, and preview over it.
        toast.error(`${error.message}. The settings are read again: preview the change again.`);
        setPreview(null);
        await load();
      } else if (error instanceof ApiError && error.status === 422) {
        setPreview(null);
        setRefusal(ruleInWords(error.message, labels));
      } else {
        toast.error(message(error, "The change could not be saved."));
      }
    } finally {
      setBusy(null);
    }
  };

  return (
    <div className="space-y-6 pb-24">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <div className="flex items-center gap-2">
            <SlidersHorizontal className="h-5 w-5 text-accent-cyan" />
            <h1 className="text-xl font-bold">Billing settings</h1>
          </div>
          <p className="mt-1 max-w-2xl text-sm text-text-muted">
            Every number billing runs on. A change is previewed first, saved as a new config with a reason, and takes
            effect at the next daily publish. Nothing charges, pays or locks by it before then.
          </p>
        </div>
        <Button size="sm" variant="outline" onClick={() => void load()}>
          <RefreshCw className="h-3.5 w-3.5" /> Refresh
        </Button>
      </div>

      {failed ? (
        <Card>
          <CardContent className="py-10 text-center text-sm text-text-muted" role="alert">
            {failed}
          </CardContent>
        </Card>
      ) : !config ? (
        <div className="h-28 rounded-xl bg-surface skeleton-pulse" />
      ) : (
        <>
          <Card data-testid="config-status">
            <CardContent className="grid gap-3 py-4 text-sm sm:grid-cols-3">
              <div>
                <p className="text-xs uppercase tracking-wider text-text-muted">In force</p>
                <p className="font-medium">Config {config.in_force.config_version}</p>
                <p className="text-xs text-text-muted">
                  {config.live_book === null ? "No book published yet" : `Live book ${config.live_book}`}
                </p>
              </div>
              <div>
                <p className="text-xs uppercase tracking-wider text-text-muted">Next publish</p>
                <p className="flex items-center gap-1.5 font-medium">
                  <Clock className="h-3.5 w-3.5 text-text-muted" /> {when(config.next_publish_at)}
                </p>
                <p className="text-xs text-text-muted">With config {config.next_publish_config_version}</p>
              </div>
              <div>
                <p className="text-xs uppercase tracking-wider text-text-muted">Waiting</p>
                {config.waiting ? (
                  <>
                    <p className="font-medium">Config {config.waiting.config_version}</p>
                    <p className="text-xs text-text-muted">
                      Saved, not yet in force. Changes here are made on top of it.
                      {config.waiting.take_notice_ends_at
                        ? ` Its take changes no sooner than ${when(config.waiting.take_notice_ends_at)}, after hosts' notice.`
                        : ""}
                    </p>
                  </>
                ) : (
                  <p className="text-text-muted">Nothing waiting</p>
                )}
              </div>
            </CardContent>
          </Card>

          {groups.map(({ group, items }) => (
            <section key={group} aria-labelledby={`group-${group}`}>
              <h2
                id={`group-${group}`}
                className="mb-2 text-sm font-semibold uppercase tracking-wider text-text-muted"
              >
                {group}
              </h2>
              <Card>
                <CardContent className="divide-y divide-border/40 p-0">
                  {items.map((item) => (
                    <SettingRow
                      key={item.setting}
                      item={item}
                      base={base[item.setting]}
                      inForce={inForce[item.setting]}
                      draft={drafts[item.setting]}
                      errors={errors[item.setting]}
                      edited={item.setting in changes}
                      labels={labels}
                      onEdit={(update) => edit(item, update)}
                      onReset={() => reset(item.setting)}
                    />
                  ))}
                </CardContent>
              </Card>
            </section>
          ))}

          {current ? (
            <PreviewPanel
              preview={current.result}
              catalog={catalog}
              gpuTypes={gpuTypes}
              reason={reason}
              onReason={setReason}
              saving={busy === "save"}
              onSave={() => void save()}
            />
          ) : null}

          <HistoryPanel history={history} catalog={catalog} />

          {changed.length || refused || refusal ? (
            <div className="fixed inset-x-0 bottom-0 z-30 border-t border-border bg-card/95 px-4 py-3 backdrop-blur">
              <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-3">
                <div className="text-sm">
                  {refusal ? (
                    <p className="flex items-center gap-1.5 text-accent-red" role="alert">
                      <AlertTriangle className="h-4 w-4" /> {refusal}
                    </p>
                  ) : refused ? (
                    <p className="text-accent-red">Fix the highlighted values to preview.</p>
                  ) : (
                    <p>
                      {changed.length} {changed.length === 1 ? "setting" : "settings"} changed.{" "}
                      <span className="text-text-muted">
                        {current ? "Previewed: give a reason to save." : "Preview to see what moves."}
                      </span>
                    </p>
                  )}
                </div>
                <div className="flex gap-2">
                  <Button
                    size="sm"
                    variant="ghost"
                    onClick={() => {
                      setDrafts({});
                      setPreview(null);
                      setRefusal(null);
                    }}
                  >
                    Discard changes
                  </Button>
                  <Button size="sm" onClick={() => void runPreview()} disabled={!changed.length || refused || busy !== null}>
                    {busy === "preview" ? "Previewing…" : current ? "Preview again" : "Preview"}
                  </Button>
                </div>
              </div>
            </div>
          ) : null}
        </>
      )}
    </div>
  );
}

function SettingRow({
  item,
  base,
  inForce,
  draft,
  errors,
  edited,
  labels,
  onEdit,
  onReset,
}: {
  item: SettingCatalogItem;
  base: SettingValue;
  inForce: SettingValue;
  draft: Draft | undefined;
  errors: Record<string, string> | undefined;
  edited: boolean;
  labels: Record<string, string>;
  onEdit: (update: (draft: Draft) => Draft) => void;
  onReset: () => void;
}) {
  const shown = draft ?? draftOf(item, base);
  const range = item.edited_as.endsWith("_table") ? null : describeRange(item);
  const rules = [...new Set(item.rules.map((rule) => ruleInWords(rule.says, labels)))];
  const waitingDiffers = !sameValue(base, inForce);
  const errorId = `${item.setting}-error`;

  return (
    <div
      data-setting={item.setting}
      className={cn("grid gap-3 px-4 py-4 md:grid-cols-[minmax(0,1fr)_minmax(0,22rem)]", edited && "bg-accent-cyan/5")}
    >
      <div className="min-w-0">
        <div className="flex flex-wrap items-center gap-2">
          <p className="font-medium">{item.label}</p>
          {edited ? <Badge variant="info">Changed</Badge> : null}
        </div>
        <p className="mt-0.5 text-sm text-text-secondary">{sentence(item.decides)}.</p>
        <p className="mt-1 text-xs text-text-muted">
          In force: {formatSetting(item.edited_as, inForce)}
          {waitingDiffers ? ` · waiting: ${formatSetting(item.edited_as, base)}` : ""}
          {range ? ` · allowed: ${range}` : ""}
        </p>
        {rules.length ? (
          <details className="mt-1 text-xs text-text-muted">
            <summary className="cursor-pointer select-none">How it is checked</summary>
            <ul className="mt-1 list-disc space-y-0.5 pl-5">
              {rules.map((rule) => (
                <li key={rule}>{sentence(rule)}</li>
              ))}
            </ul>
          </details>
        ) : null}
      </div>
      <div className="min-w-0">
        <div className="flex items-start gap-2">
          <div className="min-w-0 flex-1">
            <Editor item={item} draft={shown} errors={errors} errorId={errorId} onEdit={onEdit} />
          </div>
          {draft ? (
            <Button size="icon" variant="ghost" onClick={onReset} aria-label={`Undo the change to ${item.label}`}>
              <RotateCcw className="h-4 w-4" />
            </Button>
          ) : null}
        </div>
        {edited ? <p className="mt-1 text-xs text-text-muted">Was {formatSetting(item.edited_as, base)}</p> : null}
        {errors?.[""] ? (
          <p id={errorId} className="mt-1 text-xs text-accent-red" role="alert">
            {sentence(errors[""])}
          </p>
        ) : null}
      </div>
    </div>
  );
}

function Editor({
  item,
  draft,
  errors,
  errorId,
  onEdit,
}: {
  item: SettingCatalogItem;
  draft: Draft;
  errors: Record<string, string> | undefined;
  errorId: string;
  onEdit: (update: (draft: Draft) => Draft) => void;
}) {
  const invalid = Boolean(errors?.[""]);
  if (draft.kind === "switch") {
    return (
      <button
        type="button"
        role="switch"
        aria-checked={draft.on}
        aria-label={item.label}
        onClick={() => onEdit(() => ({ kind: "switch", on: !draft.on }))}
        className={cn(
          "relative inline-flex h-6 w-11 shrink-0 items-center rounded-full transition-colors duration-200",
          draft.on ? "bg-emerald" : "bg-border",
        )}
      >
        <span
          className={cn(
            "inline-block h-4 w-4 rounded-full bg-white shadow-sm transition-transform duration-200",
            draft.on ? "translate-x-6" : "translate-x-1",
          )}
        />
      </button>
    );
  }
  if (draft.kind === "text") {
    return (
      <>
        <Input
        type={item.edited_as === "time" ? "time" : "text"}
        aria-label={item.label}
        aria-invalid={invalid}
        aria-describedby={invalid ? errorId : undefined}
        value={draft.text}
        list={item.edited_as === "time_zone" ? "billing-settings-time-zones" : undefined}
        onChange={(event) => onEdit(() => ({ kind: "text", text: event.target.value }))}
        className={cn(invalid && "border-accent-red")}
      />
        {item.edited_as === "time_zone" ? <TimeZones /> : null}
      </>
    );
  }
  if (draft.kind === "table") {
    const editor = entryEditor(item.edited_as);
    return (
      <div className="grid grid-cols-2 gap-2">
        {Object.entries(draft.texts).map(([entry, text]) => (
          <label key={entry} className="text-xs text-text-muted">
            <span className="capitalize">{entry}</span>
            <span className="relative mt-0.5 block">
              <Input
                inputMode="decimal"
                aria-label={`${item.label}: ${entry}`}
                aria-invalid={Boolean(errors?.[entry])}
                value={text}
                onChange={(event) =>
                  onEdit((current) =>
                    current.kind === "table"
                      ? { kind: "table", texts: { ...current.texts, [entry]: event.target.value } }
                      : current,
                  )
                }
                className={cn("pr-8", errors?.[entry] && "border-accent-red")}
              />
              <span className="pointer-events-none absolute inset-y-0 right-3 flex items-center text-text-muted">
                {SUFFIX[editor]}
              </span>
            </span>
            {errors?.[entry] ? (
              <span className="mt-0.5 block text-accent-red" role="alert">
                {sentence(errors[entry])}
              </span>
            ) : null}
          </label>
        ))}
      </div>
    );
  }
  const units = durationUnitsFor(item);
  return (
    <div className="flex gap-2">
      <span className="relative block flex-1">
        {item.edited_as === "money" ? (
          <span className="pointer-events-none absolute inset-y-0 left-3 flex items-center text-text-muted">$</span>
        ) : null}
        <Input
          inputMode="decimal"
          aria-label={item.label}
          aria-invalid={invalid}
          aria-describedby={invalid ? errorId : undefined}
          value={draft.text}
          onChange={(event) =>
            onEdit((current) => (current.kind === "number" ? { ...current, text: event.target.value } : current))
          }
          className={cn(item.edited_as === "money" && "pl-7", SUFFIX[item.edited_as] && "pr-14", invalid && "border-accent-red")}
        />
        {SUFFIX[item.edited_as] ? (
          <span className="pointer-events-none absolute inset-y-0 right-3 flex items-center text-text-muted">
            {SUFFIX[item.edited_as]}
          </span>
        ) : null}
      </span>
      {item.edited_as === "duration" ? (
        <Select
          aria-label={`${item.label} unit`}
          value={draft.unit}
          disabled={units.length === 1}
          onChange={(event) =>
            onEdit((current) =>
              current.kind === "number" ? { ...current, unit: event.target.value as DurationUnit } : current,
            )
          }
          className="w-28"
        >
          {units.map((unit) => (
            <option key={unit} value={unit}>
              {unit}
            </option>
          ))}
        </Select>
      ) : null}
    </div>
  );
}

function TimeZones() {
  const zones = useMemo(() => {
    const supported = (Intl as unknown as { supportedValuesOf?: (key: string) => string[] }).supportedValuesOf;
    return supported ? supported("timeZone") : [];
  }, []);
  return (
    <datalist id="billing-settings-time-zones">
      {zones.map((zone) => (
        <option key={zone} value={zone} />
      ))}
    </datalist>
  );
}

function PreviewPanel({
  preview,
  catalog,
  gpuTypes,
  reason,
  onReason,
  saving,
  onSave,
}: {
  preview: ConfigPreview;
  catalog: SettingCatalogItem[];
  gpuTypes: PriceBookGpuType[] | null;
  reason: string;
  onReason: (reason: string) => void;
  saving: boolean;
  onSave: () => void;
}) {
  const byName = Object.fromEntries(catalog.map((item) => [item.setting, item]));
  const gpuName = (id: number) => {
    const gpu = gpuTypes?.find((type) => type.gpu_type_id === id);
    return gpu ? `${gpu.gpu_model} ${gpu.vram_gb} GB ${gpu.form_factor}${gpu.high_frequency ? " high frequency" : ""}` : `GPU type ${id}`;
  };
  const takeMoves = !sameValue(preview.take.in_force.by_level, preview.take.new.by_level);
  // The server sends every row that differs, one whose limits or host payout alone change too.
  const moving = preview.price_rows.filter((row) => row.in_force?.list_rate_micros !== row.new?.list_rate_micros);
  const unmoved = preview.price_rows.length - moving.length;
  const shownRows = moving.slice(0, 50);
  const staleCopy = [
    !preview.take.copy.quotes_new && takeMoves ? "the take" : null,
    !preview.billing_copy.quotes_new ? "the billing settings" : null,
  ].filter(Boolean);

  return (
    <Card data-testid="config-preview">
      <CardHeader>
        <CardTitle className="text-base">What this change does</CardTitle>
      </CardHeader>
      <CardContent className="space-y-5 text-sm">
        {preview.changes_nothing ? (
          <p>This is the same as config {preview.based_on}: there is nothing to save.</p>
        ) : null}
        {preview.waiting !== null ? (
          <p className="text-text-muted">
            Saved over config {preview.based_on}, which is waiting for the publish, so its changes are kept. Each
            setting below is compared with config {preview.in_force}, the one in force.
          </p>
        ) : null}

        <table className="w-full text-left">
          <thead>
            <tr className="border-b border-border/60 text-xs uppercase tracking-wider text-text-muted">
              <th className="py-1.5 pr-3">Setting</th>
              <th className="py-1.5 pr-3">In force</th>
              <th className="py-1.5">After the change</th>
            </tr>
          </thead>
          <tbody>
            {Object.entries(preview.settings).map(([setting, values]) => {
              const item = byName[setting];
              return (
                <tr key={setting} className="border-b border-border/30 last:border-0">
                  <td className="py-1.5 pr-3 font-medium">{item?.label ?? setting}</td>
                  <td className="py-1.5 pr-3">{item ? formatSetting(item.edited_as, values.in_force) : String(values.in_force)}</td>
                  <td className="py-1.5">{item ? formatSetting(item.edited_as, values.new) : String(values.new)}</td>
                </tr>
              );
            })}
          </tbody>
        </table>

        {takeMoves ? (
          <div>
            <p className="font-medium">What each host level is taken</p>
            <ul className="mt-1 grid gap-1 sm:grid-cols-2">
              {Object.entries(preview.take.new.by_level).map(([level, bp]) => (
                <li key={level} className="capitalize">
                  {level}: {formatSetting("percent", preview.take.in_force.by_level[level])} →{" "}
                  {formatSetting("percent", bp)}
                </li>
              ))}
            </ul>
            {preview.take.notice_ends_at ? (
              <p className="mt-1 text-text-muted">
                Hosts are told first: the new take is in force no sooner than {when(preview.take.notice_ends_at)}.
              </p>
            ) : null}
          </div>
        ) : null}

        <div>
          <p className="font-medium">
            Prices that move at the next publish{" "}
            <span className="font-normal text-text-muted">(from today&apos;s inputs)</span>
          </p>
          {moving.length === 0 ? (
            <p className="text-text-muted">No price moves.</p>
          ) : (
            <div className="mt-1 overflow-x-auto">
              <table className="w-full text-left">
                <thead>
                  <tr className="border-b border-border/60 text-xs uppercase tracking-wider text-text-muted">
                    <th className="py-1.5 pr-3">GPU</th>
                    <th className="py-1.5 pr-3">Tier</th>
                    <th className="py-1.5 pr-3">Rate now</th>
                    <th className="py-1.5">Rate after</th>
                  </tr>
                </thead>
                <tbody>
                  {shownRows.map((row) => (
                    <tr key={`${row.gpu_type_id}-${row.tier}`} className="border-b border-border/30 last:border-0">
                      <td className="py-1.5 pr-3">{gpuName(row.gpu_type_id)}</td>
                      <td className="py-1.5 pr-3 capitalize">{row.tier}</td>
                      <td className="py-1.5 pr-3 font-mono">
                        {row.in_force ? `${formatDollars(row.in_force.list_rate_micros)}/hr` : "Not priced"}
                      </td>
                      <td className="py-1.5 font-mono">{row.new ? `${formatDollars(row.new.list_rate_micros)}/hr` : "Not priced"}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              {moving.length > shownRows.length ? (
                <p className="mt-1 text-text-muted">And {moving.length - shownRows.length} more.</p>
              ) : null}
            </div>
          )}
          {unmoved ? (
            <p className="mt-1 text-text-muted">
              {`${unmoved} other ${unmoved === 1 ? "price stays" : "prices stay"} the same, with new limits or a new host payout.`}
            </p>
          ) : null}
          {Object.keys(preview.held).length ? (
            <p className="mt-1 text-text-muted">
              Not repriced: {Object.entries(preview.held).map(([id, why]) => `${gpuName(Number(id))} (${why})`).join("; ")}.
            </p>
          ) : null}
        </div>

        <p className="flex items-center gap-1.5">
          <Clock className="h-4 w-4 text-text-muted" /> Takes effect at the publish on {when(preview.takes_effect_at)}.
        </p>

        {staleCopy.length ? (
          <p className="flex items-start gap-1.5 text-accent-gold">
            <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
            <span>
              The website, docs and product text still quote the old values for {staleCopy.join(" and ")} until their
              written copy is regenerated (api/scripts/snapshot_take_in_force.py) and released after this is in force.
            </span>
          </p>
        ) : null}

        {!preview.changes_nothing ? (
          <div className="space-y-2 border-t border-border/40 pt-4">
            <label className="block text-sm font-medium" htmlFor="billing-settings-reason">
              Why this change
            </label>
            <TextArea
              id="billing-settings-reason"
              rows={2}
              value={reason}
              onChange={(event) => onReason(event.target.value)}
              placeholder="Kept with the config for everyone who reads its history"
            />
            <Button onClick={onSave} disabled={!reason.trim() || saving}>
              {saving ? "Saving…" : "Save as a new config"}
            </Button>
          </div>
        ) : null}
      </CardContent>
    </Card>
  );
}

function HistoryPanel({ history, catalog }: { history: ConfigHistoryEntry[] | null; catalog: SettingCatalogItem[] }) {
  const byName = Object.fromEntries(catalog.map((item) => [item.setting, item]));
  return (
    <Card data-testid="config-history">
      <CardHeader>
        <CardTitle className="flex items-center gap-2 text-base">
          <History className="h-4 w-4 text-accent-violet" /> Recent changes
        </CardTitle>
      </CardHeader>
      <CardContent className="space-y-3 text-sm">
        {history === null ? (
          <p className="text-text-muted">The history could not be read.</p>
        ) : history.length === 0 ? (
          <p className="text-text-muted">No config has been saved.</p>
        ) : (
          history.map((entry) => (
            <div key={entry.config_version} className="border-b border-border/30 pb-3 last:border-0 last:pb-0">
              <div className="flex flex-wrap items-center gap-2">
                <p className="font-medium">Config {entry.config_version}</p>
                {entry.in_force ? (
                  <Badge variant="active">In force</Badge>
                ) : entry.newer_than_in_force ? (
                  <Badge variant="queued">Waiting for the publish</Badge>
                ) : entry.published ? (
                  <Badge variant="outline">Was in force</Badge>
                ) : (
                  <Badge variant="outline">Replaced before a publish</Badge>
                )}
                <p className="text-xs text-text-muted">
                  {when(entry.created_at)} · {entry.created_by}
                </p>
              </div>
              <p className="mt-0.5 text-text-secondary">{entry.reason}</p>
              {entry.changed && Object.keys(entry.changed).length ? (
                <ul className="mt-1 text-xs text-text-muted">
                  {Object.entries(entry.changed).map(([setting, values]) => {
                    const item = byName[setting];
                    const show = (value: SettingValue) => (item ? formatSetting(item.edited_as, value) : String(value));
                    return (
                      <li key={setting}>
                        {item?.label ?? setting}: {show(values.before)} → {show(values.after)}
                      </li>
                    );
                  })}
                </ul>
              ) : null}
            </div>
          ))
        )}
      </CardContent>
    </Card>
  );
}
