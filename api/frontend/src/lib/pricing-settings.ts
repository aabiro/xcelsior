/**
 * The billing settings page's units: each pricing config setting is stored as a
 * whole number (micros, basis points, seconds) and shown as dollars, a
 * percentage or days. Conversion is exact: text is read as a decimal into
 * whole numbers, never through a float, and a value that is not a whole number
 * of the stored unit is refused rather than rounded. The server checks every
 * value again with the rules it shows (GET /api/admin/price-book/config).
 */

export type SettingEditor =
  | "money"
  | "percent"
  | "percent_table"
  | "multiple"
  | "multiple_table"
  | "duration"
  | "days"
  | "hours"
  | "time"
  | "time_zone"
  | "switch";

export const MICROS_PER_DOLLAR = 1_000_000;
export const BP_PER_PERCENT = 100;
/** A multiple in basis points: 10000 is 1x, so 15000 is 1.5x. */
export const BP_PER_MULTIPLE = 10_000;

export const DURATION_UNITS = [
  { name: "days", seconds: 86_400 },
  { name: "hours", seconds: 3_600 },
  { name: "minutes", seconds: 60 },
  { name: "seconds", seconds: 1 },
] as const;
export type DurationUnit = (typeof DURATION_UNITS)[number]["name"];

/**
 * The largest number an integer column holds (price_book._INTEGER_MAX; a test
 * holds the two equal). A bigint column's limit is past what a JavaScript
 * number holds exactly, so for one any bound past Number.MAX_SAFE_INTEGER is
 * its limit.
 */
export const INTEGER_COLUMN_MAX = 2 ** 31 - 1;

export function columnMost(column: "integer" | "bigint" | null): number {
  return column === "integer" ? INTEGER_COLUMN_MAX : Number.MAX_SAFE_INTEGER;
}

export type Parsed = { ok: true; value: number } | { ok: false; error: string };

const DECIMAL = /^\s*(-?)(\d*)(?:\.(\d*))?\s*$/;

/** ``text`` times ``scale`` as a whole number, or why not. ``scale`` is a whole number. */
function scaled(text: string, scale: number, unit: string): Parsed {
  const match = DECIMAL.exec(text);
  if (!match || !(match[2] || match[3])) return { ok: false, error: "Enter a number" };
  const [, sign, whole = "", fraction = ""] = match;
  const denominator = BigInt(10) ** BigInt(fraction.length);
  const numerator = (BigInt(whole || "0") * denominator + BigInt(fraction || "0")) * BigInt(scale);
  if (numerator % denominator !== BigInt(0)) return { ok: false, error: `Not a whole number of ${unit}` };
  const magnitude = numerator / denominator;
  if (magnitude > BigInt(Number.MAX_SAFE_INTEGER)) return { ok: false, error: "Too large" };
  const value = Number(magnitude) * (sign ? -1 : 1);
  return { ok: true, value: value === 0 ? 0 : value };
}

/** Commas only where they group thousands: "1,234.50". */
const GROUPED = /^\s*-?[1-9]\d{0,2}(,\d{3})+(\.\d*)?\s*$/;

/**
 * "20", "$1,234.50" or ".5" as micros. A comma anywhere but between groups of
 * three digits is refused: "12,50" is how many people write 12.50, and dropping
 * its comma would make it 1250.
 */
export function dollarsToMicros(text: string): Parsed {
  const amount = text.replace(/^\s*\$/, "");
  if (amount.includes(",") && !GROUPED.test(amount)) {
    return { ok: false, error: "Write cents after a point, such as 12.50" };
  }
  return scaled(amount.replace(/,/g, ""), MICROS_PER_DOLLAR, "millionths of a dollar");
}

export function percentToBp(text: string): Parsed {
  return scaled(text.replace(/%\s*$/, ""), BP_PER_PERCENT, "hundredths of a percent");
}

/** "1.5", "1.5x" or "1.5×" as basis points (15000). */
export function multipleToBp(text: string): Parsed {
  return scaled(text.replace(/[x×]\s*$/i, ""), BP_PER_MULTIPLE, "ten-thousandths");
}

export function durationToSeconds(text: string, unit: DurationUnit): Parsed {
  const seconds = DURATION_UNITS.find((u) => u.name === unit)!.seconds;
  return scaled(text, seconds, "seconds");
}

export function wholeNumber(text: string): Parsed {
  return scaled(text, 1, "whole units");
}

/** ``value / scale`` as exact decimal text, at least ``minDecimals`` places. ``scale`` is a power of ten. */
function exact(value: number, scale: number, minDecimals = 0): string {
  const places = String(scale).length - 1;
  if (10 ** places !== scale) throw new Error(`exact() divides by a power of ten, not ${scale}`);
  const negative = value < 0;
  const magnitude = BigInt(Math.abs(value));
  const big = BigInt(scale);
  const whole = magnitude / big;
  let fraction = places ? (magnitude % big).toString().padStart(places, "0").replace(/0+$/, "") : "";
  if (fraction.length < minDecimals) fraction = fraction.padEnd(minDecimals, "0");
  return `${negative ? "-" : ""}${whole.toString()}${fraction ? `.${fraction}` : ""}`;
}

/** Micros as dollar text to type into a field: 20000000 is "20.00", 30000 is "0.03", 25000 is "0.025". */
export function microsToDollarText(micros: number): string {
  return exact(micros, MICROS_PER_DOLLAR, 2);
}

export function formatDollars(micros: number): string {
  const text = microsToDollarText(Math.abs(micros));
  const [whole, fraction] = text.split(".");
  return `${micros < 0 ? "-" : ""}$${BigInt(whole).toLocaleString("en-US")}.${fraction}`;
}

export function bpToPercentText(bp: number): string {
  return exact(bp, BP_PER_PERCENT);
}

export function formatPercent(bp: number): string {
  return `${bpToPercentText(bp)}%`;
}

export function bpToMultipleText(bp: number): string {
  return exact(bp, BP_PER_MULTIPLE);
}

export function formatMultiple(bp: number): string {
  return `${bpToMultipleText(bp)}×`;
}

/** The largest unit a duration is a whole number of: 604800 seconds is 7 days. */
export function durationUnitOf(seconds: number): DurationUnit {
  return (DURATION_UNITS.find((u) => seconds % u.seconds === 0) ?? DURATION_UNITS[3]).name;
}

export function formatDuration(seconds: number): string {
  const unit = DURATION_UNITS.find((u) => u.name === durationUnitOf(seconds))!;
  const count = seconds / unit.seconds;
  return `${count} ${count === 1 ? unit.name.replace(/s$/, "") : unit.name}`;
}

/** The editor one entry of a table setting is shown with. */
export function entryEditor(editor: SettingEditor): SettingEditor {
  if (editor === "percent_table") return "percent";
  if (editor === "multiple_table") return "multiple";
  return editor;
}

/** A setting's value as it reads on the page. */
export function formatSetting(editor: SettingEditor, value: unknown): string {
  if (typeof value === "boolean") return value ? "On" : "Off";
  if (typeof value === "number") {
    switch (entryEditor(editor)) {
      case "money":
        return formatDollars(value);
      case "percent":
        return formatPercent(value);
      case "multiple":
        return formatMultiple(value);
      case "duration":
        return formatDuration(value);
      case "days":
        return `${value} ${value === 1 ? "day" : "days"}`;
      case "hours":
        return `${value} ${value === 1 ? "hour" : "hours"}`;
      default:
        return String(value);
    }
  }
  if (typeof value === "string") return value;
  if (value && typeof value === "object") {
    return Object.entries(value as Record<string, number>)
      .map(([key, entry]) => `${key} ${formatSetting(entryEditor(editor), entry)}`)
      .join(", ");
  }
  return "—";
}

/** Text in a field as the setting's stored number, or why not. */
export function parseEntry(editor: SettingEditor, text: string, unit: DurationUnit = "days"): Parsed {
  switch (entryEditor(editor)) {
    case "money":
      return dollarsToMicros(text);
    case "percent":
      return percentToBp(text);
    case "multiple":
      return multipleToBp(text);
    case "duration":
      return durationToSeconds(text, unit);
    default:
      return wholeNumber(text);
  }
}

/** A stored number as the text its field starts with. */
export function entryText(editor: SettingEditor, value: number): string {
  switch (entryEditor(editor)) {
    case "money":
      return microsToDollarText(value);
    case "percent":
      return bpToPercentText(value);
    case "multiple":
      return bpToMultipleText(value);
    case "duration":
      return String(value / DURATION_UNITS.find((u) => u.name === durationUnitOf(value))!.seconds);
    default:
      return String(value);
  }
}

/** One guard on a setting, as the server enforces it (core/config_rules.py). */
export interface SettingRule {
  settings: string[];
  says: string;
  /** A range of one entry of a table setting: one tier's multiplier, one level's take. */
  entry: string | null;
  least: number | null;
  most: number | null;
  step: number | null;
  /** A check the server runs as code: the page shows only its words. */
  check: boolean;
}

/** One setting as the page shows it (price_book.settings_catalog). */
export interface SettingCatalogItem {
  setting: string;
  label: string;
  group: string;
  decides: string;
  unit: string;
  edited_as: SettingEditor;
  /**
   * The column type its numbers are held in. A rule bound at the column's own
   * limit is not a business limit, and the page leaves it out.
   */
  column: "integer" | "bigint" | null;
  rules: SettingRule[];
}

export type SettingValue = number | boolean | string | Record<string, number>;
export type SettingValues = Record<string, SettingValue>;

/** GET /api/admin/price-book/config */
export interface PricingConfigState {
  ok: boolean;
  /** The live book's version; null before the first publish. */
  live_book: number | null;
  in_force: SettingValues & { config_version: number };
  /** A saved config newer than the one in force, waiting for the next publish. */
  waiting: (SettingValues & { config_version: number; take_notice_ends_at: string | null }) | null;
  next_publish_at: string;
  next_publish_config_version: number;
  catalog: SettingCatalogItem[];
}

export interface PriceRowView {
  list_rate_micros: number;
  base_rate_micros: number;
  payout_topup_micros: number;
  set_by_hand: boolean;
  carried_over: boolean;
  floor_micros: number;
  ceiling_micros: number;
}

export interface TakeView {
  take_rate_bp: number;
  take_ladder_on: boolean;
  take_ladder_bp: Record<string, number>;
  by_level: Record<string, number>;
  single_bp: number | null;
}

export interface CopyView {
  config_version: number | null;
  quotes_new: boolean;
  unreadable?: string;
}

/** What saving a change would do (price_book.preview_config). */
export interface ConfigPreview {
  /** The config the change is applied over: the waiting one, else the one in force. */
  based_on: number;
  in_force: number;
  live_book: number | null;
  waiting: number | null;
  changes_nothing: boolean;
  /** Each setting that differs from the config in force. */
  settings: Record<string, { in_force: SettingValue; new: SettingValue }>;
  /** Each price the next publish would set differently, from today's inputs. */
  price_rows: { gpu_type_id: number; tier: string; in_force: PriceRowView | null; new: PriceRowView | null }[];
  held: Record<string, string>;
  take: { in_force: TakeView; new: TakeView; copy: CopyView; notice_ends_at: string | null };
  billing_copy: CopyView;
  takes_effect_at: string;
}

/** POST /api/admin/price-book/configs */
export interface ConfigPreviewResponse {
  ok: boolean;
  saved: false;
  preview: ConfigPreview;
}

export interface ConfigSavedResponse {
  ok: boolean;
  saved: true;
  config_version: number;
  preview: ConfigPreview;
}

/** One saved config (GET /api/admin/price-book/configs): who saved it, when, why, what it changed. */
export interface ConfigHistoryEntry {
  config_version: number;
  created_at: string;
  created_by: string;
  reason: string;
  in_force: boolean;
  newer_than_in_force: boolean;
  /** Whether any book was published with it; one replaced before a publish never was. */
  published: boolean;
  /** Each setting that differs from the config before it; null for the first config. */
  changed: Record<string, { before: SettingValue; after: SettingValue }> | null;
}

export interface PriceBookGpuType {
  gpu_type_id: number;
  gpu_model: string;
  vram_gb: number;
  form_factor: string;
  high_frequency: boolean;
  price_floor_micros: number | null;
  active: boolean;
}

/** The rules that are ranges of one setting, or of one ``entry`` of a table setting. */
function rangesOf(item: SettingCatalogItem, entry: string | null): SettingRule[] {
  return item.rules.filter((r) => !r.check && r.entry === entry);
}

/** The allowed values a setting's ranges give, in words: "$12.00 to $20.00, in steps of $0.01". */
export function describeRange(item: SettingCatalogItem, entry: string | null = null): string | null {
  const ranged = rangesOf(item, entry);
  if (!ranged.length) return null;
  const limit = columnMost(item.column);
  const leasts = ranged.map((r) => r.least).filter((v): v is number => v !== null);
  // A bound at the column's own limit is not a business limit: leave it out.
  const mosts = ranged.map((r) => r.most).filter((v): v is number => v !== null && v < limit);
  const steps = ranged.map((r) => r.step).filter((v): v is number => v !== null && v > 1);
  const step = steps.length ? Math.max(...steps) : null;
  let least = leasts.length ? Math.max(...leasts) : null;
  if (least !== null && step !== null) least = Math.ceil(least / step) * step;
  const most = mosts.length ? Math.min(...mosts) : null;
  const shown = (v: number) => formatSetting(entryEditor(item.edited_as), v);
  const parts: string[] = [];
  if (least !== null && most !== null) parts.push(`${shown(least)} to ${shown(most)}`);
  else if (least !== null) parts.push(`at least ${shown(least)}`);
  else if (most !== null) parts.push(`at most ${shown(most)}`);
  if (step !== null) parts.push(`in steps of ${shown(step)}`);
  return parts.length ? parts.join(", ") : null;
}

/**
 * The first range ``value`` is outside, in the server's order, or null. Only
 * for feedback while typing: the server checks every rule again, the checks
 * between settings included, before anything is saved.
 */
export function firstBrokenRange(item: SettingCatalogItem, value: number, entry: string | null = null): SettingRule | null {
  for (const rule of rangesOf(item, entry)) {
    if (rule.least !== null && value < rule.least) return rule;
    if (rule.most !== null && value > rule.most) return rule;
    if (rule.step !== null && value % rule.step !== 0) return rule;
  }
  return null;
}

/** A rule's words with each setting's config name replaced by its label: what the server says, readably. */
export function ruleInWords(says: string, labels: Record<string, string>): string {
  return Object.entries(labels)
    .sort(([a], [b]) => b.length - a.length)
    .reduce((text, [setting, label]) => text.split(setting).join(`"${label}"`), says);
}

// ── Editing ─────────────────────────────────────────────────────────────

/** What a setting's field holds while it is being edited. */
export type Draft =
  | { kind: "number"; text: string; unit: DurationUnit }
  | { kind: "table"; texts: Record<string, string> }
  | { kind: "switch"; on: boolean }
  | { kind: "text"; text: string };

/** The duration units a setting may be written in: one stored in whole days takes days only. */
export function durationUnitsFor(item: SettingCatalogItem): DurationUnit[] {
  return item.unit === "seconds (whole days)" ? ["days"] : DURATION_UNITS.map((u) => u.name);
}

/** The field a setting starts with: its value, written in its units. */
export function draftOf(item: SettingCatalogItem, value: SettingValue): Draft {
  if (item.edited_as === "switch") return { kind: "switch", on: value === true };
  if (item.edited_as === "time" || item.edited_as === "time_zone") return { kind: "text", text: String(value) };
  if (value && typeof value === "object") {
    return {
      kind: "table",
      texts: Object.fromEntries(Object.entries(value).map(([key, entry]) => [key, entryText(item.edited_as, entry)])),
    };
  }
  const number = Number(value);
  const unit = item.edited_as === "duration" ? durationUnitOf(number) : "days";
  const allowed = durationUnitsFor(item);
  return {
    kind: "number",
    text: entryText(item.edited_as, number),
    unit: allowed.includes(unit) ? unit : allowed[0],
  };
}

export type Read = { ok: true; value: SettingValue } | { ok: false; errors: Record<string, string> };

const TIME_OF_DAY = /^([01]\d|2[0-3]):[0-5]\d(:[0-5]\d)?$/;

/** One number typed into a field, or why the page refuses it before the server is asked. */
function readNumber(item: SettingCatalogItem, text: string, unit: DurationUnit, entry: string | null, labels: Record<string, string>): Parsed {
  const parsed = parseEntry(item.edited_as, text, unit);
  if (!parsed.ok) return parsed;
  if (Math.abs(parsed.value) > columnMost(item.column)) return { ok: false, error: "Too large for this setting" };
  const broken = firstBrokenRange(item, parsed.value, entry);
  return broken ? { ok: false, error: ruleInWords(broken.says, labels) } : parsed;
}

/**
 * The value a field holds, or each reason the page refuses it (by entry; ""
 * for a setting that is one value). The server checks every rule again,
 * including the checks between settings, when the change is previewed.
 */
export function readDraft(item: SettingCatalogItem, draft: Draft, labels: Record<string, string>): Read {
  switch (draft.kind) {
    case "switch":
      return { ok: true, value: draft.on };
    case "text": {
      const text = draft.text.trim();
      if (item.edited_as === "time" && !TIME_OF_DAY.test(text)) return { ok: false, errors: { "": "A time of day such as 09:00" } };
      if (!text) return { ok: false, errors: { "": "Name a time zone, such as America/Toronto" } };
      return { ok: true, value: text };
    }
    case "number": {
      const read = readNumber(item, draft.text, draft.unit, null, labels);
      return read.ok ? { ok: true, value: read.value } : { ok: false, errors: { "": read.error } };
    }
    case "table": {
      const value: Record<string, number> = {};
      const errors: Record<string, string> = {};
      for (const [entry, text] of Object.entries(draft.texts)) {
        const read = readNumber(item, text, "days", entry, labels);
        if (read.ok) value[entry] = read.value;
        else errors[entry] = read.error;
      }
      return Object.keys(errors).length ? { ok: false, errors } : { ok: true, value };
    }
  }
}

/** Whether two setting values are the same: a table by every entry. */
export function sameValue(a: SettingValue | undefined, b: SettingValue | undefined): boolean {
  if (a && b && typeof a === "object" && typeof b === "object") {
    const keys = Object.keys(a);
    return keys.length === Object.keys(b).length && keys.every((key) => (a as Record<string, number>)[key] === (b as Record<string, number>)[key]);
  }
  return a === b;
}

/** The settings a config's values hold, without its version and notice fields. */
export function settingValues(catalog: SettingCatalogItem[], config: SettingValues): SettingValues {
  return Object.fromEntries(catalog.map((item) => [item.setting, config[item.setting]]));
}

/**
 * The change the fields make: each setting whose value differs from ``base``
 * (the config the change is saved over), and each field the page refuses.
 * A table is sent whole: the server takes a table as one value.
 */
export function changesOf(
  catalog: SettingCatalogItem[],
  drafts: Record<string, Draft>,
  base: SettingValues,
): { changes: SettingValues; errors: Record<string, Record<string, string>> } {
  const labels = Object.fromEntries(catalog.map((item) => [item.setting, item.label]));
  const changes: SettingValues = {};
  const errors: Record<string, Record<string, string>> = {};
  for (const item of catalog) {
    const draft = drafts[item.setting];
    if (!draft) continue;
    const read = readDraft(item, draft, labels);
    if (!read.ok) errors[item.setting] = read.errors;
    else if (!sameValue(read.value, base[item.setting])) changes[item.setting] = read.value;
  }
  return { changes, errors };
}

/** A change written so two equal changes compare equal: a preview is of exactly this change. */
export function changeKey(changes: SettingValues): string {
  return JSON.stringify(
    Object.keys(changes)
      .sort()
      .map((setting) => {
        const value = changes[setting];
        return [setting, value && typeof value === "object" ? Object.entries(value).sort(([a], [b]) => a.localeCompare(b)) : value];
      }),
  );
}
