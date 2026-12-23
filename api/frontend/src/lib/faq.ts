/**
 * The help page's questions, and the figures their answers quote.
 *
 * Copy lives in the dictionaries (`faq.q_*` and `faq.a_*`); this file says
 * which questions there are, where they sit, and which machine problems
 * (hosts/host_issues.py codes, shown under Troubleshooting) each one points to.
 * Every figure an answer quotes comes from release-facts.json, which
 * api/scripts/generate_release_facts.py writes from the code that decides it,
 * so an answer cannot keep a number the platform no longer uses. The share a
 * host keeps and the check count are the placeholders every string may carry
 * ({hostKeepShare}, {hostKeepShareFr}, {verificationCheckCount}), filled by
 * `t()`; the rest are filled from {@link faqFacts}.
 *
 * An answer is plain text: paragraphs separated by a blank line, a line that
 * starts with "- " is a list item, and `backticks` mark a command.
 */

import releaseFacts from "./release-facts.json";
import { formatMicros } from "./format-units";

export const FAQ_CATEGORIES = ["hosting", "troubleshooting", "renting", "billing", "account"] as const;
export type FaqCategory = (typeof FAQ_CATEGORIES)[number];

export interface FaqEntry {
  /** The heading id: /faq#gpu-wont-connect. */
  id: string;
  category: Exclude<FaqCategory, "troubleshooting">;
  qKey: string;
  aKey: string;
  /** Troubleshooting sections this answer points to (issue codes). */
  related?: string[];
  /** Pages this answer points to; labels are dictionary keys. */
  links?: { href: string; labelKey: string }[];
}

export const FAQ_ENTRIES: FaqEntry[] = [
  {
    id: "gpu-wont-connect",
    category: "hosting",
    qKey: "faq.q_connect",
    aKey: "faq.a_connect",
    related: ["offline", "install_no_heartbeat", "install_network", "install_nvidia_driver", "install_docker"],
    links: [{ href: "/dashboard/hosting", labelKey: "faq.link_hosting" }],
  },
  {
    id: "machine-pending",
    category: "hosting",
    qKey: "faq.q_pending",
    aKey: "faq.a_pending",
    related: ["not_admitted", "never_verified"],
  },
  {
    id: "how-many-gpus",
    category: "hosting",
    qKey: "faq.q_how_many",
    aKey: "faq.a_how_many",
    links: [{ href: "/dashboard/hosting", labelKey: "faq.link_hosting" }],
  },
  {
    id: "machine-requirements",
    category: "hosting",
    qKey: "faq.q_requirements",
    aKey: "faq.a_requirements",
    related: ["install_platform", "install_dependencies", "install_nvidia_runtime"],
  },
  {
    id: "verification-failed",
    category: "hosting",
    qKey: "faq.q_verification",
    aKey: "faq.a_verification",
    related: [
      "gpu_identity",
      "cuda_readiness",
      "pcie_bandwidth",
      "thermal_stability",
      "network_quality",
      "allocatable_vram",
      "security_posture",
    ],
  },
  {
    id: "network-test",
    category: "hosting",
    qKey: "faq.q_network",
    aKey: "faq.a_network",
    related: ["network_quality", "network_ping_missing", "network_ping_blocked", "network_download_refused"],
  },
  {
    id: "machine-paused",
    category: "hosting",
    qKey: "faq.q_paused",
    aKey: "faq.a_paused",
    related: ["paused", "job_failure_hold", "identity_hold", "admin_hold"],
  },
  {
    id: "check-again",
    category: "hosting",
    qKey: "faq.q_waits",
    aKey: "faq.a_waits",
    related: ["checking", "check_deferred", "bench_not_run", "verification_overdue"],
  },
  {
    id: "use-my-gpu",
    category: "hosting",
    qKey: "faq.q_own_use",
    aKey: "faq.a_own_use",
    related: ["gpus_busy", "allocatable_vram"],
  },
  {
    id: "update-worker",
    category: "hosting",
    qKey: "faq.q_update",
    aKey: "faq.a_update",
    related: ["agent_update_available", "upgrade_failed"],
  },
  {
    id: "rental-failed",
    category: "hosting",
    qKey: "faq.q_rental_failed",
    aKey: "faq.a_rental_failed",
    related: [
      "rental_failed_host",
      "rental_failed_renter",
      "job_failure_hold",
      "docker_down",
      "disk_low",
      "gpu_unstable_under_load",
    ],
  },
  {
    id: "machine-offline",
    category: "hosting",
    qKey: "faq.q_offline",
    aKey: "faq.a_offline",
    related: [
      "offline",
      "gpu_lost",
      "driver_mismatch",
      "gpu_fell_off_bus",
      "credentials_refused",
      "host_sleeps",
      "clock_skew",
    ],
  },
  {
    id: "rent-first-gpu",
    category: "renting",
    qKey: "faq.q_rent_start",
    aKey: "faq.a_rent_start",
    links: [{ href: "/pricing", labelKey: "faq.link_pricing" }],
  },
  {
    id: "short-run-cost",
    category: "renting",
    qKey: "faq.q_rent_cost",
    aKey: "faq.a_rent_cost",
    links: [{ href: "/pricing", labelKey: "faq.link_pricing" }],
  },
  { id: "no-commitment", category: "renting", qKey: "faq.q_rent_commit", aKey: "faq.a_rent_commit" },
  { id: "renter-billing", category: "renting", qKey: "faq.q_rent_billing", aKey: "faq.a_rent_billing" },
  {
    id: "machine-failed-mid-run",
    category: "renting",
    qKey: "faq.q_rent_host_failure",
    aKey: "faq.a_rent_host_failure",
  },
  { id: "refunds", category: "renting", qKey: "faq.q_rent_refund", aKey: "faq.a_rent_refund" },
  {
    id: "what-i-keep",
    category: "billing",
    qKey: "faq.q_keep",
    aKey: "faq.a_keep",
    links: [{ href: "/pricing", labelKey: "faq.link_pricing" }],
  },
  {
    id: "payout-schedule",
    category: "billing",
    qKey: "faq.q_payout_often",
    aKey: "faq.a_payout_often",
    links: [{ href: "/dashboard/earnings", labelKey: "faq.link_earnings" }],
  },
  {
    id: "first-withdrawal",
    category: "billing",
    qKey: "faq.q_first_withdrawal",
    aKey: "faq.a_first_withdrawal",
  },
  {
    id: "payout-setup",
    category: "billing",
    qKey: "faq.q_payout_setup",
    aKey: "faq.a_payout_setup",
    links: [{ href: "/dashboard/earnings", labelKey: "faq.link_earnings" }],
  },
  {
    id: "two-step-sign-in",
    category: "account",
    qKey: "faq.q_two_step",
    aKey: "faq.a_two_step",
    links: [{ href: "/dashboard/settings#security", labelKey: "faq.link_security" }],
  },
  {
    id: "api-keys",
    category: "account",
    qKey: "faq.q_api_keys",
    aKey: "faq.a_api_keys",
    links: [{ href: "/dashboard/settings#api-keys", labelKey: "faq.link_api_keys" }],
  },
  {
    id: "delete-account",
    category: "account",
    qKey: "faq.q_delete",
    aKey: "faq.a_delete",
    links: [
      { href: "/deactivate", labelKey: "faq.link_deactivate" },
      { href: "/delete-data", labelKey: "faq.link_delete_data" },
    ],
  },
  {
    id: "reach-a-person",
    category: "account",
    qKey: "faq.q_person",
    aKey: "faq.a_person",
    links: [{ href: "/support", labelKey: "faq.link_support" }],
  },
];

type Locale = "en" | "fr";

function intlLocale(locale: Locale): string {
  return locale === "fr" ? "fr-CA" : "en-CA";
}

function number(value: number, locale: Locale): string {
  return new Intl.NumberFormat(intlLocale(locale), { maximumFractionDigits: 2 }).format(value);
}

function list(items: string[], locale: Locale): string {
  try {
    return new Intl.ListFormat(intlLocale(locale), { style: "long", type: "conjunction" }).format(items);
  } catch {
    return items.join(", ");
  }
}

/** Monday = 0, as hosts/ladder.py counts. 2024-01-01 was a Monday. */
function weekdayName(day: number, locale: Locale): string {
  const date = new Date(Date.UTC(2024, 0, 1 + day, 12));
  return new Intl.DateTimeFormat(intlLocale(locale), { weekday: "long", timeZone: "UTC" }).format(date);
}

function payoutDays(days: number[], locale: Locale, everyDay: string): string {
  if (days.length >= 7) return everyDay;
  return list(days.map((day) => weekdayName(day, locale)), locale);
}

function minutesList(values: number[], locale: Locale, unit: string): string {
  return `${list(values.map((v) => number(v, locale)), locale)} ${unit}`;
}

function hours(value: number, locale: Locale): string {
  return new Intl.NumberFormat(intlLocale(locale), { style: "unit", unit: "hour", unitDisplay: "long" }).format(value);
}

/**
 * The placeholders every answer may use, filled for `locale`. `everyDay` and
 * `minutes` are the dictionary's words for "every day" and "minutes".
 */
export function faqFacts(locale: Locale, words: { everyDay: string; minutes: string }): Record<string, string> {
  const f = releaseFacts;
  const v = f.verification;
  const weekdays = f.payoutWeekdaysByTier as Record<string, number[]>;
  const demotion = f.ladderDemotion as Record<string, { drops: number; days: number }>;
  return {
    maxGpus: number(f.maxGpusPerMachine, locale),
    minMbps: number(v.minNetworkThroughputMbps, locale),
    maxLoss: number(v.maxNetworkLossPct, locale),
    maxJitter: number(v.maxNetworkJitterMs, locale),
    maxTemp: number(v.maxGpuTempCelsius, locale),
    failThreshold: number(v.jobFailureThreshold, locale),
    failWindow: number(v.jobFailureWindowMinutes, locale),
    reverifyHours: number(v.reverifyIntervalHours, locale),
    retryBackoff: minutesList(v.retryBackoffMinutes, locale, words.minutes),
    networkBackoff: minutesList(v.networkRetryBackoffMinutes, locale, words.minutes),
    retryAttempts: number(v.networkRetryAttempts, locale),
    retryWaitSec: number(v.networkRetryWaitSec, locale),
    ownerChecks: number(v.ownerChecksPerHour, locale),
    payoutOperator: payoutDays(weekdays.operator ?? [], locale, words.everyDay),
    payoutVeteran: payoutDays(weekdays.veteran ?? [], locale, words.everyDay),
    payoutElite: payoutDays(weekdays.elite ?? [], locale, words.everyDay),
    payoutZenith: payoutDays(weekdays.zenith ?? [], locale, words.everyDay),
    veteranDrops: number(demotion.veteran?.drops ?? 0, locale),
    veteranDays: number(demotion.veteran?.days ?? 0, locale),
    eliteDrops: number(demotion.elite?.drops ?? 0, locale),
    eliteDays: number(demotion.elite?.days ?? 0, locale),
    holdDays: number(f.firstWithdrawalHoldDays, locale),
    minWithdrawal: formatMicros(f.minimumWithdrawalAmount * 1_000_000),
    creditTime: hours(f.hostFailureCredit.hours, locale),
    creditsPerWindow: number(f.hostFailureCredit.perWindow, locale),
    creditWindowDays: number(f.hostFailureCredit.windowDays, locale),
    offerMinutes: number(f.hostFailureCredit.offerMinutes, locale),
    supportEmail: "support@xcelsior.ca",
  };
}

/** An answer's blocks: a paragraph, or a list of items. */
export type AnswerBlock = { kind: "p"; text: string } | { kind: "ul"; items: string[] };

export function answerBlocks(text: string): AnswerBlock[] {
  const blocks: AnswerBlock[] = [];
  for (const chunk of text.split(/\n\s*\n/)) {
    const lines = chunk.split("\n").map((line) => line.trim()).filter(Boolean);
    let para: string[] = [];
    let items: string[] = [];
    const flushPara = () => {
      if (para.length) blocks.push({ kind: "p", text: para.join(" ") });
      para = [];
    };
    const flushItems = () => {
      if (items.length) blocks.push({ kind: "ul", items });
      items = [];
    };
    for (const line of lines) {
      if (line.startsWith("- ")) {
        flushPara();
        items.push(line.slice(2));
      } else {
        flushItems();
        para.push(line);
      }
    }
    flushPara();
    flushItems();
  }
  return blocks;
}

/** A line cut into plain text and `commands`. */
export function inlineCode(text: string): { text: string; code: boolean }[] {
  return text.split("`").map((part, index) => ({ text: part, code: index % 2 === 1 })).filter((p) => p.text);
}
