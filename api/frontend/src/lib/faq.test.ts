import { describe, expect, it } from "vitest";
import en from "./i18n/en";
import fr from "./i18n/fr";
import releaseFacts from "./release-facts.json";
import { withMcpToolCount } from "./mcp-tool-count";
import { FAQ_CATEGORIES, FAQ_ENTRIES, answerBlocks, faqFacts, inlineCode } from "./faq";
import { TICKET_BODY_MAX, TICKET_CATEGORIES, TICKET_SUBJECT_MAX, issueAnchor } from "./support-api";

const DICTIONARIES = { en, fr } as Record<"en" | "fr", Record<string, string>>;

function answer(locale: "en" | "fr", key: string): string {
  const dictionary = DICTIONARIES[locale];
  const facts = faqFacts(locale, { everyDay: dictionary["faq.every_day"], minutes: dictionary["faq.minutes"] });
  let text = withMcpToolCount(dictionary[key] ?? "");
  for (const [name, value] of Object.entries(facts)) text = text.replaceAll(`{${name}}`, value);
  return text;
}

describe("the help page's answers", () => {
  it("has a question and an answer in English and French for every entry, with unique ids", () => {
    const ids = FAQ_ENTRIES.map((entry) => entry.id);
    expect(new Set(ids).size).toBe(ids.length);
    for (const entry of FAQ_ENTRIES) {
      for (const locale of ["en", "fr"] as const) {
        expect(DICTIONARIES[locale][entry.qKey], `${locale} ${entry.qKey}`).toBeTruthy();
        expect(DICTIONARIES[locale][entry.aKey], `${locale} ${entry.aKey}`).toBeTruthy();
      }
      for (const link of entry.links ?? []) {
        expect(en[link.labelKey as keyof typeof en], link.labelKey).toBeTruthy();
      }
    }
  });

  it("fills every figure an answer names, so no reader sees a {placeholder}", () => {
    for (const entry of FAQ_ENTRIES) {
      for (const locale of ["en", "fr"] as const) {
        const text = `${answer(locale, entry.qKey)} ${answer(locale, entry.aKey)}`;
        expect(text, `${locale} ${entry.id}`).not.toMatch(/\{[A-Za-z]+\}/);
      }
    }
  });

  it("quotes the figures the code runs, read from release-facts.json", () => {
    const facts = faqFacts("en", { everyDay: "every day", minutes: "minutes" });
    expect(facts.maxGpus).toBe(String(releaseFacts.maxGpusPerMachine));
    expect(facts.minMbps).toBe(String(releaseFacts.verification.minNetworkThroughputMbps));
    expect(facts.holdDays).toBe(String(releaseFacts.firstWithdrawalHoldDays));
    expect(answer("en", "faq.a_how_many")).toContain(String(releaseFacts.maxGpusPerMachine));
    expect(answer("en", "faq.a_first_withdrawal")).toContain(String(releaseFacts.firstWithdrawalHoldDays));
  });

  it("names payout days the way hosts/ladder.py counts them, Monday first", () => {
    const facts = faqFacts("en", { everyDay: "every day", minutes: "minutes" });
    const names = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"];
    const tiers = releaseFacts.payoutWeekdaysByTier as Record<string, number[]>;
    const shown: Record<string, string> = {
      operator: facts.payoutOperator,
      veteran: facts.payoutVeteran,
      elite: facts.payoutElite,
      zenith: facts.payoutZenith,
    };
    for (const [tier, days] of Object.entries(tiers)) {
      if (days.length >= 7) {
        expect(shown[tier], tier).toBe("every day");
        continue;
      }
      for (const [day, name] of names.entries()) {
        if (days.includes(day)) expect(shown[tier], tier).toContain(name);
        else expect(shown[tier], tier).not.toContain(name);
      }
    }
  });

  it("gives every topic a title and a description in both languages", () => {
    for (const category of FAQ_CATEGORIES) {
      for (const locale of ["en", "fr"] as const) {
        expect(DICTIONARIES[locale][`faq.cat_${category}`]).toBeTruthy();
        expect(DICTIONARIES[locale][`faq.cat_${category}_desc`]).toBeTruthy();
      }
    }
    for (const entry of FAQ_ENTRIES) expect(FAQ_CATEGORIES).toContain(entry.category);
  });

  it("splits an answer into paragraphs and lists, and marks `commands` as code", () => {
    expect(answerBlocks("One.\n\n- a\n- b\n\nTwo.")).toEqual([
      { kind: "p", text: "One." },
      { kind: "ul", items: ["a", "b"] },
      { kind: "p", text: "Two." },
    ]);
    expect(inlineCode("Run `systemctl status x` now")).toEqual([
      { text: "Run ", code: false },
      { text: "systemctl status x", code: true },
      { text: " now", code: false },
    ]);
  });
});

describe("the ticket form's choices", () => {
  it("offers the categories and lengths core/support_tickets.py takes, each with a label in both languages", () => {
    expect(TICKET_CATEGORIES).toEqual(releaseFacts.supportTicket.categories);
    expect(TICKET_SUBJECT_MAX).toBe(releaseFacts.supportTicket.subjectMax);
    expect(TICKET_BODY_MAX).toBe(releaseFacts.supportTicket.bodyMax);
    for (const category of TICKET_CATEGORIES) {
      for (const locale of ["en", "fr"] as const) {
        expect(DICTIONARIES[locale][`faq.ticket_cat_${category}`], `${locale} ${category}`).toBeTruthy();
      }
    }
  });

  it("links an issue to its section the way hosts/host_issues.anchor() names it", () => {
    expect(issueAnchor("network_quality")).toBe("issue-network-quality");
    expect(issueAnchor("install_no_heartbeat")).toBe("issue-install-no-heartbeat");
  });
});
