"use client";

import { Fragment, useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import Link from "next/link";
import {
  ArrowRight,
  BookOpen,
  ChevronRight,
  CreditCard,
  HelpCircle,
  Link2,
  Loader2,
  Mail,
  MessageCircle,
  RefreshCw,
  Search,
  Server,
  ShieldCheck,
  Ticket,
  Wrench,
  X,
  type LucideIcon,
} from "lucide-react";
import { m } from "@/components/marketing/motion";
import { ObfuscationSafeMailto, TextWithSafeEmails } from "@/components/marketing/ObfuscationSafeMailto";
import { CodeBlock } from "@/components/ui/code-block";
import { TicketForm } from "@/components/support/ticket-form";
import { useAuth } from "@/lib/auth";
import { useLocale } from "@/lib/locale";
import { FAQ_ENTRIES, answerBlocks, faqFacts, inlineCode, type FaqCategory, type FaqEntry } from "@/lib/faq";
import { highlightPieces, matches, queryTerms } from "@/lib/help-search";
import { fetchHostIssueHelp, issueAnchor, type HelpIssue } from "@/lib/support-api";
import "./faq.css";

const SUPPORT_EMAIL = "support@xcelsior.ca";

const CATEGORY_ICONS: Record<FaqCategory, LucideIcon> = {
  hosting: Server,
  troubleshooting: Wrench,
  renting: HelpCircle,
  billing: CreditCard,
  account: ShieldCheck,
};

const CATEGORIES: { key: FaqCategory; code: string }[] = [
  { key: "hosting", code: "01" },
  { key: "troubleshooting", code: "02" },
  { key: "renting", code: "03" },
  { key: "billing", code: "04" },
  { key: "account", code: "05" },
];

function SectionMarker({ code, label }: { code: string; label: string }) {
  return (
    <div className="site-marker">
      <span className="site-marker-code">[ {code} ]</span>
      <span className="site-marker-line" />
      <span>{label}</span>
    </div>
  );
}

function Highlighted({ text, terms }: { text: string; terms: string[] }) {
  return (
    <>
      {highlightPieces(text, terms).map((piece, index) =>
        piece.hit ? (
          <mark key={index} className="faq-mark">
            <TextWithSafeEmails text={piece.text} />
          </mark>
        ) : (
          // A text node, not a span: the words around a match keep their spaces in the button's accessible name.
          <Fragment key={index}>
            <TextWithSafeEmails text={piece.text} />
          </Fragment>
        ),
      )}
    </>
  );
}

/** One line of an answer: plain text and `commands`, each highlighted. */
function Inline({ text, terms }: { text: string; terms: string[] }) {
  return (
    <>
      {inlineCode(text).map((part, index) =>
        part.code ? (
          <code key={index} className="faq-code">
            <Highlighted text={part.text} terms={terms} />
          </code>
        ) : (
          <Highlighted key={index} text={part.text} terms={terms} />
        ),
      )}
    </>
  );
}

function AnswerText({ text, terms }: { text: string; terms: string[] }) {
  return (
    <>
      {answerBlocks(text).map((block, index) =>
        block.kind === "p" ? (
          <p key={index}>
            <Inline text={block.text} terms={terms} />
          </p>
        ) : (
          <ul key={index}>
            {block.items.map((item, i) => (
              <li key={i}>
                <Inline text={item} terms={terms} />
              </li>
            ))}
          </ul>
        ),
      )}
    </>
  );
}

function CopyLink({ id, label, copiedLabel }: { id: string; label: string; copiedLabel: string }) {
  const [copied, setCopied] = useState(false);
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null);
  useEffect(() => () => {
    if (timer.current) clearTimeout(timer.current);
  }, []);
  return (
    <button
      type="button"
      className="faq-item-link"
      data-copied={copied}
      aria-label={copied ? copiedLabel : label}
      title={copied ? copiedLabel : label}
      onClick={() => {
        const url = `${window.location.origin}/faq#${id}`;
        void navigator.clipboard?.writeText(url).then(() => {
          setCopied(true);
          if (timer.current) clearTimeout(timer.current);
          timer.current = setTimeout(() => setCopied(false), 1600);
        });
      }}
    >
      <Link2 className="h-4 w-4" aria-hidden />
    </button>
  );
}

function Item({
  id,
  open,
  onToggle,
  question,
  badge,
  terms,
  children,
  copyLabel,
  copiedLabel,
}: {
  id: string;
  open: boolean;
  onToggle: () => void;
  question: string;
  badge?: ReactNode;
  terms: string[];
  children: ReactNode;
  copyLabel: string;
  copiedLabel: string;
}) {
  return (
    <li id={id} className="faq-item" data-open={open}>
      <div className="faq-item-head">
        <button
          type="button"
          className="faq-item-button"
          aria-expanded={open}
          aria-controls={`${id}-answer`}
          onClick={onToggle}
        >
          <ChevronRight className="faq-item-chevron" aria-hidden />
          <span>
            <Highlighted text={question} terms={terms} />
          </span>
        </button>
        {badge}
        <CopyLink id={id} label={copyLabel} copiedLabel={copiedLabel} />
      </div>
      <div id={`${id}-answer`} className="faq-item-body" hidden={!open}>
        {children}
      </div>
    </li>
  );
}

type IssueState = { status: "loading" } | { status: "error" } | { status: "ready"; issues: HelpIssue[] };

/** The section id the API names for an issue, or the same id worked out from its code. */
function anchorOf(issue: HelpIssue): string {
  return issue.anchor || issueAnchor(issue.code);
}

function issueTexts(issue: HelpIssue): string[] {
  return [issue.title, issue.short ?? "", issue.plain, issue.who_label, ...issue.steps, ...issue.commands];
}

export function FaqContent() {
  const { t, locale } = useLocale();
  const { user } = useAuth();
  const [query, setQuery] = useState("");
  const [opened, setOpened] = useState<Set<string>>(() => new Set());
  const [issueState, setIssueState] = useState<IssueState>({ status: "loading" });
  const [issueLoad, setIssueLoad] = useState(0);
  const pendingHash = useRef<string>("");

  const facts = useMemo(
    () => faqFacts(locale, { everyDay: t("faq.every_day"), minutes: t("faq.minutes") }),
    [locale, t],
  );
  const terms = useMemo(() => queryTerms(query), [query]);
  const searching = terms.length > 0;

  // The troubleshooting guide is the host issue catalog, read in the page's language.
  useEffect(() => {
    let active = true;
    fetchHostIssueHelp(locale)
      .then((help) => {
        if (active) setIssueState({ status: "ready", issues: Array.isArray(help.issues) ? help.issues : [] });
      })
      .catch(() => {
        if (active) setIssueState({ status: "error" });
      });
    return () => {
      active = false;
    };
  }, [locale, issueLoad]);

  const issues = useMemo(() => (issueState.status === "ready" ? issueState.issues : []), [issueState]);
  const issuesByCode = useMemo(() => new Map(issues.map((issue) => [issue.code, issue])), [issues]);

  const open = useCallback((id: string) => {
    setOpened((current) => (current.has(id) ? current : new Set(current).add(id)));
  }, []);
  const toggle = useCallback((id: string) => {
    setOpened((current) => {
      const next = new Set(current);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  }, []);

  // A link to an answer (/faq#network-test, /faq#issue-offline) opens it and
  // scrolls to it; an issue's section waits for the guide to load. ?q= fills the search.
  useEffect(() => {
    const apply = () => {
      const id = decodeURIComponent(window.location.hash.slice(1));
      if (!id) return;
      if (id === "ask") return;
      pendingHash.current = id;
      open(id);
      const element = document.getElementById(id);
      if (element) {
        pendingHash.current = "";
        requestAnimationFrame(() => element.scrollIntoView({ behavior: "smooth", block: "start" }));
      }
    };
    const frame = requestAnimationFrame(() => {
      const q = new URLSearchParams(window.location.search).get("q");
      if (q) setQuery(q.slice(0, 120));
      apply();
    });
    window.addEventListener("hashchange", apply);
    return () => {
      cancelAnimationFrame(frame);
      window.removeEventListener("hashchange", apply);
    };
  }, [open]);

  useEffect(() => {
    const id = pendingHash.current;
    if (!id || issueState.status !== "ready") return;
    const frame = requestAnimationFrame(() => {
      const element = document.getElementById(id);
      if (element) {
        pendingHash.current = "";
        element.scrollIntoView({ behavior: "smooth", block: "start" });
      }
    });
    return () => cancelAnimationFrame(frame);
  }, [issueState]);

  // The search is shareable: ?q= follows what is typed, without a navigation.
  useEffect(() => {
    const timer = setTimeout(() => {
      const url = new URL(window.location.href);
      if (query.trim()) url.searchParams.set("q", query.trim());
      else url.searchParams.delete("q");
      if (url.toString() !== window.location.href) window.history.replaceState(window.history.state, "", url);
    }, 300);
    return () => clearTimeout(timer);
  }, [query]);

  const answers = useMemo(
    () =>
      new Map(
        FAQ_ENTRIES.map((entry) => [entry.id, { q: t(entry.qKey), a: t(entry.aKey, facts) }] as const),
      ),
    [t, facts],
  );

  const shownEntries = useMemo(
    () =>
      FAQ_ENTRIES.filter((entry) => {
        const copy = answers.get(entry.id);
        return copy ? matches([copy.q, copy.a], terms) : false;
      }),
    [answers, terms],
  );
  const shownIssues = useMemo(() => issues.filter((issue) => matches(issueTexts(issue), terms)), [issues, terms]);
  const resultCount = shownEntries.length + shownIssues.length;

  const isOpen = (id: string) => searching || opened.has(id);
  const copyLabel = t("faq.copy_link");
  const copiedLabel = t("faq.link_copied");

  const renderEntry = (entry: FaqEntry) => {
    const copy = answers.get(entry.id);
    if (!copy) return null;
    const related = (entry.related ?? []).map((code) => issuesByCode.get(code)).filter((i): i is HelpIssue => Boolean(i));
    return (
      <Item
        key={entry.id}
        id={entry.id}
        open={isOpen(entry.id)}
        onToggle={() => toggle(entry.id)}
        question={copy.q}
        terms={terms}
        copyLabel={copyLabel}
        copiedLabel={copiedLabel}
      >
        <AnswerText text={copy.a} terms={terms} />
        {entry.links?.length ? (
          <div className="faq-links">
            {entry.links.map((link) => (
              <Link key={link.href} href={link.href}>
                {t(link.labelKey)}
                <ArrowRight className="h-3.5 w-3.5" aria-hidden />
              </Link>
            ))}
          </div>
        ) : null}
        {related.length ? (
          <div className="faq-related">
            <span className="faq-related-label">{t("faq.related")}</span>
            {related.map((issue) => (
              <a key={issue.code} href={`#${anchorOf(issue)}`}>
                <Wrench className="h-3.5 w-3.5" aria-hidden />
                {issue.title}
              </a>
            ))}
          </div>
        ) : null}
      </Item>
    );
  };

  const renderIssue = (issue: HelpIssue) => {
    const id = anchorOf(issue);
    return (
      <Item
        key={issue.code}
        id={id}
        open={isOpen(id)}
        onToggle={() => toggle(id)}
        question={issue.title}
        terms={terms}
        copyLabel={copyLabel}
        copiedLabel={copiedLabel}
        badge={
          <span className="faq-who" data-who={issue.who}>
            {issue.who_label}
          </span>
        }
      >
        <p>
          <Highlighted text={issue.plain} terms={terms} />
        </p>
        {issue.steps.length ? (
          <>
            <h4 className="faq-subhead">{t("faq.issue_steps")}</h4>
            <ol>
              {issue.steps.map((step, index) => (
                <li key={index}>
                  <Highlighted text={step} terms={terms} />
                </li>
              ))}
            </ol>
          </>
        ) : null}
        {issue.commands.length ? (
          <>
            <h4 className="faq-subhead">{t("faq.issue_commands")}</h4>
            <div className="faq-commands">
              {issue.commands.map((command) => (
                <CodeBlock
                  key={command}
                  filename={t("faq.issue_terminal")}
                  code={command}
                  language="shell"
                  className="site-marketing-code"
                />
              ))}
            </div>
          </>
        ) : null}
      </Item>
    );
  };

  const sections = CATEGORIES.map(({ key, code }) => {
    if (key === "troubleshooting") {
      const body =
        issueState.status === "loading" ? (
          <p role="status" className="faq-status">
            <Loader2 className="h-4 w-4 animate-spin" aria-hidden />
            {t("faq.issues_loading")}
          </p>
        ) : issueState.status === "error" ? (
          <div role="alert" className="faq-status">
            <span>{t("faq.issues_error")}</span>
            <button
              type="button"
              className="site-button site-button-ghost"
              style={{ padding: "8px 14px" }}
              onClick={() => {
                setIssueState({ status: "loading" });
                setIssueLoad((n) => n + 1);
              }}
            >
              <RefreshCw className="h-4 w-4" aria-hidden />
              {t("faq.issues_retry")}
            </button>
          </div>
        ) : (
          <ul className="faq-list">{shownIssues.map(renderIssue)}</ul>
        );
      // While searching, a guide still loading or failed is not shown; a loaded
      // guide with no match hides like any other topic.
      if (searching && (issueState.status !== "ready" || shownIssues.length === 0)) return null;
      return (
        <section key={key} id={`topic-${key}`} className="site-rails site-section" aria-labelledby={`topic-${key}-title`}>
          <SectionMarker code={code} label={t(`faq.cat_${key}`)} />
          <h2 id={`topic-${key}-title`} className="sr-only">
            {t(`faq.cat_${key}`)}
          </h2>
          <p className="faq-section-desc">{t(`faq.cat_${key}_desc`)}</p>
          {body}
        </section>
      );
    }
    const entries = shownEntries.filter((entry) => entry.category === key);
    if (entries.length === 0) return null;
    return (
      <section key={key} id={`topic-${key}`} className="site-rails site-section" aria-labelledby={`topic-${key}-title`}>
        <SectionMarker code={code} label={t(`faq.cat_${key}`)} />
        <h2 id={`topic-${key}-title`} className="sr-only">
          {t(`faq.cat_${key}`)}
        </h2>
        <p className="faq-section-desc">{t(`faq.cat_${key}_desc`)}</p>
        <ul className="faq-list">{entries.map(renderEntry)}</ul>
      </section>
    );
  });

  return (
    <>
      <section className="site-hero">
        <div className="site-grid-bg" aria-hidden />
        <div className="site-container">
          <div className="site-rails site-hero-rails" style={{ gridTemplateColumns: "1fr" }}>
            <m.div initial={{ opacity: 0, y: 24 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.5, ease: "easeOut" }}>
              <div className="site-pill">
                <BookOpen className="site-pill-icon" />
                <span>{t("faq.badge")}</span>
              </div>
              <h1 className="site-hero-title">{t("faq.title")}</h1>
              <p className="site-hero-copy" style={{ maxWidth: 760 }}>
                {t("faq.subtitle")}
              </p>
              <form className="faq-search" role="search" onSubmit={(event) => event.preventDefault()}>
                <label htmlFor="faq-search" className="sr-only">
                  {t("faq.search_label")}
                </label>
                <Search className="faq-search-icon" aria-hidden />
                <input
                  id="faq-search"
                  type="search"
                  className="faq-search-input"
                  value={query}
                  onChange={(event) => setQuery(event.target.value)}
                  placeholder={t("faq.search_placeholder")}
                  autoComplete="off"
                  spellCheck={false}
                  maxLength={120}
                />
                {query ? (
                  <button type="button" className="faq-search-clear" aria-label={t("faq.search_clear")} onClick={() => setQuery("")}>
                    <X className="h-4 w-4" aria-hidden />
                  </button>
                ) : null}
              </form>
              {searching ? (
                <p className="faq-results" role="status" aria-live="polite">
                  {resultCount === 1
                    ? t("faq.results_one", { query: query.trim() })
                    : t("faq.results_many", { count: resultCount, query: query.trim() })}
                </p>
              ) : (
                <nav className="faq-chips" aria-label={t("faq.topics")}>
                  {CATEGORIES.map(({ key }) => {
                    const Icon = CATEGORY_ICONS[key];
                    return (
                      <a key={key} href={`#topic-${key}`} className="faq-chip">
                        <Icon aria-hidden />
                        {t(`faq.cat_${key}`)}
                      </a>
                    );
                  })}
                  <a href="#ask" className="faq-chip">
                    <Ticket aria-hidden />
                    {t("faq.ask_title")}
                  </a>
                </nav>
              )}
            </m.div>
          </div>
        </div>
      </section>

      <div className="site-container">
        {searching && resultCount === 0 ? (
          <section className="site-rails site-section">
            <div className="faq-empty" role="status">
              <h2>{t("faq.no_results_title", { query: query.trim() })}</h2>
              <p>{t("faq.no_results_body")}</p>
              <a href="#ask" className="site-button site-button-primary" style={{ padding: "12px 18px" }}>
                <Ticket className="h-4 w-4" aria-hidden />
                {t("faq.no_results_cta")}
              </a>
            </div>
          </section>
        ) : null}

        {sections}

        <section id="ask" className="site-rails site-section" aria-labelledby="ask-title" style={{ scrollMarginTop: 96 }}>
          <SectionMarker code="06" label={t("faq.ask_marker")} />
          <h2 id="ask-title" className="site-card-title" style={{ fontSize: 30 }}>
            {t("faq.ask_title")}
          </h2>
          <p className="faq-section-desc">{t("faq.ask_desc")}</p>
          <div className="faq-ask-grid">
            <TicketForm variant="site" returnTo="/faq#ask" />
            <div className="faq-ask-side">
              {user ? (
                <div className="faq-side-card">
                  <h3>
                    <Ticket aria-hidden />
                    {t("faq.ask_my_tickets")}
                  </h3>
                  <p>{t("faq.ask_my_tickets_desc")}</p>
                  <Link href="/dashboard/support" className="site-button site-button-ghost">
                    {t("faq.ask_my_tickets_action")}
                    <ArrowRight className="h-4 w-4" aria-hidden />
                  </Link>
                </div>
              ) : null}
              <div className="faq-side-card">
                <h3>
                  <Mail aria-hidden />
                  {t("faq.ask_email_title")}
                </h3>
                <p>
                  <TextWithSafeEmails text={t("faq.ask_email_desc")} />
                </p>
                <ObfuscationSafeMailto href={`mailto:${SUPPORT_EMAIL}`} className="site-button site-button-ghost">
                  {t("faq.ask_email_action")}
                </ObfuscationSafeMailto>
              </div>
              <div className="faq-side-card">
                <h3>
                  <MessageCircle aria-hidden />
                  {t("faq.ask_chat_title")}
                </h3>
                <p>{t("faq.ask_chat_desc")}</p>
                <button
                  type="button"
                  className="site-button site-button-ghost"
                  onClick={() => window.dispatchEvent(new CustomEvent("open-chat-widget"))}
                >
                  {t("faq.ask_chat_action")}
                </button>
              </div>
            </div>
          </div>
        </section>
      </div>
    </>
  );
}
