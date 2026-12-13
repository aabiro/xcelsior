import { notFound } from "next/navigation";
import Link from "next/link";
import { ArrowLeft, Calendar, Clock, Info, Tag } from "lucide-react";
import type { Metadata } from "next";
import { getAllPosts, getPostBySlug, getRelatedPosts, metaDescription } from "@/lib/blog";
import { formatBlogDate } from "@/lib/format-date";

interface Props {
  params: Promise<{ slug: string }>;
}

export async function generateStaticParams() {
  return getAllPosts().map((post) => ({ slug: post.slug }));
}

export async function generateMetadata({ params }: Props): Promise<Metadata> {
  const { slug } = await params;
  const post = getPostBySlug(slug);
  if (!post) return { title: "Post Not Found" };
  const description = metaDescription(post);
  const title = post.seoTitle || post.title;
  const image = post.image ?? `/blog/${slug}/image`;
  return {
    title,
    description,
    keywords: post.tags,
    authors: [{ name: post.author }],
    alternates: { canonical: `https://xcelsior.ca/blog/${slug}` },
    openGraph: {
      title,
      description,
      type: "article",
      url: `https://xcelsior.ca/blog/${slug}`,
      siteName: "Xcelsior",
      publishedTime: post.date,
      modifiedTime: post.updated || post.date,
      authors: [post.author],
      tags: post.tags,
      images: [{ url: image, width: 1200, height: 630, alt: post.title }],
    },
    twitter: {
      card: "summary_large_image",
      title,
      description,
      images: [image],
    },
  };
}

export default async function BlogPostPage({ params }: Props) {
  const { slug } = await params;
  const post = getPostBySlug(slug);
  if (!post) notFound();

  const related = getRelatedPosts(post);
  const heroImage = post.image ?? `/blog/${slug}/image`;
  const minutes = readingMinutes(post.content);
  const url = `https://xcelsior.ca/blog/${slug}`;
  const jsonLd = {
    "@context": "https://schema.org",
    "@type": "BlogPosting",
    headline: post.seoTitle || post.title,
    description: post.description,
    datePublished: post.date,
    dateModified: post.updated || post.date,
    inLanguage: "en",
    url,
    author: { "@type": "Organization", name: post.author, url: "https://xcelsior.ca" },
    publisher: { "@id": "https://xcelsior.ca/#organization" },
    mainEntityOfPage: { "@type": "WebPage", "@id": url },
    keywords: post.tags.join(", "),
    image: post.image ? `https://xcelsior.ca${post.image}` : `https://xcelsior.ca/blog/${slug}/image`,
  };

  const breadcrumbLd = {
    "@context": "https://schema.org",
    "@type": "BreadcrumbList",
    itemListElement: [
      { "@type": "ListItem", position: 1, name: "Home", item: "https://xcelsior.ca" },
      { "@type": "ListItem", position: 2, name: "Blog", item: "https://xcelsior.ca/blog" },
      { "@type": "ListItem", position: 3, name: post.title, item: url },
    ],
  };

  return (
    <div className="site-container">
      <script
        type="application/ld+json"
        dangerouslySetInnerHTML={{ __html: JSON.stringify(jsonLd) }}
      />
      <script
        type="application/ld+json"
        dangerouslySetInnerHTML={{ __html: JSON.stringify(breadcrumbLd) }}
      />
      <section className="site-rails site-section site-article-shell">
        <Link href="/blog" className="site-article-back">
          <ArrowLeft className="site-meta-icon" /> Back to Blog
        </Link>

        <article className="site-article">
          <header className="site-article-header">
            <div className="site-blog-meta">
              <span className="site-blog-meta-item">
                <Calendar className="site-meta-icon" />
                {formatBlogDate(post.date, "en")}
              </span>
              <span>&middot;</span>
              <span>{post.author}</span>
              <span>&middot;</span>
              <span className="site-blog-meta-item">
                <Clock className="site-meta-icon" />
                {minutes} min read
              </span>
              {post.updated && post.updated !== post.date ? (
                <>
                  <span>&middot;</span>
                  <span>
                    Updated <time dateTime={post.updated}>{formatBlogDate(post.updated, "en")}</time>
                  </span>
                </>
              ) : null}
            </div>
            <h1 className="site-article-title">{post.title}</h1>
            <p className="site-article-description">{post.description}</p>
            <div className="site-blog-tags">
              {post.tags.map((tag) => (
                <span key={tag} className="site-blog-tag">
                  <Tag className="site-tag-icon" />
                  {tag}
                </span>
              ))}
            </div>
          </header>

          <figure className="site-article-hero">
            {/* eslint-disable-next-line @next/next/no-img-element */}
            <img
              src={heroImage}
              alt={post.title}
              width={1200}
              height={630}
              className="site-article-hero-img"
            />
          </figure>

          <div className="site-prose">{renderBlocks(parseBlocks(post.content))}</div>
        </article>

        {related.length > 0 ? (
          <nav className="site-article-related" aria-label="Related posts">
            <h2 className="site-prose-h2">Related posts</h2>
            <ul className="site-prose-list">
              {related.map((other) => (
                <li key={other.slug} className="site-prose-li site-prose-li-disc">
                  <Link href={`/blog/${other.slug}`} className="site-inline-link">
                    {other.title}
                  </Link>
                </li>
              ))}
            </ul>
          </nav>
        ) : null}

        <div className="site-article-footer">
          <Link href="/blog" className="site-article-back site-article-back-accent">
            <ArrowLeft className="site-meta-icon" /> All posts
          </Link>
        </div>
      </section>
    </div>
  );
}

type Block =
  | { kind: "h2" | "h3" | "p" | "quote"; text: string }
  | { kind: "hr" }
  | { kind: "code"; lang: string; code: string }
  | { kind: "ul" | "ol"; items: string[] }
  | { kind: "table"; rows: string[][] }
  | { kind: "img"; alt: string; src: string };

/** Average reading speed of 230 words a minute, rounded up, at least one. */
function readingMinutes(content: string): number {
  const words = content.split(/\s+/).filter(Boolean).length;
  return Math.max(1, Math.ceil(words / 230));
}

/**
 * Split post markdown into blocks. Fenced code stays whole (so diagrams keep
 * their line breaks), and consecutive list items share one ul or ol.
 */
function parseBlocks(content: string): Block[] {
  const blocks: Block[] = [];
  const lines = content.split("\n");
  for (let i = 0; i < lines.length; i++) {
    const trimmed = lines[i].trim();
    if (!trimmed) continue;

    const fence = /^```(\S*)$/.exec(trimmed);
    if (fence) {
      const code: string[] = [];
      while (++i < lines.length && !/^\s*```\s*$/.test(lines[i])) code.push(lines[i]);
      blocks.push({ kind: "code", lang: fence[1], code: code.join("\n") });
      continue;
    }

    const last = blocks[blocks.length - 1];
    const image = /^!\[([^\]]*)\]\(([^)\s]+)\)$/.exec(trimmed);
    if (image) blocks.push({ kind: "img", alt: image[1], src: image[2] });
    else if (trimmed.startsWith("### ")) blocks.push({ kind: "h3", text: trimmed.slice(4) });
    else if (trimmed.startsWith("## ")) blocks.push({ kind: "h2", text: trimmed.slice(3) });
    else if (trimmed === "---") blocks.push({ kind: "hr" });
    else if (trimmed.startsWith("> ")) blocks.push({ kind: "quote", text: trimmed.slice(2) });
    else if (/^[-*] /.test(trimmed)) {
      if (last?.kind === "ul") last.items.push(trimmed.slice(2));
      else blocks.push({ kind: "ul", items: [trimmed.slice(2)] });
    } else if (/^\d+\.\s/.test(trimmed)) {
      const text = trimmed.replace(/^\d+\.\s/, "");
      if (last?.kind === "ol") last.items.push(text);
      else blocks.push({ kind: "ol", items: [text] });
    } else if (trimmed.startsWith("|")) {
      if (trimmed.replace(/[|\-\s:]/g, "") === "") continue;
      const cells = trimmed
        .replace(/^\|/, "")
        .replace(/\|$/, "")
        .split("|")
        .map((cell) => cell.trim());
      if (last?.kind === "table") last.rows.push(cells);
      else blocks.push({ kind: "table", rows: [cells] });
    } else blocks.push({ kind: "p", text: trimmed });
  }
  return blocks;
}

function renderBlocks(blocks: Block[]): React.ReactNode[] {
  return blocks.map((block, i) => {
    switch (block.kind) {
      case "h2":
        return <h2 key={i} className="site-prose-h2">{renderInline(block.text)}</h2>;
      case "h3":
        return <h3 key={i} className="site-prose-h3">{renderInline(block.text)}</h3>;
      case "hr":
        return <hr key={i} className="site-prose-hr" />;
      case "code":
        return (
          <pre key={i} className="site-prose-pre">
            <code className={block.lang ? `language-${block.lang}` : undefined}>{block.code}</code>
          </pre>
        );
      case "quote":
        return (
          <aside key={i} className="site-prose-callout">
            <Info className="site-prose-callout-icon" aria-hidden />
            <p className="site-prose-p">{renderInline(block.text)}</p>
          </aside>
        );
      case "img":
        return (
          <figure key={i} className="site-prose-figure">
            {/* eslint-disable-next-line @next/next/no-img-element */}
            <img src={block.src} alt={block.alt} loading="lazy" className="site-prose-img" />
            {block.alt ? <figcaption className="site-prose-caption">{block.alt}</figcaption> : null}
          </figure>
        );
      case "ul":
      case "ol": {
        const List = block.kind;
        const style = block.kind === "ul" ? "site-prose-li-disc" : "site-prose-li-decimal";
        return (
          <List key={i} className="site-prose-list">
            {block.items.map((item, j) => (
              <li key={j} className={`site-prose-li ${style}`}>
                {renderInline(item)}
              </li>
            ))}
          </List>
        );
      }
      case "table":
        return (
          <div key={i} className="site-prose-table" role="table">
            {block.rows.map((cells, r) => (
              <div key={r} role="row" className="site-prose-table-row">
                {cells.map((cell, c) => (
                  <span
                    key={c}
                    role={r === 0 ? "columnheader" : "cell"}
                    className={
                      c === 0 || r === 0
                        ? "site-prose-table-cell site-prose-table-cell-heading"
                        : "site-prose-table-cell"
                    }
                  >
                    {renderInline(cell)}
                  </span>
                ))}
              </div>
            ))}
          </div>
        );
      default:
        return <p key={i} className="site-prose-p">{renderInline(block.text)}</p>;
    }
  });
}

function renderInline(text: string): React.ReactNode {
  const parts: React.ReactNode[] = [];
  const re = /(\*\*(.+?)\*\*)|(`(.+?)`)|(\[(.+?)\]\((.+?)\))|(\*(.+?)\*)/g;
  let last = 0;
  let match: RegExpExecArray | null;

  while ((match = re.exec(text)) !== null) {
    if (match.index > last) parts.push(text.slice(last, match.index));

    if (match[1]) {
      parts.push(<strong key={match.index} className="site-prose-strong">{match[2]}</strong>);
    } else if (match[3]) {
      parts.push(
        <code key={match.index} className="site-inline-code">
          {match[4]}
        </code>,
      );
    } else if (match[5]) {
      const href = match[7] || "#";
      const isExternal = href.startsWith("http");
      parts.push(
        isExternal ? (
          <a key={match.index} href={href} rel="noopener noreferrer" className="site-inline-link">
            {match[6]}
          </a>
        ) : (
          <Link key={match.index} href={href} className="site-inline-link">
            {match[6]}
          </Link>
        ),
      );
    } else if (match[8]) {
      parts.push(<em key={match.index} className="site-prose-em">{match[9]}</em>);
    }

    last = match.index + match[0].length;
  }

  if (last < text.length) parts.push(text.slice(last));
  return parts.length === 1 ? parts[0] : parts;
}
