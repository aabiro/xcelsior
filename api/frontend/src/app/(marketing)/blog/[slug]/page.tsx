import { notFound } from "next/navigation";
import Link from "next/link";
import { ArrowLeft, Calendar, Tag } from "lucide-react";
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

          <div className="site-prose">
            {groupFences(post.content.split("\n")).map((line, i) => {
              if (typeof line !== "string") {
                return (
                  <pre key={i} className="site-prose-pre">
                    <code className={line.lang ? `language-${line.lang}` : undefined}>{line.code}</code>
                  </pre>
                );
              }
              const trimmed = line.trim();
              if (!trimmed) return null;

              if (trimmed.startsWith("> ")) {
                return (
                  <blockquote key={i} className="site-prose-blockquote">
                    <p className="site-prose-p">{renderInline(trimmed.slice(2))}</p>
                  </blockquote>
                );
              }

              if (trimmed.startsWith("## ")) {
                return (
                  <h2 key={i} className="site-prose-h2">
                    {trimmed.slice(3)}
                  </h2>
                );
              }
              if (trimmed.startsWith("### ")) {
                return (
                  <h3 key={i} className="site-prose-h3">
                    {trimmed.slice(4)}
                  </h3>
                );
              }

              if (trimmed === "---") return <hr key={i} className="site-prose-hr" />;

              if (trimmed.startsWith("- ")) {
                return (
                  <li key={i} className="site-prose-li site-prose-li-disc">
                    {renderInline(trimmed.slice(2))}
                  </li>
                );
              }
              if (/^\d+\.\s/.test(trimmed)) {
                const text = trimmed.replace(/^\d+\.\s/, "");
                return (
                  <li key={i} className="site-prose-li site-prose-li-decimal">
                    {renderInline(text)}
                  </li>
                );
              }

              if (trimmed.startsWith("|")) {
                if (trimmed.replace(/[|\-\s]/g, "") === "") return null;
                const cells = trimmed
                  .split("|")
                  .filter(Boolean)
                  .map((cell) => cell.trim());
                return (
                  <div key={i} className="site-prose-table-row">
                    {cells.map((cell, j) => (
                      <span key={j} className={j === 0 ? "site-prose-table-cell site-prose-table-cell-heading" : "site-prose-table-cell"}>
                        {renderInline(cell)}
                      </span>
                    ))}
                  </div>
                );
              }

              return (
                <p key={i} className="site-prose-p">
                  {renderInline(trimmed)}
                </p>
              );
            })}
          </div>
        </article>

        {related.length > 0 ? (
          <nav className="site-article-related" aria-label="Related posts">
            <h2 className="site-prose-h2">Related posts</h2>
            <ul>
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

type CodeBlock = { lang: string; code: string };

/** Keep fenced code blocks whole, so diagrams keep their line breaks. */
function groupFences(lines: string[]): (string | CodeBlock)[] {
  const out: (string | CodeBlock)[] = [];
  let block: { lang: string; lines: string[] } | null = null;
  for (const line of lines) {
    const fence = /^\s*```(\S*)\s*$/.exec(line);
    if (block) {
      if (fence) {
        out.push({ lang: block.lang, code: block.lines.join("\n") });
        block = null;
      } else {
        block.lines.push(line);
      }
    } else if (fence) {
      block = { lang: fence[1], lines: [] };
    } else {
      out.push(line);
    }
  }
  if (block) out.push({ lang: block.lang, code: block.lines.join("\n") });
  return out;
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
