import fs from "fs";
import path from "path";
import matter from "gray-matter";
import { withMcpToolCount } from "@/lib/mcp-tool-count";

const BLOG_DIR = path.join(process.cwd(), "content", "blog");

export interface BlogPost {
  slug: string;
  title: string;
  description: string;
  date: string;
  author: string;
  tags: string[];
  image?: string;
  /** Shorter title for search results and social cards; the page keeps `title`. */
  seoTitle?: string;
  /** Meta description of at most 160 characters; the page keeps `description`. */
  seoDescription?: string;
  /** YYYY-MM-DD of the last substantive edit, such as a correction. */
  updated?: string;
  content: string;
}

function toPost(slug: string, raw: string): BlogPost {
  const { data, content } = matter(withMcpToolCount(raw));
  return {
    slug,
    title: data.title || slug,
    description: data.description || "",
    date: data.date || "",
    author: data.author || "Xcelsior Team",
    tags: data.tags || [],
    image: data.image,
    seoTitle: data.seoTitle,
    seoDescription: data.seoDescription,
    updated: data.updated,
    content,
  };
}

/** Cut a description to `max` characters at a word boundary, for meta tags. */
export function metaDescription(post: BlogPost, max = 160): string {
  const text = post.seoDescription || post.description;
  if (text.length <= max) return text;
  const cut = text.slice(0, max - 1);
  const end = cut.lastIndexOf(" ");
  return `${(end > 80 ? cut.slice(0, end) : cut).replace(/[\s,;:.\u2014-]+$/, "")}\u2026`;
}

/** Up to `limit` other posts, most shared tags first, then newest. */
export function getRelatedPosts(post: BlogPost, limit = 3): BlogPost[] {
  const tags = new Set(post.tags.map((t) => t.toLowerCase()));
  return getAllPosts()
    .filter((other) => other.slug !== post.slug)
    .map((other) => ({
      other,
      shared: other.tags.filter((t) => tags.has(t.toLowerCase())).length,
    }))
    .sort((a, b) => b.shared - a.shared || b.other.date.localeCompare(a.other.date))
    .slice(0, limit)
    .map(({ other }) => other);
}

export function getAllPosts(): BlogPost[] {
  if (!fs.existsSync(BLOG_DIR)) return [];

  const files = fs.readdirSync(BLOG_DIR).filter((f) => f.endsWith(".mdx"));

  const posts = files.map((filename) =>
    toPost(filename.replace(/\.mdx$/, ""), fs.readFileSync(path.join(BLOG_DIR, filename), "utf-8")),
  );

  return posts.sort((a, b) => b.date.localeCompare(a.date) || a.slug.localeCompare(b.slug));
}

export function getPostBySlug(slug: string): BlogPost | null {
  const filePath = path.join(BLOG_DIR, `${slug}.mdx`);
  if (!fs.existsSync(filePath)) return null;

  return toPost(slug, fs.readFileSync(filePath, "utf-8"));
}
