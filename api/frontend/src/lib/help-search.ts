/**
 * The help page's search: what a query matches, and where to highlight it.
 *
 * Matching ignores case and accents, so "verifie" finds "vérifié" and a French
 * question is found from a keyboard without accents. Every word of the query
 * has to appear somewhere in the entry (its question, its answer, its
 * commands), in any order.
 */

const MARKS = /\p{M}+/gu;

/** One character as search compares it: lower case, accents dropped. */
function fold(char: string): string {
  return char.normalize("NFD").replace(MARKS, "").toLowerCase();
}

/** Text as search compares it. */
export function normalize(text: string): string {
  return fold(text).replace(/\s+/g, " ").trim();
}

/** The words of a query, folded, without repeats. */
export function queryTerms(query: string): string[] {
  const terms = normalize(query)
    .split(/[\s,.;:!?()"'«»]+/)
    .filter((term) => term.length > 0);
  return [...new Set(terms)];
}

/** Whether every term of the query appears in one of the texts. */
export function matches(texts: readonly string[], terms: readonly string[]): boolean {
  if (terms.length === 0) return true;
  const haystack = normalize(texts.join(" \n "));
  return terms.every((term) => haystack.includes(term));
}

export type Range = readonly [start: number, end: number];

/**
 * Where the terms appear in `text`, as [start, end) ranges of the original
 * string, sorted and merged. Folding can change a character's length (an
 * accented letter written as two code points folds to one), so each folded
 * character keeps the index of the original character it came from.
 */
export function highlightRanges(text: string, terms: readonly string[]): Range[] {
  if (!text || terms.length === 0) return [];
  let folded = "";
  const origin: number[] = [];
  const chars = Array.from(text);
  let offset = 0;
  for (const char of chars) {
    const f = fold(char);
    for (let i = 0; i < f.length; i++) {
      folded += f[i];
      origin.push(offset);
    }
    offset += char.length;
  }
  origin.push(offset);
  const found: [number, number][] = [];
  for (const term of terms) {
    if (!term) continue;
    let at = folded.indexOf(term);
    while (at !== -1) {
      const start = origin[at];
      const last = origin[at + term.length - 1];
      const lastChar = text.codePointAt(last);
      // Through the next folded character's origin, so an accent written as
      // its own code point stays with its letter.
      const end = Math.max(
        origin[at + term.length],
        last + (lastChar !== undefined && lastChar > 0xffff ? 2 : 1),
      );
      found.push([start, end]);
      at = folded.indexOf(term, at + term.length);
    }
  }
  found.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const merged: [number, number][] = [];
  for (const [start, end] of found) {
    const prev = merged[merged.length - 1];
    if (prev && start <= prev[1]) prev[1] = Math.max(prev[1], end);
    else merged.push([start, end]);
  }
  return merged;
}

/** `text` cut into plain and highlighted pieces, in order. */
export function highlightPieces(text: string, terms: readonly string[]): { text: string; hit: boolean }[] {
  const ranges = highlightRanges(text, terms);
  if (ranges.length === 0) return [{ text, hit: false }];
  const pieces: { text: string; hit: boolean }[] = [];
  let at = 0;
  for (const [start, end] of ranges) {
    if (start > at) pieces.push({ text: text.slice(at, start), hit: false });
    pieces.push({ text: text.slice(start, end), hit: true });
    at = end;
  }
  if (at < text.length) pieces.push({ text: text.slice(at), hit: false });
  return pieces;
}
