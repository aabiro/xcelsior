import { describe, expect, it } from "vitest";
import { highlightPieces, highlightRanges, matches, normalize, queryTerms } from "./help-search";

describe("the help page's search", () => {
  it("compares text without case or accents, so a keyboard without accents finds French", () => {
    expect(normalize("  Vérifié   ÉCHOUÉ ")).toBe("verifie echoue");
    expect(normalize("Ça marche à l'œil")).toBe("ca marche a l'œil");
    // An accent written as its own code point folds the same way.
    expect(normalize("réseau")).toBe("reseau");
  });

  it("reads a query as its words, folded, without repeats or punctuation", () => {
    expect(queryTerms("GPU won't connect?")).toEqual(["gpu", "won", "t", "connect"]);
    expect(queryTerms("Réseau, réseau; RÉSEAU")).toEqual(["reseau"]);
    expect(queryTerms("   ")).toEqual([]);
    expect(queryTerms("« paiement »")).toEqual(["paiement"]);
  });

  it("finds an entry only when every word of the query appears in it, in any order", () => {
    const entry = ["How often am I paid?", "Payouts go out on the weekdays your tier sets."];
    expect(matches(entry, queryTerms("paid often"))).toBe(true);
    expect(matches(entry, queryTerms("payouts weekdays"))).toBe(true);
    expect(matches(entry, queryTerms("payouts refund"))).toBe(false);
    expect(matches(["Le test réseau a échoué"], queryTerms("reseau echoue"))).toBe(true);
  });

  it("shows every entry while the query is empty", () => {
    expect(matches(["anything"], [])).toBe(true);
    expect(matches(["anything"], queryTerms(""))).toBe(true);
  });

  it("does not join two texts into a word neither of them has", () => {
    expect(matches(["pay", "out"], queryTerms("payout"))).toBe(false);
  });

  it("highlights where each word appears in the original text, merged and in order", () => {
    expect(highlightRanges("GPU and gpu", ["gpu"])).toEqual([
      [0, 3],
      [8, 11],
    ]);
    // Overlapping and touching matches become one range.
    expect(highlightRanges("network", ["net", "work", "two"])).toEqual([[0, 7]]);
    expect(highlightRanges("text", [])).toEqual([]);
    expect(highlightRanges("", ["a"])).toEqual([]);
  });

  it("highlights the accented letters a folded word matched", () => {
    const text = "Le réseau a échoué";
    const pieces = highlightPieces(text, queryTerms("reseau echoue"));
    expect(pieces).toEqual([
      { text: "Le ", hit: false },
      { text: "réseau", hit: true },
      { text: " a ", hit: false },
      { text: "échoué", hit: true },
    ]);
    expect(pieces.map((piece) => piece.text).join("")).toBe(text);
  });

  it("keeps an accent written as its own code point with the letter it belongs to", () => {
    const decomposed = "verifié ici";
    const pieces = highlightPieces(decomposed, ["verifie"]);
    expect(pieces[0]).toEqual({ text: "verifié", hit: true });
    expect(pieces.map((piece) => piece.text).join("")).toBe(decomposed);
  });

  it("leaves text it does not match as one plain piece", () => {
    expect(highlightPieces("No match here", ["gpu"])).toEqual([{ text: "No match here", hit: false }]);
  });
});
