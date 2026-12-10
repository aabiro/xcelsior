import { describe, expect, it } from "vitest";
import { AVATAR_COLOURS, avatarGradient, neighbourGradients } from "@/features/profile/record/kit";

/**
 * The regulars overlap in a facepile. Each keeps the colour it has everywhere
 * else, except where two neighbours would share one: the second takes the
 * next colour, so the circles stay apart.
 */
describe("the regulars' facepile colours", () => {
  it("keeps each person's own colour unless the one beside them already has it", () => {
    const people = Array.from({ length: 60 }, (_, i) => `regular-${i}`);
    const colours = neighbourGradients(people);
    people.forEach((p, i) => {
      if (i === 0 || avatarGradient(p) !== colours[i - 1]) expect(colours[i], p).toBe(avatarGradient(p));
    });
  });

  it("never puts the same colour on two neighbours, whatever the handles", () => {
    const handles = Array.from({ length: 200 }, (_, i) => `renter-${i}`);
    const colours = neighbourGradients(handles);
    expect(colours).toHaveLength(handles.length);
    for (let i = 1; i < colours.length; i++) expect(colours[i], `${i}`).not.toBe(colours[i - 1]);
  });

  it("gives the same handle twice in a row two different colours", () => {
    const [a, b] = neighbourGradients(["same", "same"]);
    expect(a).toBe(avatarGradient("same"));
    expect(b).not.toBe(a);
    expect(AVATAR_COLOURS.length).toBeGreaterThan(1);
  });
});
