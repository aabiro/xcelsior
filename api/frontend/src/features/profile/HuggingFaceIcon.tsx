/**
 * The Hugging Face mark as an outline, drawn on lucide's 24px grid with its
 * stroke, so it sits beside the GitHub mark and the globe as one set of grey
 * line icons (owner, 2026-12-10): a round face, two eyes, the smile and the
 * two hands at the chin.
 */
import { createLucideIcon } from "lucide-react";

export const HuggingFaceIcon = createLucideIcon("hugging-face", [
  ["circle", { cx: "12", cy: "10.5", r: "7.5", key: "face" }],
  ["path", { d: "M9.2 8.9h.01", key: "eye-l" }],
  ["path", { d: "M14.8 8.9h.01", key: "eye-r" }],
  ["path", { d: "M9.4 12.4a3 3 0 0 0 5.2 0", key: "smile" }],
  ["path", { d: "M6.4 15.2 4.6 17.4a1.6 1.6 0 0 0 .3 2.3l1.4.9a2 2 0 0 0 2.4-.2l1.5-1.4", key: "hand-l" }],
  ["path", { d: "M17.6 15.2l1.8 2.2a1.6 1.6 0 0 1-.3 2.3l-1.4.9a2 2 0 0 1-2.4-.2l-1.5-1.4", key: "hand-r" }],
]);

export default HuggingFaceIcon;
