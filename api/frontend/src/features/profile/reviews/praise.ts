/**
 * The four review tags and how praise for each is drawn. Praise is counted,
 * never averaged (owner ruling 2026-12-09).
 */
import { Check, Layers, Sparkle, Zap, type LucideIcon } from "lucide-react";
import type { ReviewTag } from "@/lib/profile-api";

export const REVIEW_TAGS: ReviewTag[] = ["uptime", "speed", "card_choice", "value"];

export const PRAISE: Record<ReviewTag, { icon: LucideIcon; c: [string, string] }> = {
  uptime: { icon: Check, c: ["#6ee7b7", "#0e9f96"] },
  speed: { icon: Zap, c: ["#7ff0ff", "#1e7bff"] },
  card_choice: { icon: Layers, c: ["#e2c6ff", "#8b5cf6"] },
  value: { icon: Sparkle, c: ["#ffe08a", "#ff8f5e"] },
};
