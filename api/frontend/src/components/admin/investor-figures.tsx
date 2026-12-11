"use client";

import type { LucideIcon } from "lucide-react";
import { StatCard } from "@/components/ui/stat-card";

export const chartTooltipStyle = {
  backgroundColor: "var(--popover-solid)",
  border: "1px solid var(--color-border)",
  borderRadius: "8px",
  color: "var(--color-text-primary)",
};

export function formatMoney(value: number | null | undefined): string {
  if (value == null || !Number.isFinite(value)) return "—";
  const sign = value < 0 ? "-" : "";
  return `${sign}$${Math.abs(value).toFixed(2)}`;
}

export function trendOf(pct: number | null | undefined): {
  trend?: "up" | "down";
  trendValue?: string;
} {
  if (pct == null || pct === 0) return {};
  return {
    trend: pct > 0 ? "up" : "down",
    trendValue: `${pct > 0 ? "+" : ""}${pct}%`,
  };
}

export function WindowDays({
  days,
  presets,
  onChange,
}: {
  days: number;
  presets: { label: string; days: number }[];
  onChange: (days: number) => void;
}) {
  return (
    <div className="flex items-center gap-1 rounded-lg bg-surface p-1" data-window-control>
      {presets.map((preset) => (
        <button
          key={preset.label}
          type="button"
          data-days={preset.days}
          onClick={() => onChange(preset.days)}
          className={`rounded-md px-3 py-1 text-xs font-medium transition-colors ${
            days === preset.days
              ? "bg-card text-text-primary shadow-sm"
              : "text-text-muted hover:text-text-primary"
          }`}
        >
          {preset.label}
        </button>
      ))}
    </div>
  );
}

export function Measured({
  seriesId,
  status,
  label,
  value,
  note,
  icon,
  glow,
  trend,
  trendValue,
}: {
  seriesId: string;
  status: string;
  label: string;
  value: string;
  note?: string;
  icon?: LucideIcon;
  glow?: "cyan" | "violet" | "emerald" | "gold";
  trend?: "up" | "down";
  trendValue?: string;
}) {
  const unavailable = status === "unavailable";
  return (
    <div data-series={seriesId} data-status={status}>
      <StatCard
        label={label}
        value={unavailable ? "Unavailable" : value}
        icon={icon}
        glow={glow}
        trend={unavailable ? undefined : trend}
        trendValue={unavailable ? undefined : trendValue}
      />
      {note ? <p className="mt-1.5 px-1 text-xs leading-relaxed text-text-muted">{note}</p> : null}
    </div>
  );
}

export function SeriesNote({ children }: { children: string }) {
  return <p className="text-xs leading-relaxed text-text-muted">{children}</p>;
}
