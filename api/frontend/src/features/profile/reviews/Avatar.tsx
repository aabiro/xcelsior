"use client";

import { avatarGradient, initialsOf } from "../record/kit";

/** A person's picture, or their initials on their own stable gradient. */
export function Avatar({
  name,
  seed,
  src,
  size,
  className,
  style,
}: {
  name: string;
  seed: string;
  src: string | null;
  size?: number;
  className?: string;
  style?: React.CSSProperties;
}) {
  const dims = size ? { width: size, height: size, fontSize: Math.round(size * 0.3) } : {};
  return (
    <span
      className={`pgx-avatar${className ? ` ${className}` : ""}`}
      style={{ background: src ? undefined : avatarGradient(seed), ...dims, ...style }}
      aria-hidden="true"
    >
      {src ? (
        // eslint-disable-next-line @next/next/no-img-element -- same-origin avatar the profile API serves
        <img src={src} alt="" loading="lazy" decoding="async" />
      ) : (
        initialsOf(name)
      )}
    </span>
  );
}
