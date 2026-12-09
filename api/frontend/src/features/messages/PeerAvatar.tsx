import { cn } from "@/lib/utils";
import type { MessagePeer } from "@/lib/messages-api";

/** A person's photo, or their initials; a green dot when they are online. */
export function PeerAvatar({
  peer,
  size = "md",
  className,
}: {
  peer: MessagePeer;
  size?: "sm" | "md";
  className?: string;
}) {
  const initials =
    (peer.display_name || peer.handle)
      .split(/[\s_-]+/)
      .filter(Boolean)
      .slice(0, 2)
      .map((w) => w[0]?.toUpperCase() ?? "")
      .join("") || "?";
  const box = size === "sm" ? "h-9 w-9 text-xs" : "h-11 w-11 text-sm";
  return (
    <span className={cn("relative inline-flex shrink-0", className)}>
      {peer.avatar_url ? (
        // eslint-disable-next-line @next/next/no-img-element -- a same-origin API image, versioned in its URL
        <img
          src={peer.avatar_url}
          alt=""
          className={cn(box, "rounded-full border border-border object-cover")}
        />
      ) : (
        <span
          aria-hidden="true"
          className={cn(
            box,
            "flex items-center justify-center rounded-full border border-border bg-accent-cyan/10 font-semibold text-accent-cyan",
          )}
        >
          {initials}
        </span>
      )}
      {peer.presence.state === "online" && (
        <span
          aria-hidden="true"
          className="absolute bottom-0 right-0 h-3 w-3 rounded-full bg-emerald ring-2 ring-surface"
        />
      )}
    </span>
  );
}
