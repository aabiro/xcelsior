import { ApiError } from "@/lib/api";

/**
 * What to show for a failed call. The payout routes put `{code, message}` in
 * `detail`; anything else falls back to the error's own text, then `fallback`.
 */
export function errorMessage(err: unknown, fallback: string): string {
  if (err instanceof ApiError) {
    const detail = (err.body as { detail?: unknown } | undefined)?.detail;
    if (detail && typeof detail === "object" && "message" in detail) {
      const message = (detail as { message?: unknown }).message;
      if (typeof message === "string" && message) return message;
    }
  }
  if (err instanceof Error && err.message && err.message !== "[object Object]") return err.message;
  return fallback;
}
