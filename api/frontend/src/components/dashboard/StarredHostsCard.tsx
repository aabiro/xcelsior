"use client";

/**
 * The hosts the signed-in account starred, on the dashboard overview: who
 * they are, their tier, whether they are online, how many GPUs are free and
 * which models they run. Each row opens the host's profile at its handle.
 */
import { useEffect, useState } from "react";
import Link from "next/link";
import { ArrowRight, Cpu, Star } from "lucide-react";
import { profileApi, type StarredHost } from "@/lib/profile-api";
import { useLocale } from "@/lib/locale";
import RankArt from "@/features/profile/RankArt";
import { profilePath } from "@/features/profile/format";
import { Avatar } from "@/features/profile/reviews/Avatar";
import "@/features/profile/record/pgx.css";

/** At most this many models per row; the rest read "+n". */
const MODELS_SHOWN = 2;

function shortModel(model: string): string {
  return model.replace(/NVIDIA\s*/i, "").replace(/GeForce\s*/i, "").trim();
}

export function StarredHostsCard() {
  const { t } = useLocale();
  const [items, setItems] = useState<StarredHost[] | null>(null);
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    let live = true;
    profileApi.starred().then(
      (r) => live && setItems(r.items),
      () => live && setFailed(true),
    );
    return () => {
      live = false;
    };
  }, []);

  return (
    <div className="dashboard-data-card glow-card" data-testid="starred-hosts">
      <div className="dashboard-data-card-header">
        <Star className="h-4 w-4 text-[var(--gold)]" aria-hidden="true" />
        <h3 className="text-sm font-semibold text-[var(--text)]">{t("dash.starred.title")}</h3>
      </div>
      <div className="dashboard-data-card-body">
        {failed ? (
          <p className="text-sm text-[var(--text-4)]" role="status">
            {t("dash.starred.failed")}
          </p>
        ) : items === null ? (
          <div className="dashboard-data-list" aria-busy="true">
            {[0, 1].map((i) => (
              <div key={i} className="dashboard-data-row skeleton-pulse" style={{ height: 64 }} />
            ))}
          </div>
        ) : items.length === 0 ? (
          <div className="flex flex-col items-start gap-3">
            <p className="text-sm text-[var(--text-4)]">{t("dash.starred.empty")}</p>
            <Link
              href="/dashboard/marketplace"
              className="site-button site-button-ghost gap-2 px-4 py-2 text-sm"
            >
              {t("dash.starred.find")}
              <ArrowRight className="h-4 w-4" aria-hidden="true" />
            </Link>
          </div>
        ) : (
          <ul className="dashboard-data-list">
            {items.map((h) => {
              const models = h.gpu_models.slice(0, MODELS_SHOWN);
              const more = h.gpu_models.length - models.length;
              return (
                <li key={h.handle}>
                  <Link href={profilePath(h.handle)} className="dashboard-data-row" data-host={h.handle}>
                    <div className="flex min-w-0 items-center gap-3">
                      <Avatar name={h.display_name || h.handle} seed={h.handle} src={h.avatar_url} size={38} />
                      <div className="min-w-0">
                        <span className="flex min-w-0 items-center gap-1.5">
                          <span className="truncate text-sm font-medium text-[var(--text)]">{h.display_name || `@${h.handle}`}</span>
                          {h.tier ? (
                            <span className="flex shrink-0 items-center gap-1 text-[10px] font-semibold uppercase tracking-[0.08em] text-[var(--text-3)]">
                              <RankArt tier={h.tier} compact size={14} />
                              {t(`profile.tier.${h.tier}`)}
                            </span>
                          ) : null}
                        </span>
                        <span className="flex items-center gap-2 font-mono text-xs text-[var(--text-4)]">
                          <span className="truncate">@{h.handle}</span>
                          <span className="flex shrink-0 items-center gap-1" data-online={h.online ? "true" : "false"}>
                            <span
                              className="inline-block h-1.5 w-1.5 rounded-full"
                              style={{ background: h.online ? "var(--green)" : "var(--text-4)" }}
                              aria-hidden="true"
                            />
                            {h.online ? t("dash.starred.online") : t("dash.starred.offline")}
                          </span>
                        </span>
                      </div>
                    </div>
                    <div className="flex shrink-0 flex-col items-end gap-1.5">
                      <span className="font-mono text-xs text-[var(--text-3)]">
                        {h.free_gpus === 1
                          ? t("dash.starred.free_one")
                          : h.free_gpus > 0
                            ? t("dash.starred.free", { n: h.free_gpus })
                            : t("dash.starred.none_free")}
                      </span>
                      {models.length ? (
                        <span className="flex flex-wrap justify-end gap-1">
                          {models.map((m) => (
                            <span key={m} className="dashboard-chip dashboard-chip-emerald">
                              <Cpu className="h-2.5 w-2.5" aria-hidden="true" />
                              {shortModel(m)}
                            </span>
                          ))}
                          {more > 0 ? <span className="dashboard-chip">+{more}</span> : null}
                        </span>
                      ) : null}
                    </div>
                  </Link>
                </li>
              );
            })}
          </ul>
        )}
      </div>
    </div>
  );
}

export default StarredHostsCard;
