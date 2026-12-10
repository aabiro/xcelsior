import type { Metadata } from "next";
import Link from "next/link";
import { headers } from "next/headers";
import { notFound, permanentRedirect } from "next/navigation";
import { createTranslator, getServerLocale } from "@/lib/i18n/server";
import {
  isIndexable,
  jsonLdScript,
  plausibleHandle,
  profileJsonLd,
  profileMetadata,
  profileRedirectTarget,
  readProfileForRequest,
  sessionNeedsRefresh,
} from "@/lib/profile-server";
import ProfilePage from "@/features/profile/ProfilePage";
import ProfileReread from "@/features/profile/ProfileReread";
import ProfileNotFound from "./not-found";

interface Props {
  params: Promise<{ handle: string }>;
}

/** Only the refresh cookie came with the request: the read was a stranger's, and the browser reads again. */
async function readIsStale(): Promise<boolean> {
  return sessionNeedsRefresh((await headers()).get("cookie"));
}

export async function generateMetadata({ params }: Props): Promise<Metadata> {
  const { handle } = await params;
  const locale = await getServerLocale();
  const t = createTranslator(locale);
  const read = await readProfileForRequest(handle);
  if (read.kind === "missing") {
    // A signed-in person's own private profile can be missing to the stranger's read; don't title it "not found".
    const clean = plausibleHandle(handle);
    const title = clean && (await readIsStale()) ? `@${clean}` : t("profile.meta.not_found");
    return { title, robots: { index: false, follow: false } };
  }
  if (read.kind === "error") return { title: t("profile.meta.unavailable"), robots: { index: false, follow: false } };
  return profileMetadata(read.profile, t, locale);
}

export default async function ProfileRoute({ params }: Props) {
  const { handle } = await params;
  const read = await readProfileForRequest(handle);
  const stale = await readIsStale();
  if (read.kind === "missing") {
    const clean = plausibleHandle(handle);
    if (!stale || !clean) notFound();
    return <ProfileReread handle={clean} initial={null} fallback={<ProfileNotFound />} />;
  }
  if (read.kind === "error") {
    // The API did not answer: say so, rather than telling the visitor the person does not exist.
    const t = createTranslator(await getServerLocale());
    return (
      <div className="site-container">
        <section className="site-rails site-section site-article-shell">
          <div className="site-empty-state" role="status">
            <p>
              <strong>{t("profile.error.title")}</strong> {t("profile.error.body")}
            </p>
            <Link href={`/@${encodeURIComponent(handle.replace(/^(@|%40)/, ""))}`} className="site-inline-link">
              {t("profile.error.retry")}
            </Link>
          </div>
        </section>
      </div>
    );
  }

  const target = profileRedirectTarget(handle, read.profile);
  if (target) permanentRedirect(target);

  return (
    <>
      {isIndexable(read.profile) ? (
        <script
          type="application/ld+json"
          // Serialised with every `<` escaped, so the data cannot close the tag.
          dangerouslySetInnerHTML={{ __html: jsonLdScript(profileJsonLd(read.profile)) }}
        />
      ) : null}
      {stale ? (
        <ProfileReread handle={read.profile.handle} initial={read.profile} fallback={null} />
      ) : (
        <ProfilePage key={read.profile.handle} initial={read.profile} />
      )}
    </>
  );
}
