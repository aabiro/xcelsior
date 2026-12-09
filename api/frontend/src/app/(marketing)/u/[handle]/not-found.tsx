import Link from "next/link";
import { createTranslator, getServerLocale } from "@/lib/i18n/server";

export default async function ProfileNotFound() {
  const t = createTranslator(await getServerLocale());
  return (
    <div className="site-container">
      <section className="site-rails site-section site-article-shell">
        <div className="site-empty-state" role="status">
          <h1>{t("profile.not_found.title")}</h1>
          <p>{t("profile.not_found.body")}</p>
          <Link href="/" className="site-inline-link">
            {t("profile.not_found.home")}
          </Link>
        </div>
      </section>
    </div>
  );
}
