import type { MetadataRoute } from "next";
import { AI_ANSWER_CRAWLERS, PRIVATE_PATHS } from "@/lib/ai-crawlers";

export default function robots(): MetadataRoute.Robots {
  return {
    rules: [
      {
        userAgent: "*",
        allow: "/",
        // /brand-system/ holds print and logo sheets, not product pages.
        disallow: PRIVATE_PATHS,
      },
      {
        // AI answer engines, by name, so a block for them added in front of
        // this file does not shut them out of the public site.
        userAgent: [...AI_ANSWER_CRAWLERS],
        allow: "/",
        disallow: PRIVATE_PATHS,
      },
    ],
    sitemap: "https://xcelsior.ca/sitemap.xml",
  };
}
