import type { MetadataRoute } from "next";

export default function robots(): MetadataRoute.Robots {
  return {
    rules: [
      {
        userAgent: "*",
        allow: "/",
        // /brand-system/ holds print and logo sheets, not product pages.
        disallow: ["/dashboard/", "/api/", "/brand-system/"],
      },
    ],
    sitemap: "https://xcelsior.ca/sitemap.xml",
  };
}
