/**
 * Crawlers that AI answer engines use to read xcelsior.ca, named in robots.txt
 * so each engine can read and quote the public site.
 *
 * Each is listed by name, not left to the `*` group, because a group that
 * names a crawler is the one it obeys: a block for these names added in front
 * of this file (Cloudflare's managed robots.txt adds one) would otherwise win.
 * Under RFC 9309 groups for the same name merge, and an `Allow` and a
 * `Disallow` of the same length resolve to `Allow`, so naming them here keeps
 * the public pages readable either way.
 *
 * Search and answer crawlers fetch a page to cite it in an answer; training
 * crawlers decide what each model knows about Xcelsior before anyone asks.
 */
export const AI_ANSWER_CRAWLERS = [
  // OpenAI: ChatGPT search, ChatGPT browsing on a user's behalf, training.
  "OAI-SearchBot",
  "ChatGPT-User",
  "GPTBot",
  // Anthropic: Claude search, Claude fetching on a user's behalf, training.
  "Claude-SearchBot",
  "Claude-User",
  "ClaudeBot",
  // Perplexity: its index, and fetches on a user's behalf.
  "PerplexityBot",
  "Perplexity-User",
  // Google: Gemini and Vertex AI grounding (Google Search itself uses Googlebot).
  "Google-Extended",
  "Google-CloudVertexBot",
  // Apple Intelligence, Meta AI, Amazon (Alexa and Rufus), Mistral, DuckDuckGo.
  "Applebot-Extended",
  "meta-externalagent",
  "Amazonbot",
  "MistralAI-User",
  "DuckAssistBot",
] as const;

/** Paths no crawler needs: the signed-in app, the API, and print sheets. */
export const PRIVATE_PATHS = ["/dashboard/", "/api/", "/brand-system/"];
