import nextConfig from "eslint-config-next";

const eslintConfig = [
  {
    // `public/` is shipped verbatim and is not source: `sw.js` is written by
    // serwist on every build, and the rest are static assets.
    ignores: ["public/**"],
  },
  ...nextConfig,
  {
    rules: {
      // Downgrade new React 19 strict rules to warnings while we migrate
      "react-hooks/set-state-in-effect": "warn",
      "react-hooks/static-components": "warn",
    },
  },
];

export default eslintConfig;
