import js from "@eslint/js";
import reactHooks from "eslint-plugin-react-hooks";
import globals from "globals";

export default [
  { ignores: ["node_modules/", "dist/"] },
  js.configs.recommended,
  reactHooks.configs.flat.recommended,
  {
    files: ["**/*.{js,jsx}"],
    languageOptions: {
      ecmaVersion: "latest",
      sourceType: "module",
      globals: globals.browser,
      parserOptions: { ecmaFeatures: { jsx: true } },
    },
    rules: {
      eqeqeq: ["error", "always"],
      /* A browser can silently suppress these boxes, and then a click does nothing
       * with no explanation. The page uses its own <dialog> instead. */
      "no-alert": "error",
      "no-restricted-globals": ["error", "prompt", "alert", "confirm"],
    },
  },
  {
    files: ["*.config.js", "tests/**"],
    languageOptions: { globals: globals.node },
  },
];
