/* Build and test settings for the dashboard pages (docs/adr/0027).
 *
 * The finished page is written straight into the folder the Python server reads,
 * under FIXED file names. No content hashes: `dashboard_server.py` serves a frozen
 * list of files, so a name that changed on every build would never be served.
 */
import react from "@vitejs/plugin-react";
import { fileURLToPath } from "node:url";
import { defineConfig } from "vitest/config";

/* A file of this folder as the full path Vite needs, whatever folder the command runs in. */
const page = (name) => fileURLToPath(new URL(name, import.meta.url));

export default defineConfig({
  plugins: [react()],
  /* `npm run dev` shows changes at once and takes its data from a running runner. */
  server: { proxy: { "/api": { target: "http://127.0.0.1:8787", changeOrigin: true } } },
  build: {
    outDir: page("../dependencies/dashboard_assets"),
    /* The output folder also holds the chart library's licence, which is not built. */
    emptyOutDir: false,
    /* One readable bundle per page. Nothing here is served over a slow network. */
    modulePreload: { polyfill: false },
    chunkSizeWarningLimit: 1000,
    /* Lists the licence of every package that ends up in the bundle. */
    license: { fileName: "third_party_licenses.md" },
    rolldownOptions: {
      input: { dashboard: page("index.html") },
      output: {
        entryFileNames: "[name].js",
        chunkFileNames: "[name].js",
        assetFileNames: "[name][extname]",
      },
    },
  },
  test: {
    environment: "jsdom",
    include: ["tests/**/*.test.{js,jsx}"],
    setupFiles: ["tests/setup.js"],
    restoreMocks: true,
  },
});
