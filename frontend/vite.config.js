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

/* Each page is built on its own (`npm run build` runs both), so each is one file that
 * holds everything it needs. Work on the sandbox therefore cannot change a single byte of
 * the page the live runner serves. */
const PAGES = { live: { dashboard: page("index.html") }, sandbox: { sandbox: page("sandbox.html") } };

export default defineConfig(({ mode }) => ({
  plugins: [react()],
  /* `npm run dev` shows changes at once and takes its data from the running programs. */
  server: {
    proxy: {
      "/api/sandbox": {
        target: "http://127.0.0.1:8788",
        changeOrigin: true,
        /* The sandbox answers only its own page, so a development copy says it is that. */
        configure: (proxy) => proxy.on("proxyReq", (request) => request.setHeader("origin", "http://127.0.0.1:8788")),
      },
      "/api": { target: "http://127.0.0.1:8787", changeOrigin: true },
    },
  },
  build: {
    outDir: page("dist"),
    /* The two pages are built one after the other into the same folder. Emptying it first
     * would make the second build delete the first page. */
    emptyOutDir: false,
    /* One readable bundle per page. Nothing here is served over a slow network. */
    modulePreload: { polyfill: false },
    chunkSizeWarningLimit: 1000,
    /* Lists the licence of every package that ends up in the bundle. */
    license: { fileName: "third_party_licenses.md" },
    rolldownOptions: {
      input: PAGES[mode],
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
    /* Longer than one wait for something to appear (tests/setup.js), or that limit could
     * never be reached. */
    testTimeout: 20_000,
  },
}));
