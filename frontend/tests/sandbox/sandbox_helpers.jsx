/* A pretend sandbox server and the page driven the way a person would, shared by the page's
 * test files. Not a test file itself. */
import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { vi } from "vitest";
import { SandboxPage } from "../../src/sandbox/sandbox_page.jsx";
import answers from "../fixtures/sandbox_answers.json";

export const { catalogue, describe: described, report, check, trade } = answers;
export const [emaCross] = catalogue.examples;
export const copy = (value) => JSON.parse(JSON.stringify(value));

/* A pretend sandbox server. Change its fields to change what it answers; `sent` holds
 * every POST. A job is done at once unless `jobState` says otherwise. */
function pretendServer() {
  const server = {
    saved: {}, describe: described, results: { run: report, check, compare: null }, jobState: { state: "done" }, sent: [], kind: "run",
    refuse: {},
  };
  const names = () => Object.entries(server.saved).map(([id, document]) => ({ id, name: document.name }));
  const gets = {
    catalogue: () => catalogue,
    strategies: names,
    strategy: (query) => server.saved[query.get("id")],
    job: () => ({ step: "Running the backtest", done: 0, total: 0, error: "", ...server.jobState }),
    result: () => server.results[server.kind],
    trade: () => ({ ...trade, number: 0 }),
  };
  const posts = {
    describe: () => server.describe,
    run: () => { server.kind = "run"; return { job: "job-1" }; },
    check: () => { server.kind = "check"; return { job: "job-2" }; },
    compare: () => { server.kind = "compare"; return { job: "job-3" }; },
    cancel: () => { server.jobState = { state: "cancelled" }; return { cancelled: true }; },
    save: ({ strategy }) => {
      const id = strategy.name.toLowerCase().replaceAll(/[^a-z0-9]+/g, "_");
      server.saved[id] = strategy;
      return { id };
    },
    delete: ({ id }) => ({ deleted: delete server.saved[id] }),
  };
  globalThis.fetch = vi.fn(async (url, options = {}) => {
    if (server.down) throw new TypeError("refused");
    const { pathname, searchParams } = new URL(url, "http://sandbox");
    const name = pathname.replace("/api/sandbox/", "");
    const body = options.body ? JSON.parse(options.body) : null;
    if (body) server.sent.push({ name, body });
    if (server.refuse[name]) return new Response(JSON.stringify({ error: server.refuse[name] }), { status: 400 });
    return new Response(JSON.stringify(body ? posts[name](body) : gets[name](searchParams)));
  });
  return server;
}

/* One group of rules in the builder, such as "Long entry". */
export const rules = (name) => within(screen.getByRole("group", { name }));

/* Everything a test needs: the pretend server, a user who clicks and types, and short names
 * for the usual steps. */
export function setUp() {
  const server = pretendServer();
  const user = userEvent.setup();
  const button = (name) => screen.getByRole("button", { name });
  const press = (name) => user.click(button(name));
  return {
    server, user, button, press,
    /* The body of the newest POST to one address. */
    last: (name) => server.sent.filter((item) => item.name === name).at(-1)?.body,
    fill: async (box, text) => { await user.clear(box); await user.type(box, text); },
    openTab: (name) => user.click(screen.getByRole("tab", { name })),
    async open() {
      render(<SandboxPage />);
      await screen.findByRole("button", { name: "Run backtest" });
      await screen.findByText(described.rules[0]);
    },
    async run() {
      await press("Run backtest");
      await screen.findByText("Net profit", { selector: ".label" });
    },
  };
}
