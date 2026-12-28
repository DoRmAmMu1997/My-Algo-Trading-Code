/* A small but complete /api/state document, and a pretend runner to serve it. */
import { vi } from "vitest";

const leg = (label, side, changes = {}) => ({
  label, symbol: `NIFTY 25000 ${label}`, side, quantity: 65, entry_price: 100.5, ltp: 110.25, stale_mark: false, ...changes,
});

export const openTrade = (changes = {}) => ({
  strategy: "Renko Strategy", slot: "main", direction: "LONG", quantity: 65, entry_time: "10:01:05",
  unrealized_pnl: 633.75, flags: [], legs: [leg("CE", "BUY")], ...changes,
});

export const hedgedTrade = () => openTrade({
  strategy: "Supertrend Bullish Strategy", direction: "SHORT", unrealized_pnl: null, flags: ["LIVE", "STALE MARK"],
  legs: [leg("PE", "SELL", { ltp: null, stale_mark: true }), leg("PE hedge", "BUY", { entry_price: 9 })],
});

export const strategyRow = (changes = {}) => ({
  strategy: "Renko Strategy", mode: "PAPER", live_trading: false, requested_mode: null, toggle_status: "",
  toggle_reason: "", toggle_at: "", snapshot_valid: true, trades: 2, realized: 1234567.5, open: 633.75, total: 1235201.25,
  open_positions: 1, ...changes,
});

export const closedGroup = (changes = {}) => ({
  strategy: "Renko Strategy", trades: 1, realized: -650,
  rows: [{
    entry_time: "09:31:00", exit_time: "09:45:00", direction: "SHORT", symbols: ["A", "B"], quantity: 65,
    entry_price: 100, exit_price: 90, pnl: -650, reason: "STOP", mode: "PAPER", pair_confidence: "EXACT",
  }],
  ...changes,
});

export const bars = Array.from({ length: 5 }, (_, index) => ({
  time: 10 * 86_400 + 33_300 + index * 60, open: 100, high: 102, low: 98, close: 101,
}));

export const stateDoc = (changes = {}) => ({
  generated_at: "10:05:00", version: 1, poll_seconds: 1,
  session: { date: "2026-12-28", phase: "OPEN", any_live: false, session_state_enabled: true },
  totals: { realized: 1234567.5, open: 633.75, total: 1235201.25, unpriced_strategies: 0 },
  strategies: [strategyRow()], open_positions: [openTrade()], closed_trades: [closedGroup()], notices: [],
  feed: { source: "WEBSOCKET", spot: 25012.4, newest_bar: "10:04", fetch_age_seconds: 1 },
  chart: { NIFTY: { state: "OK", series_version: 1, last_bar: bars[4], last_bar_5m: bars[4] } },
  ...changes,
});

const chartPayload = (instrument) => ({
  instrument, cpr: { available: false }, cpr_days: [], indicators: { vwap: { note: "equal weight", is_proxy: true } },
  timeframes: { 1: { minutes: 1, bars, vwap: [], stoch_k: [], stoch_d: [] }, 5: { minutes: 5, bars, vwap: [], stoch_k: [], stoch_d: [] } },
});

/* Replaces `fetch`. Change `runner.doc` or `runner.toggle` to change what it answers;
 * `runner.posts` holds every request body that was sent. */
export function pretendRunner(doc = stateDoc()) {
  const runner = { doc, version: 0, toggle: { enabled: false }, toggleReply: { status: 202, body: "" }, posts: [], methods: [] };
  const answer = (status, body) => new Response(typeof body === "string" ? body : JSON.stringify(body), { status });
  runner.fetch = vi.fn(async (url, options = {}) => {
    runner.methods.push(options.method || "GET");
    if (options.method === "POST") {
      runner.posts.push({ url, ...options, body: JSON.parse(options.body) });
      return answer(runner.toggleReply.status, runner.toggleReply.body);
    }
    if (url === "/api/state") return answer(200, runner.doc);
    if (url === "/api/live-mode") return answer(200, runner.toggle);
    if (url.startsWith("/api/chart")) return answer(200, chartPayload(new URL(url, "http://x").searchParams.get("inst")));
    return answer(404, "No such history page.");
  });
  globalThis.fetch = runner.fetch;
  return runner;
}
