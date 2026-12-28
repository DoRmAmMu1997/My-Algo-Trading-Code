/* The Live page as the operator uses it: a pretend runner answers, and the tests read the
 * screen, click and type. */
import { act, fireEvent, render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { LivePage } from "../../src/live/live_page.jsx";
import { DRAWINGS_KEY } from "../../src/live/chart/drawings.js";
import { PREFS_KEY } from "../../src/live/chart/chart_prefs.js";
import { fakeChartLibrary } from "../shared/fake_chart_library.js";
import { closedGroup, hedgedTrade, openTrade, pretendRunner, stateDoc, strategyRow } from "./fixtures.js";

const library = vi.hoisted(() => ({ current: null }));
vi.mock("lightweight-charts", () => new Proxy({}, {
  get: (_target, name) => (name === "then" ? undefined : library.current?.[name]),
  has: () => true,
}));

let runner;
let user;
/* One beat of the page's own clock: the poll, and everything it sets off. */
const beat = (seconds = 1) => act(() => vi.advanceTimersByTimeAsync(seconds * 1000));
/* Open the page on a pretend runner and wait for its first answer. */
async function open(doc = stateDoc()) {
  runner = pretendRunner(doc);
  render(<LivePage />);
  await beat(0.1);
}
/* The runner publishes a changed document, and the page has time to pick it up. */
async function publish(changes) {
  runner.doc = stateDoc(changes);
  await beat();
}
/* The pane under a heading, to look for things inside it only. */
const table = (heading) => within(screen.getByRole("heading", { name: heading }).closest("section"));
/* The table row that holds a text. */
const rowOf = (scope, text) => within(scope.getByText(text).closest("tr"));

beforeEach(() => {
  vi.useFakeTimers({ shouldAdvanceTime: true });
  user = userEvent.setup({ advanceTimers: vi.advanceTimersByTime });
  library.current = fakeChartLibrary();
});
afterEach(() => vi.useRealTimers());

describe("the header", () => {
  it("shows the session, the feed and the totals", async () => {
    await open();
    const header = within(screen.getByRole("banner"));
    for (const text of ["2026-12-28", "PAPER", "Market open", "WEBSOCKET", "NIFTY 25012.4", "bar 10:04", "10:05:00"]) {
      expect(header.getByText(text)).toBeInTheDocument();
    }
    /* Indian digit grouping, with a plus sign on a gain. */
    expect(header.getByText("+12,34,567.50")).toHaveClass("pos");
    expect(header.queryByText(/OLD/)).toBeNull();
    expect(screen.getByRole("banner")).not.toHaveClass("real-money");
  });

  it("says how many of the strategies trade real money", async () => {
    await open(stateDoc({
      session: { any_live: true }, strategies: [strategyRow(), strategyRow({ strategy: "CPR Strategy", live_trading: true, mode: "LIVE" })],
    }));
    const badge = within(screen.getByRole("banner")).getByText("LIVE: 1 of 2 strategies");
    expect(badge).toHaveAttribute("title", "CPR Strategy");
    expect(screen.getByRole("banner")).toHaveClass("real-money");
  });

  it("lists every open trade, so none is hidden below the chart", async () => {
    await open(stateDoc({ open_positions: [openTrade(), hedgedTrade()] }));
    const strip = within(screen.getByRole("navigation", { name: "Open trades" }));
    const [renko, hedged] = strip.getAllByRole("link");
    expect(renko).toHaveTextContent("RenkoNIFTY 25000 CE+633.75");
    expect(renko).toHaveAttribute("href", "#open-trades");
    /* An unknown profit is a dash here too, with the reason beside it. */
    expect(hedged).toHaveTextContent("Supertrend Bullish2 legs—LIVESTALE MARK");
    await publish({ open_positions: [] });
    expect(strip.getByText("Nothing is open.")).toBeInTheDocument();
  });

  it("puts the total into the browser tab, and says there when the numbers are frozen", async () => {
    await open();
    expect(document.title).toBe("+12,35,201.25 | Algo Runner");
    runner.fetch.mockRejectedValue(new TypeError("refused"));
    await beat();
    expect(document.title).toBe("Not updating | Algo Runner");
  });

  it("marks live trading, an old feed and a total that leaves something out", async () => {
    await open(stateDoc({
      session: { any_live: true, phase: "PRE_OPEN" }, feed: { spot: null, fetch_age_seconds: 44.6 },
      totals: { realized: 0, open: -5, total: null, unpriced_strategies: 2 },
    }));
    const header = within(screen.getByRole("banner"));
    expect(header.getByText("LIVE")).toHaveClass("live");
    expect(header.getByText("Before the open")).toBeInTheDocument();
    expect(header.getByText("NIFTY —")).toBeInTheDocument();
    expect(header.getByText("FEED 45s OLD")).toBeInTheDocument();
    expect(header.getByText("(2 unpriced)")).toBeInTheDocument();
    expect(header.getByText("-5.00")).toHaveClass("neg");
    /* An unknown total is a dash. A real zero is a zero. */
    expect(header.getByText("Total").nextSibling).toHaveTextContent("—");
    expect(header.getByText("Realized").nextSibling).toHaveTextContent("0.00");
  });

  it("keeps the last numbers on screen when the runner goes away", async () => {
    await open();
    runner.fetch.mockRejectedValue(new TypeError("refused"));
    await beat();
    expect(screen.getByRole("status")).toHaveTextContent("Runner not reachable — showing the last data received.");
    expect(screen.getByText("NIFTY 25012.4")).toBeInTheDocument();
  });
});

describe("open trades", () => {
  it("lists a trade with its mark and running profit", async () => {
    await open();
    const row = rowOf(table(/Open trades 1/), "Renko Strategy");
    for (const text of ["LONG", "NIFTY 25000 CE", "BUY", "65", "10:01:05", "100.50", "110.25", "+633.75"]) {
      expect(row.getByText(text)).toBeInTheDocument();
    }
  });

  it("shows every leg of a hedged trade, and a dash where a price is unknown", async () => {
    await open(stateDoc({ open_positions: [hedgedTrade()] }));
    const trades = table(/Open trades 1/);
    expect(trades.getAllByRole("row")).toHaveLength(4);
    expect(trades.getByText("PE hedge").closest("tr")).toHaveClass("leg-row");
    expect(trades.getByText("LIVE")).toHaveClass("flag", "live");
    expect(trades.getByText("STALE MARK")).toHaveClass("warn");
    /* The first row stands for the whole trade. A leg's price up there would read like the
       trade's own, so the prices are only in the rows of the legs. */
    const whole = rowOf(trades, "Supertrend Bullish Strategy");
    expect(whole.getByText("2 legs")).toBeInTheDocument();
    expect(whole.getAllByText("—")).toHaveLength(1);
    expect(whole.queryByText("100.50")).toBeNull();
    expect(rowOf(trades, "NIFTY 25000 PE").getByText("—")).toBeInTheDocument();
  });

  it("says why the table is empty", async () => {
    await open(stateDoc({ open_positions: [] }));
    expect(screen.getByText("No open positions.")).toBeInTheDocument();
    await publish({ open_positions: [], session: { phase: "PRE_OPEN" } });
    expect(screen.getByText("Market has not opened yet.")).toBeInTheDocument();
  });

  it("shows names as text, whatever they contain", async () => {
    const nasty = '<img src=x onerror="alert(1)">';
    await open(stateDoc({ open_positions: [openTrade({ strategy: nasty })] }));
    expect(table(/Open trades/).getByText(nasty)).toBeInTheDocument();
    expect(document.querySelector("img")).toBeNull();
  });
});

describe("closed trades", () => {
  it("groups them by strategy and marks a doubtful pairing", async () => {
    const doubtful = closedGroup({ strategy: "Delta", rows: [{ ...closedGroup().rows[0], entry_time: "", pair_confidence: "UNPAIRED" }] });
    await open(stateDoc({ closed_trades: [closedGroup(), doubtful] }));
    const closed = table(/Closed trades today 2/);
    expect(closed.getAllByText("A + B")).toHaveLength(2);
    expect(closed.getByText("UNPAIRED")).toHaveClass("warn");
    expect(closed.queryByText("EXACT")).toBeNull();
  });

  it("leaves a group the operator opened open while new trades arrive", async () => {
    await open();
    const group = screen.getByText("1 trade").closest("details");
    group.open = true;
    const more = closedGroup();
    await publish({ closed_trades: [{ ...more, trades: 2, rows: [more.rows[0], more.rows[0]] }] });
    expect(screen.getByText("2 trades").closest("details")).toBe(group);
    expect(group.open).toBe(true);
  });

  it("says when the list will not survive a restart", async () => {
    await open(stateDoc({ closed_trades: [], session: { session_state_enabled: false } }));
    expect(screen.getByText("No trades closed yet today.")).toBeInTheDocument();
    expect(screen.getByText(/starts empty after a restart/)).toBeInTheDocument();
  });
});

it("shows notices newest first, only when there are any", async () => {
  await open();
  expect(screen.queryByRole("heading", { name: "Notices" })).toBeNull();
  await publish({ notices: [
    { time: "10:00", strategy: "A", action: "EXIT_FAILED", detail: "no reply", urgent: true }, { time: "10:01", strategy: "B", action: "NOTE" },
  ] });
  const items = table("Notices").getAllByRole("listitem");
  expect(items[0]).toHaveTextContent("10:01NoteB");
  /* The runner's code, written for a person. */
  expect(items[1]).toHaveTextContent("10:00Exit failedA: no reply");
  expect(items[1]).toHaveClass("urgent");
});

describe("the chart controls", () => {
  const chart = () => library.current.charts[0];

  it("has already dropped the waiting line when the chart is made, so the chart gets its room", async () => {
    let waitingWhenMade = null;
    const create = library.current.createChart;
    library.current.createChart = (...args) => { waitingWhenMade = screen.queryByText(/Waiting/); return create(...args); };
    await open(stateDoc({ chart: { NIFTY: { state: "NO_DATA" } } }));
    expect(screen.getByText("Waiting for the first candle…")).toBeInTheDocument();
    expect(library.current.charts).toHaveLength(0);
    await publish({});
    expect(library.current.charts).toHaveLength(1);
    expect(waitingWhenMade).toBeNull();
  });

  const press = (name) => user.click(screen.getByRole("button", { name }));

  it("switches timeframe from memory and remembers it", async () => {
    await open();
    runner.fetch.mockClear();
    await press("5m");
    expect(screen.getByRole("heading", { name: /NIFTY, 5 minutes/ })).toBeInTheDocument();
    expect(runner.fetch.mock.calls.filter(([url]) => url.includes("/api/chart"))).toHaveLength(0);
    expect(screen.getByRole("button", { name: "5m" })).toHaveAttribute("aria-pressed", "true");
    expect(JSON.parse(localStorage.getItem(PREFS_KEY)).tf).toBe("5");
  });

  it("dims BANKNIFTY and says how to turn it on when the runner is not publishing it", async () => {
    localStorage.setItem(PREFS_KEY, JSON.stringify({ inst: "BANKNIFTY" }));
    await open();
    const button = screen.getByRole("button", { name: "BANKNIFTY" });
    expect(button).toBeDisabled();
    expect(button.title).toContain("DASHBOARD_BANKNIFTY_ENABLED=true");
    /* A saved choice that is not on offer must not leave the chart empty for good. */
    expect(screen.getByRole("button", { name: "NIFTY" })).toHaveAttribute("aria-pressed", "true");
    expect(chart().series[0].data).toHaveLength(5);
  });

  it("applies each checkbox to the chart and remembers it", async () => {
    await open();
    await user.click(screen.getByRole("checkbox", { name: "VWAP*" }));
    expect(chart().titled("VWAP*")[0].options.visible).toBe(false);
    expect(JSON.parse(localStorage.getItem(PREFS_KEY)).vwap).toBe(false);
  });

  it("keeps both of two changes made in the same instant", async () => {
    await open();
    act(() => {
      screen.getByRole("button", { name: "5m" }).click();
      screen.getByRole("checkbox", { name: "VWAP*" }).click();
    });
    expect(screen.getByRole("button", { name: "5m" })).toHaveAttribute("aria-pressed", "true");
    expect(JSON.parse(localStorage.getItem(PREFS_KEY))).toMatchObject({ tf: "5", vwap: false });
  });

  it("adds two indicators of the same kind, and removes one", async () => {
    await open();
    await press(/^Indicators/);
    await user.selectOptions(screen.getByRole("combobox", { name: "Indicator" }), "ema");
    const period = screen.getByRole("spinbutton", { name: "Period" });
    await user.clear(period);
    await user.type(period, "2");
    await press("Add");
    await user.clear(period);
    await user.type(period, "3");
    await press("Add");
    expect(chart().titled("EMA 2")).toHaveLength(1);
    expect(chart().titled("EMA 3")).toHaveLength(1);
    expect(screen.getByRole("button", { name: "Indicators 2" })).toBeInTheDocument();
    await press("Remove EMA 2");
    expect(chart().titled("EMA 2")).toHaveLength(0);
    /* Removing a row must not count as clicking away from the menu. */
    expect(screen.getByRole("button", { name: "Add" })).toBeInTheDocument();
    expect(JSON.parse(localStorage.getItem(PREFS_KEY)).indicators).toMatchObject([{ id: "ema", params: { period: 3 } }]);
  });

  it("closes a menu on a click elsewhere and on Escape", async () => {
    await open();
    await press(/^Indicators/);
    await user.click(screen.getByRole("heading", { name: /Open trades/ }));
    expect(screen.queryByRole("button", { name: "Add" })).toBeNull();
    await press(/^Indicators/);
    await user.keyboard("{Escape}");
    expect(screen.queryByRole("button", { name: "Add" })).toBeNull();
  });
});

describe("drawing support and resistance", () => {
  const chart = () => library.current.charts[0];
  const clickChart = (y) => act(async () => chart().clickListeners.forEach((listener) => listener({ point: { y } })));
  const press = (name) => user.click(screen.getByRole("button", { name }));
  const saved = () => JSON.parse(localStorage.getItem(DRAWINGS_KEY)).NIFTY;

  it("places a line, then a zone in two clicks, keeping the menu open", async () => {
    await open();
    await press(/^S\/R/);
    expect(screen.getByText(/Drag a level to move it/)).toBeInTheDocument();
    await press("Line");
    await clickChart(100);
    await press("Zone");
    await clickChart(400);
    expect(screen.getByText("First edge at 600.00 — click again for the other.")).toBeInTheDocument();
    await clickChart(300);
    expect(screen.getByText("Click once for the zone's first edge.")).toBeInTheDocument();
    expect(saved()).toMatchObject([{ kind: "line", prices: [900] }, { kind: "zone", prices: [700, 600] }]);
    expect(screen.getByRole("button", { name: "S/R 2" })).toBeInTheDocument();
  });

  it("edits a price only when the number is finished, then removes the level", async () => {
    localStorage.setItem(DRAWINGS_KEY, JSON.stringify({ NIFTY: [{ uid: "a", kind: "line", prices: [900], label: '"R" <1>' }] }));
    await open();
    await press(/^S\/R/);
    expect(screen.getByRole("textbox", { name: "Label" })).toHaveValue('"R" <1>');
    const price = screen.getByRole("spinbutton", { name: "Price" });
    await user.clear(price);
    await user.type(price, "2260");
    expect(chart().series[0].priceLines[0].price).toBe(900);
    await user.type(price, "0");
    await user.tab();
    expect(chart().series[0].priceLines[0].price).toBe(22600);
    await press("Remove level");
    expect(saved()).toEqual([]);
    expect(chart().series[0].priceLines).toEqual([]);
  });

  it("leaves a half-placed zone on the first Escape and closes the menu on the second", async () => {
    await open();
    await press(/^S\/R/);
    await press("Zone");
    await clickChart(400);
    await user.keyboard("{Escape}");
    expect(screen.getByText(/Drag a level to move it/)).toBeInTheDocument();
    await user.keyboard("{Escape}");
    expect(screen.queryByRole("button", { name: "Zone" })).toBeNull();
  });

  it("never sends anything to the runner", async () => {
    await open();
    await press(/^S\/R/);
    await press("Line");
    await clickChart(100);
    await press(/^Indicators/);
    await press("Add");
    await beat(2);
    expect(new Set(runner.methods)).toEqual(new Set(["GET"]));
  });
});

describe("the live / paper toggle", () => {
  const openWithToggle = async (row = {}) => {
    runner = pretendRunner(stateDoc({ strategies: [strategyRow(row)] }));
    runner.toggle = { enabled: true, token: "secret-token" };
    render(<LivePage />);
    await beat(0.1);
  };
  const press = (name) => user.click(screen.getByRole("button", { name }));
  const dialog = () => screen.queryByRole("dialog");

  it("offers no button unless the runner switched it on", async () => {
    await open();
    expect(screen.queryByRole("button", { name: /^Go / })).toBeNull();
  });

  it("sends one request, only after the strategy's name is typed exactly", async () => {
    await openWithToggle();
    await press("Go live");
    expect(dialog()).toHaveTextContent("LIVE places REAL broker orders with real money.");
    await user.type(screen.getByRole("textbox", { name: /strategy name/ }), "renko strategy");
    await user.click(within(dialog()).getByRole("button", { name: "Go live" }));
    expect(dialog()).toHaveTextContent("The name did not match. Nothing was changed.");
    expect(runner.posts).toEqual([]);
    await press("OK");
    expect(dialog()).toBeNull();
    await press("Go live");
    await user.type(screen.getByRole("textbox", { name: /strategy name/ }), "Renko Strategy{Enter}");
    await beat(0.1);
    expect(runner.posts).toHaveLength(1);
    expect(runner.posts[0]).toMatchObject({
      url: "/api/live-mode", headers: { "Content-Type": "application/json" },
      body: { strategy: "Renko Strategy", target: "LIVE", confirm: "Renko Strategy", token: "secret-token" },
    });
    expect(dialog()).toBeNull();
  });

  it("shows the runner's own reason for a refusal, and an unreachable runner", async () => {
    await openWithToggle();
    runner.toggleReply = { status: 503, body: "The toggle is busy; try again.\n" };
    await press("Go live");
    await user.type(screen.getByRole("textbox", { name: /strategy name/ }), "Renko Strategy{Enter}");
    await beat(0.1);
    expect(dialog()).toHaveTextContent("Not accepted (503): The toggle is busy; try again.");
    await press("OK");
    await press("Go live");
    runner.fetch.mockRejectedValue(new TypeError("refused"));
    await user.type(screen.getByRole("textbox", { name: /strategy name/ }), "Renko Strategy{Enter}");
    await beat(0.1);
    expect(dialog()).toHaveTextContent("Runner not reachable. Nothing was changed.");
  });

  it("keeps the dialog and what was typed while the table refreshes behind it", async () => {
    await openWithToggle();
    await press("Go live");
    await user.type(screen.getByRole("textbox", { name: /strategy name/ }), "Renko");
    await publish({ strategies: [strategyRow({ trades: 3 })] });
    expect(screen.getByRole("textbox", { name: /strategy name/ })).toHaveValue("Renko");
  });

  it("withdraws a pending switch by asking for the current mode", async () => {
    await openWithToggle({ toggle_status: "PENDING", requested_mode: "LIVE" });
    expect(screen.getByText("Live once flat")).toBeInTheDocument();
    await press("Withdraw");
    expect(dialog()).toHaveTextContent("It stays PAPER.");
    await user.click(within(dialog()).getByRole("button", { name: "Change nothing" }));
    expect(runner.posts).toEqual([]);
  });

  it("shows a refusal for ten minutes, with its reason, then lets it go", async () => {
    const refused = { toggle_status: "REFUSED", requested_mode: "LIVE", toggle_reason: 'account is "not" flat', toggle_at: "10:00:00" };
    await openWithToggle(refused);
    expect(screen.getByText("Live refused")).toHaveAttribute("title", 'account is "not" flat');
    await publish({ generated_at: "10:10:00", strategies: [strategyRow(refused)] });
    expect(screen.queryByText("Live refused")).toBeNull();
  });
});

it("flags a strategy whose numbers could not be read", async () => {
  await open(stateDoc({ strategies: [strategyRow({ snapshot_valid: false, open: null, total: null })] }));
  const row = rowOf(table("Per strategy"), "READ FAILED");
  expect(row.getAllByText("—")).toHaveLength(2);
  expect(row.getByText("+12,34,567.50")).toBeInTheDocument();
});

it("draws each strategy's share of the day, and lets idle ones step back", async () => {
  await open(stateDoc({ strategies: [
    strategyRow({ total: 2000 }), strategyRow({ strategy: "Loser", total: -500 }),
    strategyRow({ strategy: "Idle", trades: 0, open_positions: 0, realized: 0, open: 0, total: 0 }),
    /* Unread is not idle: its zeroes may be wrong. */
    strategyRow({ strategy: "Unread", trades: 0, open_positions: 0, total: null, snapshot_valid: false }),
  ] }));
  const rows = table("Per strategy");
  const line = (name) => rows.getByText(name).closest("tr");
  expect(line("Renko Strategy").querySelector(".share i")).toHaveClass("gain");
  expect(line("Renko Strategy").querySelector(".share i").style.width).toBe("100%");
  expect(line("Loser").querySelector(".share i")).toHaveClass("loss");
  expect(line("Loser").querySelector(".share i").style.width).toBe("25%");
  expect(line("Idle").querySelector(".share i")).toBeNull();
  expect(line("Idle")).toHaveClass("idle");
  expect(line("Unread")).not.toHaveClass("idle");
});

it("still works when the browser blocks storage", async () => {
  vi.spyOn(Storage.prototype, "getItem").mockImplementation(() => { throw new Error("blocked"); });
  vi.spyOn(Storage.prototype, "setItem").mockImplementation(() => { throw new Error("blocked"); });
  await open();
  fireEvent.click(screen.getByRole("button", { name: "5m" }));
  expect(screen.getByRole("heading", { name: /5 minutes/ })).toBeInTheDocument();
});
