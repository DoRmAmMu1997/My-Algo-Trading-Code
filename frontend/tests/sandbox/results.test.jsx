import { act, screen, within } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { fakeChartLibrary } from "../shared/fake_chart_library.js";
import { check, copy, emaCross, report, setUp, trade } from "./sandbox_helpers.jsx";

const library = vi.hoisted(() => ({ current: null }));
vi.mock("lightweight-charts", () => new Proxy({}, {
  get: (_target, name) => (name === "then" ? undefined : library.current?.[name]),
  has: () => true,
}));

/* What the tests below use, made fresh for each one. */
let server;
let user;
let button;
let press;
let last;
let fill;
let openTab;
let open;
let run;

beforeEach(() => {
  library.current = fakeChartLibrary();
  ({ server, user, button, press, last, fill, openTab, open, run } = setUp());
});

describe("reading the result", () => {
  it("draws profit above drawdown in separate panes, and can switch to index points", async () => {
    await open();
    await run();
    const [chart] = library.current.charts;
    expect(chart.series.map((series) => [series.pane, series.data.length])).toEqual([[0, report.curve.length], [1, report.curve.length]]);
    /* Pointing at a day replaces "Latest" with that day's values. */
    act(() => chart.crosshairListeners[0]({ time: "2026-01-20", seriesData: new Map([[chart.series[0], { value: 1234 }]]) }));
    expect(screen.getByText("20 Jan 2026")).toBeInTheDocument();
    expect(screen.getByText("₹1,234")).toBeInTheDocument();
    await press("Index points");
    expect(library.current.charts.at(-1).series[0].data.at(-1).value).toBe(report.curve.at(-1).points);
  });

  it("shows a dash, not a zero, for a month without a trade", async () => {
    await open();
    await run();
    await openTab("Monthly");
    const [row] = screen.getAllByRole("row").filter((item) => item.textContent.startsWith("2026"));
    expect(within(row).getAllByText("—")).toHaveLength(report.monthly[0].months.filter((value) => value === null).length);
  });

  it("explains where the money went", async () => {
    await open();
    await run();
    await openTab("Costs");
    const row = (name) => screen.getByText(name, { selector: "td" }).closest("tr");
    expect(row("Slippage")).toHaveTextContent(`−₹${Math.round(report.charges.slippage).toLocaleString("en-IN")}`);
    expect(screen.getByText(/An index trade is counted as if a future moved exactly like the index/)).toBeInTheDocument();
  });

  it("sorts the trades and opens one on the chart", async () => {
    await open();
    await run();
    await openTab("Trades");
    const net = report.trades.columns.indexOf("net");
    const worst = report.trades.rows.reduce((low, row) => (row[net] < low[net] ? row : low));
    await user.click(within(screen.getByRole("columnheader", { name: "Net" })).getByRole("button"));
    expect(screen.getByRole("columnheader", { name: /Net/ })).toHaveAttribute("aria-sort", "ascending");
    const [firstRow] = screen.getAllByRole("button", { name: /Show trade/ });
    expect(firstRow).toHaveAccessibleName(`Show trade ${worst[0]}`);
    await user.click(firstRow);
    const view = await screen.findByRole("region", { name: `Trade ${worst[0]}` });
    expect(fetch.mock.lastCall[0]).toBe(`/api/sandbox/trade?id=job-1&n=${worst[0]}`);
    await within(view).findByText("EMA(10)");
    const candles = library.current.charts.at(-1).series[0];
    expect(candles.data).toEqual(trade.candles);
    expect(candles.markers.map((marker) => marker.time)).toEqual([trade.entry.time, trade.exit.time]);
    await press("Close this chart");
    expect(screen.queryByRole("region", { name: /^Trade/ })).toBeNull();
  });

  it("shows a long list of trades a page at a time", async () => {
    const many = copy(report);
    many.trades.rows = Array.from({ length: 250 }, (_, index) => [index + 1, ...report.trades.rows[0].slice(1)]);
    server.results.run = many;
    await open();
    await run();
    await openTab("Trades");
    expect(screen.getAllByRole("button", { name: /Show trade/ })).toHaveLength(100);
    await press("Next page");
    await press("Next page");
    expect(screen.getAllByRole("button", { name: /Show trade/ })).toHaveLength(50);
    expect(screen.getByText("Page 3 of 3, 250 trades")).toBeInTheDocument();
    expect(button("Next page")).toBeDisabled();
  });

  it("marks a trade without an option price instead of showing zero", async () => {
    const some = copy(report);
    some.unit = "option";
    some.trades.rows[0].splice(-3, 3, null, null, "unpriced");
    server.results.run = some;
    await open();
    await run();
    await openTab("Trades");
    expect(screen.getByText("NO PRICE")).toBeInTheDocument();
    expect(screen.getByRole("columnheader", { name: "Option" })).toBeInTheDocument();
    /* No price is not a small price: that trade comes last whichever way the list is sorted. */
    const lastShown = () => screen.getAllByRole("button", { name: /Show trade/ }).at(-1);
    for (const direction of ["ascending", "descending"]) {
      await user.click(within(screen.getByRole("columnheader", { name: /^Net/ })).getByRole("button"));
      expect(screen.getByRole("columnheader", { name: /^Net/ })).toHaveAttribute("aria-sort", direction);
      expect(lastShown()).toHaveAccessibleName("Show trade 1");
    }
  });
});

describe("the overfitting check", () => {
  it("varies the chosen settings and reports counts, ranks and both halves", async () => {
    await open();
    await openTab("Overfitting check");
    await press("Run the check");
    expect(await screen.findByText(`${check.profitable} of ${check.tried} nearby settings made money. Yours came ${check.rank} of ${check.tried}.`)).toBeInTheDocument();
    expect(last("check").settings).toEqual(["ema.period=10", "ema.period=25"]);
    const cells = within(screen.getByRole("table", { name: /Net profit in thousands/ })).getAllByRole("cell").filter((cell) => cell.title);
    expect(cells).toHaveLength(25);
    expect(cells.findIndex((cell) => cell.classList.contains("yours"))).toBe(check.current);
    expect(screen.getByText(/The best setting of the first half was/)).toHaveTextContent(
      `In the second half it came ${check.best_first_half.rank_second} of ${check.tried}`,
    );
  });

  it("can vary one setting only, and survives a visit to another tab", async () => {
    await open();
    await openTab("Overfitting check");
    await user.selectOptions(screen.getByRole("combobox", { name: "and" }), "nothing else");
    await press("Run the check");
    await screen.findByText(/nearby settings made money/);
    expect(last("check").settings).toEqual(["ema.period=10"]);
    await openTab("Compare");
    await openTab("Overfitting check");
    expect(screen.getByText(/nearby settings made money/)).toBeInTheDocument();
    await fill(screen.getByRole("spinbutton", { name: "Lots" }), "3");
    expect(screen.getByText(/changed the strategy since this check/)).toBeInTheDocument();
  });
});

describe("comparing", () => {
  it("needs two saved strategies, then runs them on the same dates", async () => {
    server.saved = Object.fromEntries(["One", "Two", "Three"].map((name) => [name.toLowerCase(), { ...emaCross, name }]));
    server.results.compare = { strategies: ["One", "Two"].map((name) => ({ ...copy(report), name })) };
    await open();
    await openTab("Compare");
    const compare = button("Compare");
    expect(compare).toBeDisabled();
    await user.click(screen.getByRole("checkbox", { name: "One" }));
    await user.click(screen.getByRole("checkbox", { name: "Two" }));
    await user.click(compare);
    await screen.findByRole("columnheader", { name: "Two" });
    expect(last("compare")).toEqual({ ids: ["one", "two"], start: "", end: "" });
    const lines = library.current.charts.at(-1).series;
    expect(new Set(lines.map((series) => series.options.color)).size).toBe(2);
  });

  it("explains an empty comparison", async () => {
    await open();
    await openTab("Compare");
    expect(screen.getByText("Save at least two strategies to compare them here.")).toBeInTheDocument();
  });
});
