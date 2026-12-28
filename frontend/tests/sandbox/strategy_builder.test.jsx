import { screen } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { fakeChartLibrary } from "../shared/fake_chart_library.js";
import { catalogue, emaCross, rules, setUp } from "./sandbox_helpers.jsx";

const library = vi.hoisted(() => ({ current: null }));
vi.mock("lightweight-charts", () => new Proxy({}, {
  get: (_target, name) => (name === "then" ? undefined : library.current?.[name]),
  has: () => true,
}));

/* What the tests below use, made fresh for each one. */
let server;
let user;
let button;
let last;
let fill;
let open;
let run;

beforeEach(() => {
  library.current = fakeChartLibrary();
  ({ server, user, button, last, fill, open, run } = setUp());
});

describe("building a strategy", () => {
  it("sends exactly what the sentence says", async () => {
    await open();
    const entry = rules("Long entry");
    await user.click(entry.getByRole("button", { name: "Add another rule" }));
    await user.selectOptions(entry.getByRole("combobox", { name: "Long entry rule 2, first value" }), "RSI");
    await fill(entry.getByRole("spinbutton", { name: "Long entry rule 2, first value: RSI Period" }), "9");
    await user.selectOptions(entry.getByRole("combobox", { name: "Long entry rule 2, first value: which candle" }), "2 candles ago");
    await user.selectOptions(entry.getByRole("combobox", { name: "Long entry rule 2, comparison" }), "is above");
    await user.selectOptions(entry.getByRole("combobox", { name: "Long entry rule 2, second value" }), "Number");
    await fill(entry.getByRole("spinbutton", { name: "Long entry rule 2, second value: number" }), "55.5");
    await user.selectOptions(entry.getByRole("combobox", { name: "Long entry: need all rules or any" }), "or");
    await run();
    expect(last("run").strategy.long.entry).toEqual({
      match: "any",
      conditions: [emaCross.long.entry.conditions[0], {
        left: { kind: "indicator", id: "rsi", params: { period: 9 }, line: "rsi", ago: 2 }, op: "above", right: { kind: "number", value: 55.5 },
      }],
    });
  });

  it("offers the lines of an indicator that has several, and drops the second value for 'is rising'", async () => {
    await open();
    const exit = rules("Long exit");
    await user.selectOptions(exit.getByRole("combobox", { name: "Long exit rule 1, first value" }), "MACD");
    await user.selectOptions(exit.getByRole("combobox", { name: "Long exit rule 1, first value: line" }), "Histogram");
    await user.selectOptions(exit.getByRole("combobox", { name: "Long exit rule 1, comparison" }), "is falling");
    expect(exit.queryByRole("combobox", { name: "Long exit rule 1, second value" })).toBeNull();
    await run();
    expect(last("run").strategy.long.exit.conditions[0]).toEqual({
      left: { kind: "indicator", id: "macd", params: { fast: 12, slow: 26, signal: 9 }, line: "histogram", ago: 0 }, op: "falling", right: null,
    });
  });

  it("starts the short side as a mirror, and remembers a side that is switched off", async () => {
    await open();
    const short = screen.getByRole("checkbox", { name: /Short/ });
    await user.click(short);
    expect(rules("Short entry").getByRole("combobox", { name: "Short entry rule 1, comparison" })).toHaveDisplayValue("crosses below");
    await fill(rules("Short entry").getByRole("spinbutton", { name: "Short entry rule 1, first value: EMA Period" }), "7");
    await user.click(short);
    expect(screen.queryByRole("group", { name: "Short entry" })).toBeNull();
    await user.click(short);
    expect(rules("Short entry").getByRole("spinbutton", { name: "Short entry rule 1, first value: EMA Period" })).toHaveValue(7);
  });

  it("moves BANKNIFTY to index points, with its own lot size and without a premium stop", async () => {
    await open();
    await user.click(screen.getByRole("checkbox", { name: "Stop" }));
    await user.selectOptions(screen.getByRole("combobox", { name: "Stop unit" }), "% of premium");
    await user.selectOptions(screen.getByRole("combobox", { name: "Index" }), "BANKNIFTY");
    expect(screen.queryByRole("combobox", { name: "Choose by" })).toBeNull();
    await run();
    expect(last("run").strategy).toMatchObject({ instrument: "BANKNIFTY", trade: { kind: "index" }, stop: null, size: { lot_size: 30 } });
  });

  it("sets the option, stops, hours, lot growth and costs", async () => {
    await open();
    await user.selectOptions(screen.getByRole("combobox", { name: "Trade" }), "Sell weekly options");
    await user.selectOptions(screen.getByRole("combobox", { name: "Choose by" }), "strike");
    await user.selectOptions(screen.getByRole("combobox", { name: "Strike" }), "2 strikes out of the money");
    await user.click(screen.getByRole("checkbox", { name: "Target" }));
    await fill(screen.getByRole("spinbutton", { name: "Target distance" }), "1.5");
    await user.selectOptions(screen.getByRole("combobox", { name: "Target unit" }), "x ATR(14)");
    await user.selectOptions(screen.getByRole("combobox", { name: "Hold" }), "close every day");
    await user.click(screen.getByRole("checkbox", { name: "Grow with profit" }));
    await fill(screen.getByRole("spinbutton", { name: "Slippage %" }), "0.8");
    await user.click(button("Last year"));
    await run();
    expect(last("run").strategy).toMatchObject({
      trade: { kind: "option", action: "SELL", pick: "strike", steps: 2 }, target: { unit: "atr", value: 1.5 },
      hours: { hold: "intraday", square_off: "15:15" }, size: { scaling: { step: 100000, cut: true, max_lots: 0 } },
      costs: { slippage_pct: 0.8 }, start: "2025-12-24", end: "",
    });
  });

  it("shows the server's reason and stops a run while something is wrong", async () => {
    await open();
    server.refuse.describe = "Long entry rule 1: EMA Period must be a number.";
    await user.clear(rules("Long entry").getByRole("spinbutton", { name: "Long entry rule 1, first value: EMA Period" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("EMA Period must be a number.");
    expect(last("describe").strategy.long.entry.conditions[0].left.params.period).toBeNull();
    expect(button("Run backtest")).toBeDisabled();
    expect(button("Save")).toBeDisabled();
  });

  it("stops adding rules at the server's limit", async () => {
    await open();
    for (let count = 1; count < catalogue.limits.rules; count += 1) {
      await user.click(rules("Long entry").getByRole("button", { name: "Add another rule" }));
    }
    expect(rules("Long entry").queryByRole("button", { name: "Add another rule" })).toBeNull();
    await user.click(rules("Long entry").getByRole("button", { name: "Remove Long entry rule 1" }));
    expect(rules("Long entry").getByRole("button", { name: "Add another rule" })).toBeInTheDocument();
  });
});
