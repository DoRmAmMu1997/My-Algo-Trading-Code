/* The Sandbox page as a whole: opening it, running a strategy, and keeping saved ones apart
 * from unsaved work. */
import { render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { DRAFT_KEY, SandboxPage } from "../../src/sandbox/sandbox_page.jsx";
import { fakeChartLibrary } from "../shared/fake_chart_library.js";
import { copy, described, emaCross, report, rules, setUp } from "./sandbox_helpers.jsx";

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
let open;
let run;

beforeEach(() => {
  library.current = fakeChartLibrary();
  ({ server, user, button, press, last, fill, open, run } = setUp());
});

describe("opening the page", () => {
  it("starts with a starter strategy, shown as sentences and explained in words", async () => {
    await open();
    const entry = rules("Long entry");
    expect(entry.getByText("Go long when")).toBeInTheDocument();
    expect(entry.getByRole("combobox", { name: "Long entry rule 1, first value" })).toHaveDisplayValue("EMA");
    expect(entry.getByRole("spinbutton", { name: "Long entry rule 1, first value: EMA Period" })).toHaveValue(10);
    expect(entry.getByRole("combobox", { name: "Long entry rule 1, comparison" })).toHaveDisplayValue("crosses above");
    for (const line of described.rules) expect(screen.getByText(line)).toBeInTheDocument();
    expect(screen.getByText(/Press “Run backtest”/)).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Live" })).toHaveAttribute("href", "http://localhost:8787/");
  });

  it("says how to start the server when it is not running", async () => {
    server.down = true;
    render(<SandboxPage />);
    expect(await screen.findByRole("alert")).toHaveTextContent("python algo.py sandbox");
  });

  it("brings back unfinished work after a reload, and ignores work it cannot show", async () => {
    localStorage.setItem(DRAFT_KEY, JSON.stringify({ ...emaCross, name: "Half done" }));
    await open();
    expect(screen.getByRole("textbox", { name: "Name" })).toHaveValue("Half done");
    expect(screen.getByText("Not saved")).toBeInTheDocument();
  });

  it("ignores a kept strategy it can no longer show", async () => {
    localStorage.setItem(DRAFT_KEY, JSON.stringify({ ...emaCross, version: 0, name: "Old" }));
    await open();
    expect(screen.getByRole("textbox", { name: "Name" })).toHaveValue(emaCross.name);
  });
});

describe("running it", () => {
  it("shows progress, can be cancelled, and keeps the last result on screen", async () => {
    await open();
    await run();
    server.jobState = { state: "running", step: "Preparing option prices", done: 3, total: 84 };
    await press("Run backtest");
    expect(await screen.findByText("Preparing option prices (3 of 84)")).toBeInTheDocument();
    expect(button("Run backtest")).toBeDisabled();
    expect(screen.getByText("Net profit", { selector: ".label" })).toBeInTheDocument();
    await press("Cancel");
    expect(await screen.findByText("Cancelled.")).toBeInTheDocument();
    expect(last("cancel")).toEqual({ id: "job-1" });
    expect(button("Run backtest")).toBeEnabled();
  });

  it("shows why a run failed", async () => {
    server.jobState = { state: "failed", error: "No option prices were found." };
    await open();
    await press("Run backtest");
    expect(await screen.findByRole("alert")).toHaveTextContent("No option prices were found.");
  });

  it("leads with what is left after costs, drawdown and what weakens the result", async () => {
    server.results.run = { ...copy(report), notes: ["Only 9 trades. That is too few to judge a strategy by."] };
    server.results.run.headline = { ...report.headline, max_drawdown: 166741.2, profit_factor: null };
    server.results.run.charges = { gross: 11482, slippage: 33430, brokerage: 20280, taxes: 9854.4, net: -52082.4 };
    await open();
    await run();
    const figure = (name) => screen.getByText(name, { selector: ".label" }).nextSibling;
    expect(figure("Before costs")).toHaveTextContent("+₹11,482");
    expect(figure("Slippage")).toHaveTextContent("−₹33,430");
    expect(figure("Net profit")).toHaveTextContent("−₹52,082");
    expect(figure("Max drawdown")).toHaveTextContent("₹1,66,741");
    expect(figure("Profit factor")).toHaveTextContent("—");
    expect(screen.getByText(/too few to judge/)).toBeInTheDocument();
  });

  it("shows index points and no sum in rupees when no trade had an option price", async () => {
    server.results.run = { ...copy(report), headline: { ...report.headline, priced: 0, net: null } };
    await open();
    await press("Run backtest");
    await screen.findByText("Index points", { selector: ".label" });
    expect(screen.queryByText("Net profit", { selector: ".label" })).toBeNull();
  });

  it("runs on Ctrl+Enter from any field, but not while something is wrong", async () => {
    await open();
    await user.type(screen.getByRole("spinbutton", { name: "Lots" }), "{Control>}{Enter}{/Control}");
    await screen.findByText("Net profit", { selector: ".label" });
    server.refuse.describe = "Lots must be a number.";
    await user.clear(screen.getByRole("spinbutton", { name: "Lots" }));
    await screen.findByRole("alert");
    const before = server.sent.filter((item) => item.name === "run").length;
    await user.keyboard("{Control>}{Enter}{/Control}");
    expect(server.sent.filter((item) => item.name === "run")).toHaveLength(before);
  });

  it("carries on by itself once a stopped sandbox is running again", async () => {
    await open();
    server.down = true;
    await fill(screen.getByRole("spinbutton", { name: "Lots" }), "2");
    expect(await screen.findByRole("alert")).toHaveTextContent("Start it again with: python algo.py sandbox");
    expect(button("Run backtest")).toBeDisabled();
    server.down = false;
    /* Nothing on the page is touched here: the user is in the terminal, starting it. */
    await waitFor(() => expect(button("Run backtest")).toBeEnabled(), { timeout: 4000 });
    expect(screen.queryByRole("alert")).toBeNull();
  });

  it("folds the strategy's description away once there is a result, and opens it on a click", async () => {
    await open();
    const words = screen.getByRole("heading", { name: "What is being tested" }).closest("details");
    expect(words.open).toBe(true);
    await run();
    expect(words.open).toBe(false);
    await user.click(screen.getByRole("heading", { name: "What is being tested" }));
    expect(words.open).toBe(true);
  });

  it("says when the figures no longer belong to the strategy on screen", async () => {
    await open();
    await run();
    expect(screen.queryByText(/You have changed the strategy/)).toBeNull();
    await fill(screen.getByRole("spinbutton", { name: "Lots" }), "2");
    expect(screen.getByText(/You have changed the strategy since/)).toBeInTheDocument();
  });
});

describe("before the first run", () => {
  it("offers the starters, and asks before one replaces unsaved work", async () => {
    await open();
    await press("RSI reversal");
    await waitFor(() => expect(screen.getByRole("textbox", { name: "Name" })).toHaveValue("RSI reversal"));
    await fill(screen.getByRole("textbox", { name: "Name" }), "Mine");
    await press("Supertrend flip");
    expect(screen.getByRole("dialog", { name: /Changes to “Mine”/ })).toBeInTheDocument();
  });

  it("moves between the tabs with the arrow keys", async () => {
    await open();
    await user.click(screen.getByRole("tab", { name: "Overview" }));
    await user.keyboard("{ArrowLeft}");
    expect(screen.getByRole("tab", { name: "Compare" })).toHaveFocus();
    expect(screen.getByRole("tab", { name: "Compare" })).toHaveAttribute("aria-selected", "true");
    await user.keyboard("{ArrowRight}{ArrowRight}");
    expect(screen.getByRole("tab", { name: "Monthly" })).toHaveFocus();
    /* One stop for the Tab key: only the chosen tab can be reached with it. */
    expect(screen.getAllByRole("tab").filter((tab) => tab.tabIndex === 0)).toHaveLength(1);
  });
});

describe("saved strategies", () => {
  const nameBox = () => screen.getByRole("textbox", { name: "Name" });
  const choose = (name) => user.selectOptions(screen.getByRole("combobox", { name: "Open a strategy" }), name);

  it("saves under a new name, and asks before replacing another strategy", async () => {
    server.saved = { mine: { ...emaCross, name: "Mine" } };
    await open();
    await fill(nameBox(), "Second");
    await press("Save");
    expect(await screen.findByText("Saved “Second”.")).toBeInTheDocument();
    expect(server.saved.second.name).toBe("Second");
    await fill(nameBox(), "mine");
    await press("Save");
    expect(screen.getByRole("dialog", { name: "Replace the saved strategy “Mine”?" })).toBeInTheDocument();
    await press("Keep things as they are");
    expect(screen.queryByRole("dialog")).toBeNull();
    expect(server.saved.mine.name).toBe("Mine");
    await press("Save");
    await press("Replace it");
    await waitFor(() => expect(server.saved.mine.name).toBe("mine"));
  });

  it("knows after a reload that nothing changed since it was saved", async () => {
    const mine = { ...emaCross, name: "Mine", timeframe: 5 };
    server.saved = { mine };
    localStorage.setItem(DRAFT_KEY, JSON.stringify(mine));
    await open();
    expect(screen.queryByText("Not saved")).toBeNull();
    await choose("RSI reversal");
    await waitFor(() => expect(nameBox()).toHaveValue("RSI reversal"));
    expect(screen.queryByRole("dialog")).toBeNull();
  });

  it("still opens when the saved copy cannot be read", async () => {
    server.saved = { mine: { ...emaCross, name: "Mine" } };
    server.refuse.strategy = "That file is damaged.";
    localStorage.setItem(DRAFT_KEY, JSON.stringify({ ...emaCross, name: "Mine", timeframe: 5 }));
    await open();
    expect(nameBox()).toHaveValue("Mine");
    expect(screen.getByText("Not saved")).toBeInTheDocument();
  });

  it("asks before unsaved changes are lost", async () => {
    await open();
    await choose("RSI reversal");
    await waitFor(() => expect(nameBox()).toHaveValue("RSI reversal"));
    await fill(nameBox(), "RSI mine");
    await choose("Supertrend flip");
    expect(screen.getByRole("dialog", { name: /Changes to “RSI mine” that you have not saved will be lost/ })).toBeInTheDocument();
    expect(nameBox()).toHaveValue("RSI mine");
    await press("Open it");
    await waitFor(() => expect(nameBox()).toHaveValue("Supertrend flip"));
  });

  it("does not carry rules that were switched off into the next strategy", async () => {
    const mine = { ...copy(emaCross), name: "Mine" };
    mine.long.entry.conditions[0].left.params.period = 33;
    server.saved = { mine };
    await open();
    const short = () => screen.getByRole("checkbox", { name: /Short/ });
    const period = () => rules("Short entry").getByRole("spinbutton", { name: "Short entry rule 1, first value: EMA Period" });
    await user.click(short());
    await fill(period(), "7");
    await user.click(short());
    await choose("Mine");
    await waitFor(() => expect(nameBox()).toHaveValue("Mine"));
    await user.click(short());
    expect(period()).toHaveValue(33);
  });

  it("opens and deletes a saved strategy", async () => {
    server.saved = { mine: { ...emaCross, name: "Mine", timeframe: 5 } };
    await open();
    expect(screen.queryByRole("button", { name: "Delete" })).toBeNull();
    await choose("Mine");
    await waitFor(() => expect(screen.getByRole("combobox", { name: "Candles" })).toHaveDisplayValue("5 minutes"));
    await press("Delete");
    await press("Delete it");
    expect(await screen.findByText("Deleted “Mine”.")).toBeInTheDocument();
    expect(server.saved).toEqual({});
  });

  it("says when saving fails", async () => {
    server.refuse.save = "The disk is full.";
    await open();
    await press("Save");
    expect(await screen.findByText("The disk is full.")).toHaveClass("problem");
  });
});
