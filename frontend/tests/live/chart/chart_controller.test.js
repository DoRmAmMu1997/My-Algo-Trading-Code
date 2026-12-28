/* The chart as a whole, driven through its controller with a pretend chart library and a
 * pretend server. Checks what is drawn, when it is fetched, and what the view does. */
import { beforeEach, describe, expect, it, vi } from "vitest";
import { createChartController } from "../../../src/live/chart/chart_controller.js";
import { fakeChartLibrary } from "../../shared/fake_chart_library.js";

const DAY = 86_400;
const OPEN = 9 * 3600 + 15 * 60;
const minutes = (day, count, base = 100) => Array.from({ length: count }, (_, index) => ({
  time: day * DAY + OPEN + 60 * index, open: base, high: base + 2, low: base - 2, close: base + 1,
}));
const PREFS = {
  inst: "NIFTY", tf: "1", cpr: true, cprPD: true, cprRS1: false, cprRS3: false, vwap: true, stoch: true, indicators: [],
};
/* A CPR band whose levels are easy to recognise. */
const levels = (pivot) => ({ pivot, bc: pivot - 1, tc: pivot + 1, prev_high: pivot + 9, prev_low: pivot - 9, r1: pivot + 5 });

/* A pretend server: a table of address -> answer. A missing address is a 404 (null). */
let server;
let library;
let container;
let onView;
let onDrawings;
let onPlace;
let controller;

const payload = (instrument, bars, extra = {}) => ({
  instrument, cpr: { available: true, ...levels(100), window: "09:15-15:15" }, cpr_days: [],
  timeframes: {
    1: { minutes: 1, bars, vwap: bars.map(() => 7), stoch_k: [], stoch_d: [] },
    5: { minutes: 5, bars: bars.filter((_, index) => index % 5 === 0), vwap: [], stoch_k: [], stoch_d: [] },
  },
  indicators: { vwap: { note: "equal weight", is_proxy: true } }, ...extra,
});
const state = (instrument, version, bars) => ({
  [instrument]: { state: "OK", series_version: version, last_bar: bars[bars.length - 1], last_bar_5m: bars[bars.length - 1] },
});
const page = (bars, pages = 9) => ({ bars, pages });
/* The address the page asks for an older slice of candles. */
const historyUrl = (instrument, tf, number) => `/api/history?inst=${instrument}&tf=${tf}&page=${number}`;
/* Lets every pending answer arrive and be drawn. */
const settle = async () => {
  for (let turn = 0; turn < 10; turn += 1) await new Promise((resolve) => { setTimeout(resolve, 0); });
};
const chart = () => library.charts[0];
const candles = () => chart().series[0];
const requested = (text) => server.getJson.mock.calls.filter(([url]) => url.includes(text)).length;
const update = (changes, drawings = [], drawMode = "off") => {
  controller.update({ prefs: { ...PREFS, ...changes }, drawings, drawMode });
};

/* A controller on a pretend chart, with these settings and answers. */
function build(changes = {}) {
  controller = createChartController({
    container, library, getJson: server.getJson, onView, onDrawings, onPlace,
    settings: { prefs: { ...PREFS, ...changes }, drawings: [], drawMode: "off" },
  });
}

const today = minutes(10, 5);
beforeEach(() => {
  server = { answers: { "/api/chart?inst=NIFTY": payload("NIFTY", today) } };
  server.getJson = vi.fn(async (url) => server.answers[url] ?? null);
  library = fakeChartLibrary();
  container = document.createElement("div");
  Object.defineProperty(container, "clientWidth", { value: 800, configurable: true });
  onView = vi.fn();
  onDrawings = vi.fn();
  onPlace = vi.fn();
  return () => controller.destroy();
});

describe("live candles", () => {
  it("draws nothing until the runner has a candle", async () => {
    build();
    controller.setDocument({ chart: { NIFTY: { state: "NO_DATA" } } });
    controller.setDocument({});
    await settle();
    expect(library.charts).toHaveLength(0);
  });

  it("refetches the candles only when a minute closes, and moves the forming one in between", async () => {
    build();
    controller.setDocument({ chart: state("NIFTY", 1, today) });
    await settle();
    expect(candles().data).toEqual(today);
    const forming = { ...today[4], close: 999 };
    controller.setDocument({ chart: { NIFTY: { ...state("NIFTY", 1, today).NIFTY, last_bar: forming } } });
    await settle();
    expect(requested("/api/chart")).toBe(1);
    expect(candles().updates.at(-1)).toEqual(forming);
    controller.setDocument({ chart: state("NIFTY", 2, today) });
    await settle();
    expect(requested("/api/chart")).toBe(2);
  });

  it("asks once while an answer is still in the air", async () => {
    build();
    controller.setDocument({ chart: state("NIFTY", 1, today) });
    controller.setDocument({ chart: state("NIFTY", 1, today) });
    await settle();
    expect(requested("/api/chart")).toBe(1);
  });

  it("keeps the old candles when a request fails, and tries again on the next poll", async () => {
    build();
    server.getJson.mockRejectedValueOnce(new TypeError("refused"));
    controller.setDocument({ chart: state("NIFTY", 1, today) });
    await settle();
    controller.setDocument({ chart: state("NIFTY", 1, today) });
    await settle();
    expect(candles().data).toEqual(today);
  });

  it("never hands the library a forming bar older than the last one drawn (it would throw)", async () => {
    build();
    controller.setDocument({ chart: { NIFTY: { ...state("NIFTY", 1, today).NIFTY, last_bar: today[1] } } });
    await settle();
    expect(candles().updates).toEqual([]);
  });

  it("folds the forming minute into today's candle on the daily chart", async () => {
    build({ tf: "D" });
    const forming = { ...today[4], time: today[4].time + 60, high: 500, close: 450 };
    controller.setDocument({ chart: { NIFTY: { ...state("NIFTY", 1, today).NIFTY, last_bar: forming } } });
    await settle();
    expect(candles().updates.at(-1)).toMatchObject({ time: 10 * DAY + OPEN, high: 500, close: 450 });
  });
});

describe("the caption and title", () => {
  it("names the payload's own instrument, its timeframe and the VWAP note", async () => {
    build();
    controller.setDocument({ chart: state("NIFTY", 1, today) });
    await settle();
    expect(onView.mock.lastCall[0]).toMatchObject({
      title: "NIFTY, 1 minute. CPR from the prior session 09:15-15:15 (chart only)", vwapNote: "equal weight", vwapIsProxy: true,
    });
    update({ tf: "5" });
    expect(onView.mock.lastCall[0].title).toContain("NIFTY, 5 minutes.");
    update({ tf: "D" });
    expect(onView.mock.lastCall[0].title).toBe("NIFTY, daily. CPR from the prior MONTH (chart only)");
  });
});

describe("CPR levels", () => {
  const pivots = () => chart().titled("P (chart)");

  beforeEach(() => {
    server.answers[historyUrl("NIFTY", "cpr", 0)] = {
      day: [7, 8].map((day) => ({ date: String(day), from: day * DAY + OPEN, to: day * DAY + OPEN + 240, levels: levels(day) })),
      month: [],
    };
    server.answers[historyUrl("NIFTY", "1", 0)] = page([...minutes(7, 5), ...minutes(8, 5), ...minutes(9, 5)], 1);
  });

  it("draws steps, and ends a run where a loaded day has no band", async () => {
    build();
    controller.setDocument({ chart: state("NIFTY", 1, today) });
    await settle();
    const cyan = chart().series.filter((item) => item.options.color === "#3fc9d9");
    expect(cyan).toHaveLength(2);
    expect(cyan.every((item) => item.options.lineType === library.LineType.WithSteps)).toBe(true);
    /* Day 9 has candles and no band, so the first run stops on day 8's last bar. */
    expect(cyan[0].data.at(-1).time).toBe(8 * DAY + OPEN + 240);
    expect(cyan.flatMap((item) => item.data).every((point) => Number.isFinite(point.value))).toBe(true);
    /* Only the newest run is labelled on the axis; an older one clears title AND value. */
    expect(cyan.map((item) => [item.options.title, item.options.lastValueVisible]))
      .toEqual([["", false], ["P (chart)", true]]);
  });

  it("redraws when any group's box, the timeframe or the instrument changes, and not otherwise", async () => {
    server.answers["/api/chart?inst=BANKNIFTY"] = payload("BANKNIFTY", today);
    build();
    const both = { ...state("NIFTY", 1, today), ...state("BANKNIFTY", 1, today) };
    controller.setDocument({ chart: both });
    await settle();
    const drawn = pivots()[0];
    controller.setDocument({ chart: both });
    await settle();
    expect(pivots()[0]).toBe(drawn);
    update({ cprRS1: true });
    expect(chart().titled("R1 (chart)")).toHaveLength(1);
    update({ cprPD: false });
    expect(chart().titled("PDH (chart)")).toHaveLength(0);
    update({ cpr: false });
    expect(pivots()).toHaveLength(0);
    update({});
    /* Load the other index once, so the next switch between them is from memory. Both
     * hold the SAME times and pivot here; only the instrument tells them apart. */
    update({ inst: "BANKNIFTY" });
    await settle();
    update({});
    const nifty = pivots()[0];
    update({ inst: "BANKNIFTY" });
    expect(pivots()[0]).not.toBe(nifty);
  });

  it("asks for the ladder again after a failure, but only until it has one", async () => {
    const ladders = server.answers[historyUrl("NIFTY", "cpr", 0)];
    delete server.answers[historyUrl("NIFTY", "cpr", 0)];
    build();
    controller.setDocument({ chart: state("NIFTY", 1, today) });
    await settle();
    server.answers[historyUrl("NIFTY", "cpr", 0)] = ladders;
    for (const version of [2, 3, 4]) { controller.setDocument({ chart: state("NIFTY", version, today) }); await settle(); }
    const asked = requested("tf=cpr");
    controller.setDocument({ chart: state("NIFTY", 5, today) });
    await settle();
    expect(requested("tf=cpr")).toBe(asked);
  });
});

describe("scrolling back", () => {
  it("fetches the first page without waiting for a scroll event", async () => {
    server.answers[historyUrl("NIFTY", "1", 0)] = page(minutes(9, 5));
    build();
    controller.setDocument({ chart: state("NIFTY", 1, today) });
    await settle();
    expect(candles().data).toEqual([...minutes(9, 5), ...today]);
  });

  it("keeps the operator looking at the same candles when older ones arrive", async () => {
    build();
    controller.setDocument({ chart: state("NIFTY", 1, today) });
    await settle();
    const fits = chart().fits;
    chart().range = { from: 1, to: 4 };
    server.answers[historyUrl("NIFTY", "1", 0)] = page(minutes(9, 5));
    chart().rangeListeners.forEach((listener) => listener({ from: 1, to: 4 }));
    await settle();
    expect(chart().range).toEqual({ from: 6, to: 9 });
    expect(chart().fits).toBe(fits);
  });

  it("does not ask while the viewport is far from the left edge", async () => {
    server.answers[historyUrl("NIFTY", "1", 0)] = page(minutes(9, 5));
    build();
    controller.setDocument({ chart: state("NIFTY", 1, today) });
    await settle();
    const asked = requested("tf=1");
    chart().rangeListeners.forEach((listener) => { listener({ from: 900, to: 1000 }); listener(null); });
    await settle();
    expect(requested("tf=1")).toBe(asked);
  });

  it("pulls the next page itself when a page adds nothing to the chart", async () => {
    server.answers[historyUrl("NIFTY", "1", 0)] = page(today.slice(2));
    server.answers[historyUrl("NIFTY", "1", 1)] = page(minutes(9, 5));
    build();
    controller.setDocument({ chart: state("NIFTY", 1, today) });
    await settle();
    expect(candles().data[0].time).toBe(9 * DAY + OPEN);
  });

  it("reads 'not found' as 'still loading' before the first page and as 'the end' after it", async () => {
    build();
    controller.setDocument({ chart: state("NIFTY", 1, today) });
    await settle();
    server.answers[historyUrl("NIFTY", "1", 0)] = page(minutes(9, 5));
    const scrollToEdge = async () => { chart().rangeListeners.forEach((listen) => listen({ from: 0, to: 5 })); await settle(); };
    await scrollToEdge();
    expect(candles().data).toHaveLength(10);
    await scrollToEdge();
    const asked = requested("page=1");
    await scrollToEdge();
    expect(asked).toBe(1);
    expect(requested("page=1")).toBe(1);
  });

  it("stops asking after five minutes of 'not found', because there is no history file", async () => {
    build();
    const clock = vi.spyOn(Date, "now").mockReturnValue(0);
    controller.setDocument({ chart: state("NIFTY", 1, today) });
    await settle();
    clock.mockReturnValue(6 * 60 * 1000);
    const scrollToEdge = async () => { chart().rangeListeners.forEach((listen) => listen({ from: 0, to: 5 })); await settle(); };
    await scrollToEdge();
    const asked = requested("tf=1");
    await scrollToEdge();
    expect(requested("tf=1")).toBe(asked);
  });

  it("gives the daily chart the stochastic that came with its pages, lined up with its candles", async () => {
    server.answers[historyUrl("NIFTY", "D", 0)] = { ...page([{ ...today[0], time: 9 * DAY + OPEN }], 1), stoch_k: [55], stoch_d: [44] };
    build({ tf: "D" });
    controller.setDocument({ chart: state("NIFTY", 1, today) });
    await settle();
    expect(chart().titled("%K")[0].data).toEqual([{ time: 9 * DAY + OPEN, value: 55 }]);
    expect(chart().titled("VWAP*")[0].options.visible).toBe(false);
  });
});

describe("two instruments", () => {
  const bank = minutes(10, 5, 5000);

  beforeEach(() => { server.answers["/api/chart?inst=BANKNIFTY"] = payload("BANKNIFTY", bank); });
  const both = { ...state("NIFTY", 1, today), ...state("BANKNIFTY", 1, bank) };

  it("empties every series when switching to one with nothing loaded yet", async () => {
    build({ indicators: [{ uid: "e", id: "ema", params: { period: 2 } }] });
    controller.setDocument({ chart: state("NIFTY", 1, today) });
    await settle();
    update({ inst: "BANKNIFTY", indicators: [{ uid: "e", id: "ema", params: { period: 2 } }] });
    expect(chart().series.every((series) => series.data.length === 0)).toBe(true);
    expect(chart().titled("P (chart)")).toHaveLength(0);
    expect(onView.mock.lastCall[0]).toEqual({ provenance: "" });
  });

  it("files a late reply under the instrument it was asked for", async () => {
    build();
    let release;
    server.getJson.mockImplementationOnce(() => new Promise((resolve) => { release = () => resolve(payload("NIFTY", today)); }));
    controller.setDocument({ chart: both });
    update({ inst: "BANKNIFTY" });
    release();
    await settle();
    controller.setDocument({ chart: both });
    await settle();
    expect(candles().data).toEqual(bank);
    expect(candles().updates.every((bar) => bar.close > 4000)).toBe(true);
    update({});
    expect(candles().data).toEqual(today);
    expect(requested("/api/chart?inst=NIFTY")).toBe(1);
  });

  it("lets one run out of history without switching off the other", async () => {
    server.answers[historyUrl("NIFTY", "1", 0)] = page(minutes(9, 5), 1);
    server.answers[historyUrl("BANKNIFTY", "1", 0)] = page(minutes(9, 5, 5000), 1);
    build();
    controller.setDocument({ chart: both });
    await settle();
    update({ inst: "BANKNIFTY" });
    await settle();
    expect(candles().data).toHaveLength(10);
    expect(candles().data[0].close).toBe(5001);
  });

  it("refits the view after a switch, because the prices are far apart", async () => {
    build();
    controller.setDocument({ chart: both });
    await settle();
    const fits = chart().fits;
    update({ inst: "BANKNIFTY" });
    await settle();
    expect(chart().fits).toBe(fits + 1);
  });
});

describe("fitting the view", () => {
  it("waits for a container that has no width yet", async () => {
    Object.defineProperty(container, "clientWidth", { value: 0, configurable: true });
    build();
    controller.setDocument({ chart: state("NIFTY", 1, today) });
    await settle();
    expect(chart().fits).toBe(0);
    Object.defineProperty(container, "clientWidth", { value: 800, configurable: true });
    controller.setDocument({ chart: state("NIFTY", 1, today) });
    await settle();
    expect(chart().fits).toBe(1);
  });

  it("does not refit when a minute closes, so a zoom is kept", async () => {
    build();
    controller.setDocument({ chart: state("NIFTY", 1, today) });
    await settle();
    controller.setDocument({ chart: state("NIFTY", 2, today) });
    await settle();
    expect(chart().fits).toBe(1);
  });
});

describe("indicators from the menu", () => {
  const rsi = { uid: "r", id: "rsi", params: { period: 2 } };
  const adx = { uid: "a", id: "adx", params: { period: 2 } };
  const ema = { uid: "e", id: "ema", params: { period: 2 } };

  it("draws saved ones on the first load: prices together, oscillators in their own panes", async () => {
    build({ indicators: [ema, rsi, adx] });
    controller.setDocument({ chart: state("NIFTY", 1, today) });
    await settle();
    expect(chart().titled("EMA 2")[0].pane).toBe(0);
    expect(chart().titled("RSI 2")[0].pane).toBe(2);
    expect(chart().titled("ADX 2")[0].pane).toBe(3);
    expect(chart().titled("RSI 2")[0].priceLines.map((guide) => guide.price)).toEqual([70, 30]);
    expect(chart().titled("EMA 2")[0].data).toHaveLength(4);
  });

  it("closes panes from the highest number down when one is removed", async () => {
    build({ indicators: [rsi, adx] });
    controller.setDocument({ chart: state("NIFTY", 1, today) });
    await settle();
    update({ indicators: [adx] });
    expect(chart().removedPanes).toEqual([3, 2]);
    expect(chart().titled("ADX 2")[0].pane).toBe(2);
    expect(chart().titled("RSI 2")).toHaveLength(0);
  });

  it("does not rebuild anything on an ordinary minute", async () => {
    build({ indicators: [ema] });
    controller.setDocument({ chart: state("NIFTY", 1, today) });
    await settle();
    const handle = chart().titled("EMA 2")[0];
    controller.setDocument({ chart: state("NIFTY", 2, today) });
    await settle();
    expect(chart().titled("EMA 2")[0]).toBe(handle);
  });

  it("hides VWAP and collapses the stochastic pane from their boxes", async () => {
    build();
    controller.setDocument({ chart: state("NIFTY", 1, today) });
    await settle();
    update({ vwap: false, stoch: false });
    expect(chart().titled("VWAP*")[0].options.visible).toBe(false);
    expect(chart().titled("%K")[0].options.visible).toBe(false);
    expect(chart().paneHeights[1]).toBe(1);
  });

  it("leaves a pane the operator resized alone when a minute closes or the timeframe changes", async () => {
    build({ indicators: [rsi] });
    controller.setDocument({ chart: state("NIFTY", 1, today) });
    await settle();
    chart().paneHeights = { 1: 250, 2: 300 };
    controller.setDocument({ chart: state("NIFTY", 2, today) });
    await settle();
    update({ tf: "5", indicators: [rsi] });
    expect(chart().paneHeights).toEqual({ 1: 250, 2: 300 });
  });
});

describe("support and resistance", () => {
  const line = { uid: "l", kind: "line", prices: [900], color: "#ef5f5f", label: "R" };
  const zone = { uid: "z", kind: "zone", prices: [800, 700], color: "#35c46b" };
  /* One mouse event at a height on the chart. */
  const mouse = (target, type, clientY) => target.dispatchEvent(new MouseEvent(type, { clientY, bubbles: true, cancelable: true }));

  beforeEach(async () => {
    build();
    controller.setDocument({ chart: state("NIFTY", 1, today) });
    await settle();
    update({}, [line, zone]);
    candles().pixels = { 900: 100, 800: 200, 700: 300 };
  });

  it("draws a line as a price line and a zone as a filled band between loaded candles", () => {
    expect(candles().priceLines).toMatchObject([{ price: 900, title: "R" }]);
    const band = chart().series.find((series) => series.type === "baseline");
    expect(band.options.baseValue).toEqual({ type: "price", price: 700 });
    expect(band.data).toEqual([{ time: today[0].time, value: 800 }, { time: today[4].time, value: 800 }]);
  });

  it("moves a dragged edge, holds the chart still meanwhile, and saves only when released", () => {
    mouse(container, "mousedown", 201);
    expect(chart().options).toMatchObject({ handleScroll: false, handleScale: false });
    mouse(window, "mousemove", 150);
    expect(onDrawings.mock.lastCall).toEqual([[line, { ...zone, prices: [850, 700] }], false]);
    mouse(window, "mouseup", 150);
    expect(onDrawings.mock.lastCall).toEqual([[line, { ...zone, prices: [850, 700] }], true]);
    expect(chart().options).toMatchObject({ handleScroll: true, handleScale: true });
    onDrawings.mockClear();
    mouse(window, "mousemove", 10);
    mouse(window, "mouseup", 10);
    expect(onDrawings).not.toHaveBeenCalled();
  });

  it("leaves the chart free to pan when nothing was grabbed", () => {
    mouse(container, "mousedown", 500);
    expect(chart().options.handleScroll).not.toBe(false);
  });

  it("reports the clicked price only while a tool is armed", () => {
    const click = () => chart().clickListeners.forEach((listener) => { listener({ point: { y: 40 } }); listener({}); });
    click();
    expect(onPlace).not.toHaveBeenCalled();
    update({}, [line], "line");
    click();
    expect(onPlace.mock.calls).toEqual([[960]]);
    /* An armed tool places levels; it never drags one. */
    mouse(container, "mousedown", 100);
    expect(chart().options.handleScroll).not.toBe(false);
  });
});

it("lets go of the page when it closes", async () => {
  build();
  controller.setDocument({ chart: state("NIFTY", 1, today) });
  await settle();
  controller.destroy();
  expect(chart().removed).toBe(true);
  controller.setDocument({ chart: state("NIFTY", 2, today) });
  await settle();
  expect(requested("/api/chart")).toBe(1);
});
