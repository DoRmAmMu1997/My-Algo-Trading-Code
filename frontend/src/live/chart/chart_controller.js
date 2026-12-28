/* Drives the chart library, outside React.
 *
 * React is good at tables that change a little; this chart holds up to half a million
 * candles and a zoom the operator set by hand. So React only tells the controller what
 * it should show -- `update(settings)` when a control changes, `setDocument(doc)` on
 * each poll -- and the controller decides what has to be fetched or redrawn.
 *
 * It answers through callbacks: `onView` (title, caption, VWAP note), `onDrawings` (a
 * level was dragged) and `onPlace` (the chart was clicked with a drawing tool armed). */
import * as lightweightCharts from "lightweight-charts";
import { pointsFrom } from "./bar_merging.js";
import {
  OSCILLATOR_HEIGHT, createCprLayer, createDrawingLayer, createIndicatorLayer, setPaneHeight,
} from "./chart_layers.js";
import { INSTRUMENTS } from "./chart_prefs.js";
import { cprBandsForView, newestMonthBand, provenanceText } from "./cpr_geometry.js";
import { nearestEdge, round2 } from "./drawings.js";
import { createInstrumentData } from "./instrument_data.js";

/* Ask for older candles while this many are still to the left of the view, so the next
 * page is usually there before the operator reaches it. */
const PREFETCH_BARS = 200;
const CPR_SETTINGS = ["cpr", "cprPD", "cprRS1", "cprRS3"];

/* Whether the runner has a candle for an instrument yet; `info` is its block of the
 * state document. */
export function hasCandles(info) {
  return info?.state === "OK" && Boolean(info.last_bar);
}

/* The answer as JSON, or null when the runner has nothing at this address (a 404 or 503). A
 * runner that cannot be reached at all makes `fetch` throw; the callers handle that. */
async function fetchJson(url) {
  const response = await fetch(url, { cache: "no-store" });
  return response.ok ? response.json() : null;
}

/* Makes the controller of one chart. Nothing is drawn until the first candle arrives.
 *
 * `container` is the element the chart fills and `settings` the first `{prefs, drawings,
 * drawMode}`. The last two arguments exist for the tests, which pass a pretend chart
 * library and a pretend server. */
export function createChartController({
  container, settings, onView, onDrawings, onPlace, library = lightweightCharts, getJson = fetchJson,
}) {
  const data = Object.fromEntries(INSTRUMENTS.map((name) => [name, createInstrumentData(name, getJson)]));
  let doc = {};
  let destroyed = false;

  let chart = null;
  let candles;
  let vwap;
  let stochK;
  let stochD;
  let cprLayer;
  let indicatorLayer;
  let drawingLayer;
  let resizeWatcher = null;

  /* What is on screen: which instrument and timeframe, and the joined candles. */
  let shown = { inst: null, tf: null, bars: [] };
  let fitPending = false;
  let payloadInFlight = false;
  /* One history request at a time for the whole page: a limit on load, not state that
   * belongs to an instrument. */
  let historyInFlight = false;
  let dragging = null;

  /* The loaded data of the instrument on screen, and what the newest document says about
   * it. */
  const current = () => data[settings.prefs.inst];
  const liveInfo = () => (doc.chart || {})[settings.prefs.inst];

  /* ---------------------------------------------------------------- building */
  function buildChart() {
    chart = library.createChart(container, {
      layout: {
        background: { color: "#1b1f26" }, textColor: "#8b94a3",
        /* Left on deliberately: this is the library's attribution (Apache-2.0). */
        attributionLogo: true,
        /* The default separators are light grey and would draw a bright bar here. */
        panes: { enableResize: true, separatorColor: "#2c333d", separatorHoverColor: "rgba(91, 157, 217, 0.35)" },
      },
      grid: { vertLines: { color: "#232932" }, horzLines: { color: "#232932" } },
      rightPriceScale: { borderColor: "#2c333d" },
      timeScale: { borderColor: "#2c333d", timeVisible: true, secondsVisible: false },
      crosshair: { mode: library.CrosshairMode.Normal },
      autoSize: true,
    });
    candles = chart.addSeries(library.CandlestickSeries, {
      upColor: "#35c46b", downColor: "#ef5f5f", borderUpColor: "#35c46b", borderDownColor: "#ef5f5f",
      wickUpColor: "#35c46b", wickDownColor: "#ef5f5f",
    }, 0);
    vwap = chart.addSeries(library.LineSeries, {
      color: "#e8b13a", lineWidth: 1, priceLineVisible: false, lastValueVisible: false, title: "VWAP*",
    }, 0);
    stochK = chart.addSeries(library.LineSeries, { color: "#5b9dd9", lineWidth: 1, priceLineVisible: false, title: "%K" }, 1);
    stochD = chart.addSeries(library.LineSeries, { color: "#e8b13a", lineWidth: 1, priceLineVisible: false, title: "%D" }, 1);
    for (const price of [80, 20]) {
      stochK.createPriceLine({
        price, color: "#39414d", lineWidth: 1, lineStyle: library.LineStyle.Dotted, axisLabelVisible: true,
      });
    }
    cprLayer = createCprLayer(chart, library);
    indicatorLayer = createIndicatorLayer(chart, library);
    drawingLayer = createDrawingLayer(chart, candles, library);
    applyVwapVisibility();
    applyStochVisibility();

    resizeWatcher = new ResizeObserver(fitIfPending);
    resizeWatcher.observe(container);
    /* `from` goes negative once the view is past the first candle, so the test is "near
     * or beyond the left edge". */
    chart.timeScale().subscribeVisibleLogicalRangeChange((range) => {
      if (range && range.from <= PREFETCH_BARS) loadOlder();
    });
    chart.subscribeClick(({ point }) => {
      if (settings.drawMode === "off" || !point) return;
      const price = candles.coordinateToPrice(point.y);
      if (price !== null) onPlace(price);
    });
    /* A drag can only START over the chart, but it must finish even when the pointer
     * leaves it, or the level would stay glued to the cursor. */
    container.addEventListener("mousedown", beginDrag);
    window.addEventListener("mousemove", moveDrag);
    window.addEventListener("mouseup", endDrag);
  }

  /* A session VWAP means nothing on a daily candle. */
  function applyVwapVisibility() {
    vwap.applyOptions({ visible: settings.prefs.vwap && settings.prefs.tf !== "D" });
  }

  /* Only when the box changes, never on an ordinary redraw: it sets the pane's height,
   * and the operator may have dragged that somewhere else. */
  function applyStochVisibility() {
    const { stoch } = settings.prefs;
    stochK.applyOptions({ visible: stoch });
    stochD.applyOptions({ visible: stoch });
    /* Hiding the lines is not enough: the pane would keep its height and the price chart
     * would stay short. */
    setPaneHeight(chart, 1, stoch ? OSCILLATOR_HEIGHT : 1);
  }

  /* Fitting needs the container to HAVE a width. On a first paint, or in a tab that is
   * still hidden, it can be zero, and fitting then squeezes every candle into a few
   * pixels. So the fit waits, and is retried on resize and on every poll. */
  function fitIfPending() {
    if (!fitPending || !chart || !container.clientWidth) return;
    chart.timeScale().fitContent();
    fitPending = false;
  }

  /* ----------------------------------------------------------------- drawing */
  function drawCpr() {
    const { payload, ladders } = current();
    cprLayer.draw(cprBandsForView({
      bars: shown.bars, timeframe: settings.prefs.tf, ladders, liveCpr: payload.cpr, liveDays: payload.cpr_days,
    }), shown.bars, settings.prefs);
  }

  /* Redraw everything for the chosen instrument and timeframe, from memory. */
  function draw() {
    const source = current();
    if (!chart || !source.payload) return;
    const { inst, tf } = settings.prefs;
    const { payload, ladders } = source;
    const { bars, minutes, ...columns } = source.merged(tf, liveInfo()?.last_bar);

    candles.setData(bars);
    vwap.setData(pointsFrom(bars, columns.vwap));
    stochK.setData(pointsFrom(bars, columns.stochK));
    stochD.setData(pointsFrom(bars, columns.stochD));
    applyVwapVisibility();

    /* A new timeframe covers another span and a new instrument other prices, so the old
     * view would look empty. ONLY then: refitting every minute would undo the operator's
     * zoom. */
    if (shown.inst !== inst || shown.tf !== tf) fitPending = true;
    shown = { inst, tf, bars };
    fitIfPending();

    drawCpr();
    indicatorLayer.draw(settings.prefs.indicators, bars);
    drawingLayer.draw(settings.drawings, bars);

    const daily = tf === "D";
    const name = payload.instrument || inst;
    const vwapInfo = (payload.indicators || {}).vwap || {};
    onView({
      title: daily
        ? `${name} · daily · CPR from the prior MONTH (chart only)`
        : `${name} · ${minutes} minute${minutes === 1 ? "" : "s"} · CPR from prior session `
          + `${(payload.cpr && payload.cpr.window) || "09:15-15:15"} (chart only)`,
      provenance: provenanceText(payload.cpr, daily ? newestMonthBand(ladders) : null),
      vwapNote: vwapInfo.note || "",
      vwapIsProxy: vwapInfo.is_proxy !== false,
    });

    source.loadLadders().then((arrived) => {
      if (arrived && !destroyed && current() === source) draw();
    });
    /* Asked for outright rather than left to a scroll event: that event only comes after
     * a fit, and a container without a width can hold the fit back for good. */
    if (!source.hasHistory(tf)) loadOlder();
  }

  /* Redraw WITHOUT moving what the operator is looking at. Adding N older candles shifts
   * every position by N, so the view is moved by the same N. Returns N. */
  function redrawInPlace() {
    const scale = chart.timeScale();
    const before = scale.getVisibleLogicalRange();
    const same = shown.inst === settings.prefs.inst && shown.tf === settings.prefs.tf;
    const countBefore = same ? shown.bars.length : 0;
    draw();
    const added = shown.bars.length - countBefore;
    if (same && before && added > 0) scale.setVisibleLogicalRange({ from: before.from + added, to: before.to + added });
    return added;
  }

  /* Leaving the old candles up under the new instrument's name would be the chart
   * stating something untrue. */
  function empty() {
    for (const series of [candles, vwap, stochK, stochD]) series.setData([]);
    cprLayer.clear();
    indicatorLayer.empty();
    drawingLayer.clear();
    shown = { inst: null, tf: null, bars: [] };
    onView({ provenance: "" });
  }

  /* ----------------------------------------------------------------- loading */
  async function loadOlder() {
    const source = current();
    const { tf } = settings.prefs;
    if (historyInFlight || destroyed || !source.payload || !source.canLoadOlder(tf)) return;
    historyInFlight = true;
    let addedNothing = false;
    try {
      const arrived = await source.loadOlderPage(tf);
      const onScreen = !destroyed && current() === source && settings.prefs.tf === tf;
      if (arrived && onScreen) addedNothing = redrawInPlace() === 0;
    } catch {
      /* A failed page costs the scroll-back, never the chart. The next scroll retries. */
    } finally {
      historyInFlight = false;
    }
    /* Every bar was already in the live window, so the view did not move and no scroll
     * event will ask for the next page. Ends as soon as a page reaches further back. */
    if (addedNothing) loadOlder();
  }

  /* Bring the chart up to date with the newest document. The full candle arrays are
   * fetched only when a minute has closed; in between, only the forming one moves. */
  async function refresh() {
    const info = liveInfo();
    if (destroyed || !hasCandles(info)) return;
    if (!chart) buildChart();

    const source = current();
    if (info.series_version !== source.seriesVersion && !payloadInFlight) {
      payloadInFlight = true;
      try {
        const loaded = await source.loadPayload(info.series_version);
        if (destroyed) return;
        if (loaded && current() === source) redrawInPlace();
      } catch {
        return;  /* The old candles stay; the next poll tries again. */
      } finally {
        payloadInFlight = false;
      }
    }
    moveFormingCandle();
    fitIfPending();
  }

  /* Update the last candle from the newest document, about once a second. It is the only
   * part of the chart that moves between two finished minutes. */
  function moveFormingCandle() {
    const { inst, tf } = settings.prefs;
    const source = current();
    const info = liveInfo();
    if (!info || !source.payload || shown.inst !== inst || shown.tf !== tf || !shown.bars.length) return;
    let forming = tf === "5" ? info.last_bar_5m : info.last_bar;
    if (tf === "D") [forming] = source.today(info.last_bar);
    /* The library throws on a candle older than its last one, which happens when the
     * candles were fetched a moment after this document was built. */
    if (forming && forming.time >= shown.bars[shown.bars.length - 1].time) candles.update(forming);
  }

  /* ---------------------------------------------------------------- dragging */
  const heightOf = (event) => event.clientY - container.getBoundingClientRect().top;

  /* The mouse went down: if a drawn level is under the pointer, hold on to it. */
  function beginDrag(event) {
    if (settings.drawMode !== "off") return;
    dragging = nearestEdge(settings.drawings, heightOf(event), (price) => candles.priceToCoordinate(price));
    if (!dragging) return;
    /* Otherwise the same pointer would pan the chart underneath the level. */
    chart.applyOptions({ handleScroll: false, handleScale: false });
    event.preventDefault();
  }

  /* The mouse moved: the held level follows it. Shown at once, but not saved yet. */
  function moveDrag(event) {
    if (!dragging) return;
    const price = candles.coordinateToPrice(heightOf(event));
    if (price === null) return;
    const drawings = settings.drawings.map((item) => (item.uid === dragging.uid
      ? { ...item, prices: item.prices.map((old, index) => (index === dragging.index ? round2(price) : old)) }
      : item));
    settings = { ...settings, drawings };
    drawingLayer.draw(drawings, shown.bars);
    onDrawings(drawings, false);
  }

  /* The mouse was released, anywhere on the page: let go, and save where the level ended
   * up. */
  function endDrag() {
    if (!dragging) return;
    dragging = null;
    chart.applyOptions({ handleScroll: true, handleScale: true });
    onDrawings(settings.drawings, true);
  }

  return {
    setDocument(next) {
      doc = next;
      refresh();
    },

    /* `settings` is `{prefs, drawings, drawMode}`: the saved view, the levels of the
     * instrument on screen, and "off", "line" or "zone". */
    update(next) {
      const before = settings;
      settings = next;
      if (!chart) {
        refresh();
        return;
      }
      const changed = (names) => names.some((name) => before.prefs[name] !== next.prefs[name]);
      if (changed(["stoch"])) applyStochVisibility();
      if (changed(["inst", "tf"])) {
        if (current().payload) draw();
        else empty();
        refresh();
        return;
      }
      if (!current().payload) return;
      if (changed(["vwap"])) applyVwapVisibility();
      /* Only what changed is redrawn. After scrolling back there can be hundreds of
       * thousands of candles, and a checkbox touches none of them. */
      if (changed(CPR_SETTINGS)) drawCpr();
      if (changed(["indicators"])) indicatorLayer.draw(next.prefs.indicators, shown.bars);
      if (before.drawings !== next.drawings) drawingLayer.draw(next.drawings, shown.bars);
    },

    destroy() {
      destroyed = true;
      if (!chart) return;
      resizeWatcher.disconnect();
      container.removeEventListener("mousedown", beginDrag);
      window.removeEventListener("mousemove", moveDrag);
      window.removeEventListener("mouseup", endDrag);
      chart.remove();
    },
  };
}
