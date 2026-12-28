/* The three things drawn over the candles: CPR levels, menu indicators, and the
 * operator's own support and resistance. Each layer owns its series and can redraw or
 * clear them without touching the others. */
import { pointsFrom } from "./bar_merging.js";
import { CPR_LEVELS, cprLinePoints, cprRuns, dayKey, monthKey } from "./cpr_geometry.js";
import { DRAWING_COLORS, MAX_LABEL_LENGTH, shade, zoneSpan } from "./drawings.js";
import { indicatorSpecs } from "./chart_prefs.js";

/* Pane 0 is price and pane 1 the stochastic. Menu oscillators take 2 upward. */
const FIRST_MENU_PANE = 2;
export const OSCILLATOR_HEIGHT = 110;

/* Pane sizes are cosmetic, so a library that refuses one never stops the drawing. */
export function setPaneHeight(chart, index, height) {
  try {
    chart.panes()[index].setHeight(height);
  } catch {
    /* The library's own default height still draws. */
  }
}

/* CPR and the pivot levels. One series per level and run of days, all taken down and drawn
 * again when something they depend on changes. */
export function createCprLayer(chart, library) {
  let series = [];
  let drawn = null;

  /* Take every CPR line off the chart. */
  function clear() {
    for (const handle of series) chart.removeSeries(handle);
    series = [];
    drawn = null;
  }

  return {
    clear,

    draw(bands, bars, prefs) {
      /* Skips the work when nothing changed. EVERY input belongs in this list: a group
       * left out would make its checkbox appear to do nothing, and without the
       * instrument one index's levels could stay drawn over the other's candles. */
      const newest = bands[bands.length - 1];
      const signature = JSON.stringify([
        prefs.inst, prefs.tf === "D", bands.length, bands[0]?.from, newest?.to, newest?.levels.pivot,
        bars.length, bars[0]?.time, bars[bars.length - 1]?.time,
        prefs.cpr, prefs.cprPD, prefs.cprRS1, prefs.cprRS3,
      ]);
      if (signature === drawn) return;
      clear();
      drawn = signature;
      if (!prefs.cpr) return;

      const shown = { core: true, pd: prefs.cprPD, rs1: prefs.cprRS1, rs3: prefs.cprRS3 };
      const runs = cprRuns(bands, bars, prefs.tf === "D" ? monthKey : dayKey);
      for (const level of CPR_LEVELS.filter((item) => shown[item.group])) {
        runs.forEach((run, position) => {
          const points = cprLinePoints(run, level.key, bars);
          if (!points.length) return;
          const newestRun = position === runs.length - 1;
          const handle = chart.addSeries(library.LineSeries, {
            color: level.color,
            lineWidth: 1,
            /* Steps, so a level runs flat across its day and jumps at the next open. */
            lineType: library.LineType.WithSteps,
            priceLineVisible: false,
            /* Only the newest run is named on the price axis. BOTH options have to go
             * for the others: a series that keeps its title still prints it there. */
            lastValueVisible: newestRun,
            title: newestRun ? `${level.title} (chart)` : "",
          }, 0);
          handle.setData(points);
          series.push(handle);
        });
      }
    },
  };
}

/* The indicators chosen in the menu. Overlays share the candles' pane; oscillators such as
 * RSI get a pane of their own below. */
export function createIndicatorLayer(chart, library) {
  let items = [];
  let builtFrom = "[]";

  /* Take down every indicator, then the panes that are empty as a result. */
  function removeAll() {
    for (const handle of items.flatMap((item) => item.handles)) chart.removeSeries(handle);
    items = [];
    try {
      /* From the highest pane DOWN: the library renumbers panes when one goes, so going
       * up would delete the wrong ones. */
      for (let index = chart.panes().length - 1; index >= FIRST_MENU_PANE; index -= 1) chart.removePane(index);
    } catch {
      /* An empty pane is left until the next rebuild; everything else still draws. */
    }
  }

  /* Create the series for each chosen indicator, still without data. `draw` fills them. */
  function build(specs) {
    let nextPane = FIRST_MENU_PANE;
    for (const { entry, params } of specs) {
      const ownPane = entry.kind === "pane";
      const pane = ownPane ? nextPane : 0;
      if (ownPane) nextPane += 1;
      const handles = entry.compute([], params).map((line) => chart.addSeries(library.LineSeries, {
        color: line.color, lineWidth: 1, priceLineVisible: false, lastValueVisible: true, title: line.title,
      }, pane));
      /* RSI's 70/30, MACD's zero, ADX's 25. Hung off the first line, so they go with it. */
      for (const price of (ownPane && entry.guides) || []) {
        handles[0].createPriceLine({
          price, color: "#3a4150", lineWidth: 1, lineStyle: library.LineStyle.Dotted, axisLabelVisible: true,
        });
      }
      if (ownPane) setPaneHeight(chart, pane, OSCILLATOR_HEIGHT);
      items.push({ entry, params, handles });
    }
  }

  return {
    /* Rebuilds the series only when the SET changed, then refills them. A new minute or
     * a loaded page is just a refill. */
    draw(stored, bars) {
      const specs = indicatorSpecs(stored);
      const signature = JSON.stringify(specs.map(({ uid, id, params }) => [uid, id, params]));
      if (signature !== builtFrom) {
        removeAll();
        build(specs);
        builtFrom = signature;
      }
      for (const { entry, params, handles } of items) {
        const lines = entry.compute(bars, params);
        handles.forEach((handle, index) => handle.setData(pointsFrom(bars, lines[index].values)));
      }
    },

    empty() {
      for (const handle of items.flatMap((item) => item.handles)) handle.setData([]);
    },
  };
}

/* The operator's own support and resistance: lines as price lines, zones as shaded bands. */
export function createDrawingLayer(chart, candles, library) {
  let lines = [];
  let zones = [];

  /* Take every line and zone off the chart. */
  function clear() {
    for (const handle of lines) candles.removePriceLine(handle);
    for (const handle of zones) chart.removeSeries(handle);
    lines = [];
    zones = [];
  }

  return {
    clear,

    draw(drawings, bars) {
      clear();
      const span = zoneSpan(bars);
      for (const item of drawings) {
        const color = item.color || DRAWING_COLORS[0];
        if (item.kind === "line") {
          lines.push(candles.createPriceLine({
            price: item.prices[0], color, lineWidth: 1, lineStyle: library.LineStyle.Solid, axisLabelVisible: true,
            title: String(item.label || "").slice(0, MAX_LABEL_LENGTH),
          }));
        } else if (span) {
          /* A baseline series fills between its value and its base PRICE, which is exactly
           * a band: the value held at the top, the base at the bottom. */
          const top = Math.max(...item.prices);
          const handle = chart.addSeries(library.BaselineSeries, {
            baseValue: { type: "price", price: Math.min(...item.prices) },
            topLineColor: color, topFillColor1: shade(color, 0.18), topFillColor2: shade(color, 0.18),
            bottomLineColor: color, bottomFillColor1: "rgba(0,0,0,0)", bottomFillColor2: "rgba(0,0,0,0)",
            lineWidth: 1, priceLineVisible: false, lastValueVisible: false, crosshairMarkerVisible: false,
          }, 0);
          handle.setData(span.map((time) => ({ time, value: top })));
          zones.push(handle);
        }
      }
    },
  };
}
