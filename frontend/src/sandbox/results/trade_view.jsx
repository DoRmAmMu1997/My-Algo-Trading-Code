/* One trade on the chart: candles, the strategy's own indicators, entry and exit, and the
 * option's candles below when the trade used one. */
import * as library from "lightweight-charts";
import { useEffect, useRef, useState } from "react";
import { CANDLE_COLORS, chartTheme, lineColor } from "../../shared/chart_theme.js";
import { ask } from "../sandbox_api.js";
import { Rupees } from "./figures.jsx";

const ENTRY = "#dfe4ec";
const EXIT = "#e8b13a";

/* The index chart. Returns the function that takes it down again, which is what React's
 * effects expect. */
function drawIndex(container, chartData) {
  const chart = library.createChart(container, chartTheme(library));
  const candles = chart.addSeries(library.CandlestickSeries, CANDLE_COLORS, 0);
  candles.setData(chartData.candles);
  const panes = [...new Set(chartData.lines.map((line) => line.pane).filter(Boolean))];
  chartData.lines.forEach((line, index) => {
    const series = chart.addSeries(library.LineSeries, {
      color: lineColor(index), lineWidth: 2, priceLineVisible: false, lastValueVisible: false, crosshairMarkerVisible: false,
    }, line.pane ? 1 + panes.indexOf(line.pane) : 0);
    series.setData(chartData.candles.flatMap(({ time }, at) => (
      line.values[at] === null ? [] : [{ time, value: line.values[at] }]
    )));
    for (const price of line.levels) {
      series.createPriceLine({ price, color: "#5f6672", lineWidth: 1, lineStyle: library.LineStyle.Dotted, axisLabelVisible: true });
    }
  });
  chart.panes().slice(1).forEach((pane) => pane.setHeight(90));
  const { entry, exit } = chartData;
  const markers = [{
    time: entry.time, position: entry.long ? "belowBar" : "aboveBar", shape: entry.long ? "arrowUp" : "arrowDown",
    color: ENTRY, text: `${entry.long ? "Long" : "Short"} ${entry.price}`,
  }];
  if (exit) markers.push({ time: exit.time, position: entry.long ? "aboveBar" : "belowBar", shape: "circle", color: EXIT, text: `Exit ${exit.price}` });
  library.createSeriesMarkers(candles, markers);
  chart.timeScale().fitContent();
  return () => chart.remove();
}

/* The option's own candles, with the price paid and the price received as dotted lines. */
function drawOption(container, option) {
  const chart = library.createChart(container, chartTheme(library));
  const candles = chart.addSeries(library.CandlestickSeries, CANDLE_COLORS, 0);
  candles.setData(option.candles);
  for (const [title, price, color] of [["Entry", option.entry.price, ENTRY], ["Exit", option.exit.price, EXIT]]) {
    if (price !== null) {
      candles.createPriceLine({ price, title, color, lineWidth: 1, lineStyle: library.LineStyle.Dotted, axisLabelVisible: true });
    }
  }
  chart.timeScale().fitContent();
  return () => chart.remove();
}

/* An empty box that `draw` fills with a chart. It is drawn again when `data` changes. */
function Chart({ draw, data, height, label }) {
  const container = useRef(null);
  useEffect(() => draw(container.current, data), [draw, data]);
  return <div ref={container} role="img" aria-label={label} style={{ height }} />;
}

/* `trade` is the row of the trade list, by column name. */
export function TradeView({ runId, trade, onClose }) {
  const [answer, setAnswer] = useState(null);
  useEffect(() => {
    let wanted = true;
    ask("trade", { id: runId, n: trade.n })
      .then((data) => ({ data }), (error) => ({ error: error.message }))
      .then((next) => { if (wanted) setAnswer({ ...next, n: trade.n }); });
    return () => { wanted = false; };
  }, [runId, trade.n]);
  const ready = answer?.n === trade.n ? answer : null;
  const data = ready?.data;
  const panes = data ? new Set(data.lines.map((line) => line.pane).filter(Boolean)).size : 0;

  return (
    <section className="trade-view" aria-label={`Trade ${trade.n}`}>
      <header>
        <h3>Trade {trade.n}: {trade.side.toLowerCase()} {trade.option || "the index"}</h3>
        <span className="muted">{trade.entry_time} to {trade.exit_time}, closed by {trade.reason.toLowerCase()}</span>
        <Rupees value={trade.net} signed />
        <button type="button" className="drop" aria-label="Close this chart" onClick={onClose}>×</button>
      </header>
      {ready?.error && <p className="problem">{ready.error}</p>}
      {data && (
        <>
          <p className="legend">
            {data.lines.map((line, index) => (
              <span key={line.label} className="key"><span className="stroke" style={{ background: lineColor(index) }} />{line.label}</span>
            ))}
            {!data.exit && <span className="muted">The trade is longer than this chart; its exit is not shown.</span>}
          </p>
          <Chart draw={drawIndex} data={data} height={320 + 90 * panes} label={`Index candles around trade ${trade.n}`} />
          {data.option && (
            <>
              <p className="legend">
                {trade.option}{data.option.exit.estimated && <span className="flag warn">EXIT PRICE ESTIMATED</span>}
              </p>
              <Chart draw={drawOption} data={data.option} height={200} label={`${trade.option} candles during trade ${trade.n}`} />
            </>
          )}
        </>
      )}
    </section>
  );
}
