/* Lines over time, with the values under the pointer spelled out above the chart.
 *
 * `lines` are `{label, color, points: [{time, value}], pane, area}`. Lines on different
 * scales go into different panes, one above the other, never onto two axes. */
import * as library from "lightweight-charts";
import { useEffect, useRef, useState } from "react";
import { chartTheme } from "../../shared/chart_theme.js";
import { dayText } from "./figures.jsx";

/* `format` writes a value for the axis and the legend. `label` describes the chart for
 * people who cannot see it. The chart is made anew when its lines change, which is seldom
 * enough. */
export function LineChart({ lines, height, format, label }) {
  const container = useRef(null);
  /* The day under the pointer and each line's value there; null when it is elsewhere. */
  const [pointed, setPointed] = useState(null);

  useEffect(() => {
    const theme = chartTheme(library);
    const chart = library.createChart(container.current, {
      ...theme, timeScale: { ...theme.timeScale, timeVisible: false }, localization: { priceFormatter: format },
    });
    const drawn = lines.map((line) => {
      const options = { priceLineVisible: false, lastValueVisible: false, lineWidth: 2 };
      const series = line.area
        ? chart.addSeries(library.BaselineSeries, {
          ...options, lineWidth: 1, baseValue: { type: "price", price: 0 }, topLineColor: line.color, bottomLineColor: line.color,
          topFillColor1: "rgba(0,0,0,0)", topFillColor2: "rgba(0,0,0,0)",
          bottomFillColor1: `${line.color}33`, bottomFillColor2: `${line.color}33`,
        }, line.pane || 0)
        : chart.addSeries(library.LineSeries, { ...options, color: line.color }, line.pane || 0);
      series.setData(line.points);
      return series;
    });
    const second = chart.panes()[1];
    if (second) second.setHeight(Math.round(height / 4));
    chart.timeScale().fitContent();
    chart.subscribeCrosshairMove(({ time, seriesData }) => {
      setPointed(time ? { time, values: drawn.map((series) => seriesData.get(series)?.value) } : null);
    });
    return () => chart.remove();
  }, [lines, height, format]);

  return (
    <figure className="line-chart">
      <figcaption>
        <span className="muted">{pointed ? dayText(pointed.time) : "Latest"}</span>
        {lines.map((line, index) => {
          const value = pointed ? pointed.values[index] : line.points.at(-1)?.value;
          return (
            <span key={line.label} className="key">
              <span className="stroke" style={{ background: line.color }} />
              <strong>{value === undefined ? "—" : format(value)}</strong> {line.label}
            </span>
          );
        })}
      </figcaption>
      <div ref={container} role="img" aria-label={label} style={{ height }} />
    </figure>
  );
}
