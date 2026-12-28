/* Several saved strategies over the same dates, side by side. */
import { useMemo, useState } from "react";
import { lineColor } from "../../shared/chart_theme.js";
import { Field } from "../fields.jsx";
import { Figure, Rupees } from "./figures.jsx";
import { JobStatus } from "./job_status.jsx";
import { LineChart } from "./line_chart.jsx";

/* Whole rupees for the chart's axis, which takes text rather than a component. */
const rupeeText = (value) => `${value < 0 ? "−" : ""}₹${Math.abs(Math.round(value)).toLocaleString("en-IN")}`;
const ROWS = [
  ["Net profit", (head) => <Rupees value={head.net} signed />], ["Max drawdown", (head) => <Rupees value={head.max_drawdown} />],
  ["Net / drawdown", (head) => <Figure value={head.net_per_drawdown} />],
  ["Return on capital", (head) => <Figure value={head.return_pct} digits={1} suffix="%" signed />],
  ["Profit factor", (head) => <Figure value={head.profit_factor} />], ["Win rate", (head) => <Figure value={head.win_rate} digits={1} suffix="%" />],
  ["Trades", (head) => head.trades.toLocaleString("en-IN")], ["Index points", (head) => <Figure value={head.points} digits={0} signed />],
  ["Losing months", (head) => `${head.losing_months} of ${head.months}`], ["Sharpe ratio", (head) => <Figure value={head.sharpe} />],
];

/* The finished comparison: one line per strategy, the same figures side by side, and what
 * weakens each result. */
function Comparison({ strategies }) {
  const lines = useMemo(() => strategies.map((item, index) => ({
    /* Two strategies can share a name only if one was renamed since; the number keeps
     * their keys apart. */
    label: item.name, color: lineColor(index), points: item.curve.map((row) => ({ time: row.time, value: row.net })),
  })), [strategies]);
  return (
    <>
      <LineChart lines={lines} height={320} format={rupeeText} label="Net profit of each strategy over time" />
      <div className="scroll">
        <table>
          <thead>
            <tr>
              <th />
              {strategies.map((item, index) => (
                <th key={item.name} className="num"><span className="stroke" style={{ background: lineColor(index) }} /> {item.name}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {ROWS.map(([name, show]) => (
              <tr key={name}><td>{name}</td>{strategies.map((item) => <td key={item.name} className="num">{show(item.headline)}</td>)}</tr>
            ))}
          </tbody>
        </table>
      </div>
      {strategies.filter((item) => item.notes.length).map((item) => (
        <p key={item.name} className="menu-note"><strong>{item.name}:</strong> {item.notes.join(" ")}</p>
      ))}
    </>
  );
}

/* `saved` are the saved strategies and `limit` how many the server compares at once. */
export function CompareTab({ job, saved, limit }) {
  const [chosen, setChosen] = useState([]);
  const [dates, setDates] = useState({ start: "", end: "" });
  const ids = chosen.filter((id) => saved.some((item) => item.id === id));
  if (saved.length < 2) return <p className="empty">Save at least two strategies to compare them here.</p>;
  /* Tick or untick one strategy. */
  const toggle = (id) => setChosen(ids.includes(id) ? ids.filter((other) => other !== id) : [...ids, id]);

  return (
    <>
      <p>Choose two to {limit} saved strategies. All of them are tested on the dates below, whatever dates they were saved with.</p>
      <div className="picks" role="group" aria-label="Strategies to compare">
        {saved.map((item) => (
          <label key={item.id}>
            <input type="checkbox" checked={ids.includes(item.id)} disabled={!ids.includes(item.id) && ids.length >= limit}
              onChange={() => toggle(item.id)} /> {item.name}
          </label>
        ))}
      </div>
      <div className="toolbar">
        <Field label="From"><input type="date" value={dates.start} onChange={({ target }) => setDates({ ...dates, start: target.value })} /></Field>
        <Field label="To"><input type="date" value={dates.end} onChange={({ target }) => setDates({ ...dates, end: target.value })} /></Field>
        <button type="button" className="primary" disabled={job.running || ids.length < 2}
          onClick={() => job.start("compare", { ids, ...dates })}>Compare</button>
      </div>
      <JobStatus job={job} />
      {job.result && <div className={job.running ? "holding" : ""}><Comparison strategies={job.result.strategies} /></div>}
    </>
  );
}
