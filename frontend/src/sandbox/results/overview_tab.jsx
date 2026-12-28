/* The first tab: the account over time, more figures, and the result by year, direction and
 * way of closing. */
import { useMemo, useState } from "react";
import { Switch } from "../../shared/switch.jsx";
import { LINE_COLORS } from "../../shared/chart_theme.js";
import { Dash, plural } from "../../shared/values.jsx";
import { Figure, Rupees, dayText } from "./figures.jsx";
import { LineChart } from "./line_chart.jsx";

/* Whole rupees and whole points, as text for the chart's axis. */
const rupeeText = (value) => `${value < 0 ? "−" : ""}₹${Math.abs(Math.round(value)).toLocaleString("en-IN")}`;
const pointText = (value) => Math.round(value).toLocaleString("en-IN");
const DRAWDOWN = "#eb6263";

/* Net profit with the fall from its best below it, or the index points alone. Without a
 * priced trade there are only points. */
function AccountChart({ curve, priced }) {
  const [unit, setUnit] = useState(priced ? "rupees" : "points");
  const lines = useMemo(() => {
    const points = (name) => curve.map((row) => ({ time: row.time, value: row[name] }));
    if (unit === "points") return [{ label: "index points, before costs", color: LINE_COLORS[2], points: points("points") }];
    return [
      { label: "net profit", color: LINE_COLORS[0], points: points("net") },
      { label: "below the best so far", color: DRAWDOWN, points: points("drawdown"), pane: 1, area: true },
    ];
  }, [curve, unit]);
  return (
    <>
      {priced && (
        <Switch label="Chart unit" value={unit} onChange={setUnit}
          options={[{ value: "rupees", label: "Rupees" }, { value: "points", label: "Index points" }]} />
      )}
      <LineChart lines={lines} height={340} format={unit === "points" ? pointText : rupeeText}
        label={unit === "points" ? "Index points added up over time" : "Net profit and drawdown over time"} />
    </>
  );
}

/* The same five figures for each group of trades. */
function GroupTable({ title, rows }) {
  return (
    <div className="scroll">
      <table>
        <thead>
          <tr>
            <th>{title}</th><th className="num">Trades</th><th className="num">Net</th><th className="num">Win rate</th>
            <th className="num">Profit factor</th><th className="num">Index points</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((row) => (
            <tr key={row.label}>
              <td>{row.label}</td>
              <td className="num">{row.trades.toLocaleString("en-IN")}</td>
              <td className="num"><Rupees value={row.net} signed /></td>
              <td className="num"><Figure value={row.win_rate} digits={1} suffix="%" /></td>
              <td className="num"><Figure value={row.profit_factor} /></td>
              <td className="num"><Figure value={row.points} digits={0} signed /></td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

/* A holding time in the unit a person would use. */
function held(minutes) {
  if (minutes === null) return <Dash />;
  if (minutes < 120) return plural(minutes, "minute");
  /* A trading day has 375 minutes. */
  return minutes < 375 ? `${(minutes / 60).toFixed(1)} hours` : `${(minutes / 375).toFixed(1)} trading days`;
}

/* Everything that did not fit at the top of the page. */
function MoreFigures({ head }) {
  const spell = head.drawdown_spell;
  const rows = [
    ["Average trade", <Rupees key="v" value={head.avg_trade} signed />],
    ["Average win", <Rupees key="v" value={head.avg_win} signed />],
    ["Average loss", <Rupees key="v" value={head.avg_loss} signed />],
    ["Best trade", <Rupees key="v" value={head.best_trade} signed />],
    ["Worst trade", <Rupees key="v" value={head.worst_trade} signed />],
    ["Average month", <Rupees key="v" value={head.avg_month} signed />],
    ["Losing months", `${head.losing_months} of ${head.months}`],
    ["Wins in a row", head.win_streak],
    ["Losses in a row", head.loss_streak],
    ["Net / worst drawdown", <Figure key="v" value={head.net_per_drawdown} />],
    ["Sharpe ratio", <Figure key="v" value={head.sharpe} />],
    ["Average time held", held(head.avg_minutes)],
    ["Longest time below the best", spell
      ? `${plural(spell.days, "day")}, ${dayText(spell.from)} to ${spell.recovered ? dayText(spell.to) : "the end (not recovered)"}` : <Dash key="v" />],
    ...(head.most_lots > 1 ? [["Most lots", head.most_lots]] : []),
  ];
  return (
    <dl className="figures">
      {rows.map(([name, value]) => <div key={name}><dt>{name}</dt><dd>{value}</dd></div>)}
    </dl>
  );
}

/* Put together from the server's report. Nothing is calculated here. */
export function OverviewTab({ report }) {
  return (
    <>
      <AccountChart curve={report.curve} priced={report.headline.priced > 0} />
      <MoreFigures head={report.headline} />
      <div className="group-tables">
        <GroupTable title="Year" rows={report.groups.year} />
        <GroupTable title="Direction" rows={report.groups.side} />
        <GroupTable title="Closed by" rows={report.groups.reason} />
      </div>
    </>
  );
}
