/* The overfitting check: nearby settings, and the two halves of the period. */
import { useState } from "react";
import { Choice, Field } from "../fields.jsx";
import { sameStrategy } from "../strategy_document.js";
import { Figure, Rupees, Thousands, dayText } from "./figures.jsx";
import { JobStatus } from "./job_status.jsx";

const listed = (values) => values.map((value) => value.toLocaleString("en-IN")).join(" / ");

/* The tint grows with the size of the result. The number is always written out too, so
 * the colour is never the only way to read a cell. */
function tint(net, largest) {
  if (net === null || !largest) return undefined;
  const strength = Math.round(12 + 43 * (Math.abs(net) / largest));
  return { background: `color-mix(in srgb, var(--${net >= 0 ? "pos" : "neg"}) ${strength}%, transparent)` };
}

function Grid({ result }) {
  const [rows, columns] = result.settings.length === 2
    ? result.settings : [{ label: "", values: [null] }, result.settings[0]];
  const largest = Math.max(...result.cells.map((cell) => Math.abs(cell.net ?? 0)));
  return (
    <div className="scroll">
      <table className="grid">
        <caption>Net profit in thousands of rupees. Your setting is outlined.</caption>
        <thead>
          <tr><td /><th colSpan={columns.values.length} scope="colgroup">{columns.label}</th></tr>
          <tr>
            <th scope="col">{rows.label}</th>
            {columns.values.map((value) => <th key={value} scope="col" className="num">{value.toLocaleString("en-IN")}</th>)}
          </tr>
        </thead>
        <tbody>
          {rows.values.map((rowValue, row) => (
            <tr key={rowValue}>
              <th scope="row" className="num">{rowValue === null ? "" : rowValue.toLocaleString("en-IN")}</th>
              {columns.values.map((value, column) => {
                const at = row * columns.values.length + column;
                const cell = result.cells[at];
                return (
                  <td key={value} className={at === result.current ? "num yours" : "num"} style={tint(cell.net, largest)}
                    title={cell.error || `${cell.trades} trades, profit factor ${cell.profit_factor ?? "—"}`}>
                    {cell.error ? <span className="dash">not allowed</span> : <Thousands value={cell.net} />}
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function Halves({ result }) {
  const mine = result.cells[result.current];
  const best = result.best_first_half;
  const same = best && listed(best.values) === listed(mine.values);
  const rows = [
    ["Net profit", (half) => <Rupees value={half.net} signed />], ["Trades", (half) => half.trades.toLocaleString("en-IN")],
    ["Win rate", (half) => <Figure value={half.win_rate} digits={1} suffix="%" />],
    ["Profit factor", (half) => <Figure value={half.profit_factor} />], ["Max drawdown", (half) => <Rupees value={half.max_drawdown} />],
    ["Index points", (half) => <Figure value={half.points} digits={0} signed />],
  ];
  return (
    <>
      <h3>Your setting in each half</h3>
      <div className="scroll">
        <table className="halves">
          <thead>
            <tr><th /><th className="num">Before {dayText(result.split)}</th><th className="num">From {dayText(result.split)}</th></tr>
          </thead>
          <tbody>
            {rows.map(([name, show]) => (
              <tr key={name}><td>{name}</td><td className="num">{show(mine.first)}</td><td className="num">{show(mine.second)}</td></tr>
            ))}
          </tbody>
        </table>
      </div>
      {best && best.rank_second !== null && result.tried > 1 && (
        <p>
          The best setting of the first half was {listed(best.values)}{same ? ", which is yours" : ""} (<Rupees value={best.net_first} signed />).
          In the second half it came {best.rank_second} of {result.tried} (<Rupees value={best.net_second} signed />).
        </p>
      )}
    </>
  );
}

/* `settings` are the numbers of the strategy that can be varied, from the server. */
export function CheckTab({ job, document, settings }) {
  const [picked, setPicked] = useState({ first: null, second: null });
  /* A setting that no longer exists (EMA 10 became EMA 12) falls back to the default. */
  const known = (key) => settings.some((item) => item.key === key);
  const first = known(picked.first) ? picked.first : settings[0]?.key;
  const secondDefault = settings.find((item) => item.key !== first)?.key ?? "";
  const second = picked.second === "" || (known(picked.second) && picked.second !== first) ? picked.second : secondDefault;
  const names = settings.map((item) => [item.key, item.label]);
  const { result } = job;

  return (
    <>
      <p>
        A strategy that works at only one exact setting has probably just matched the past. This runs yours again with
        nearby settings, and compares the first half of the period with the second.
      </p>
      <div className="toolbar">
        <Field label="Vary"><Choice value={first} options={names} onChange={(key) => setPicked({ first: key, second })} /></Field>
        <Field label="and">
          <Choice value={second} options={[["", "nothing else"], ...names.filter(([key]) => key !== first)]}
            onChange={(key) => setPicked({ first, second: key })} />
        </Field>
        <button type="button" className="primary" disabled={job.running || !settings.length}
          onClick={() => job.start("check", { strategy: document, settings: second ? [first, second] : [first] })}>Run the check</button>
      </div>
      <JobStatus job={job} />
      {result && (
        <div className={job.running ? "holding" : ""}>
          {!sameStrategy(job.resultFor.strategy, document) && (
            <p className="changed">You have changed the strategy since this check. Run it again to update it.</p>
          )}
          <p className="finding">
            {result.profitable} of {result.tried} nearby settings made money. Yours came {result.rank} of {result.tried}.
          </p>
          <Grid result={result} />
          <Halves result={result} />
        </div>
      )}
    </>
  );
}
