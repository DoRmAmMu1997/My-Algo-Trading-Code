/* The right side of the Sandbox page: what is being tested, the result, and one tab per way
 * of looking at it. */
import { useState } from "react";
import { plural } from "../../shared/values.jsx";
import { sameStrategy } from "../strategy_document.js";
import { useJob } from "../use_job.js";
import { CheckTab } from "./check_tab.jsx";
import { CompareTab } from "./compare_tab.jsx";
import { ContractNote } from "./contract_note.jsx";
import { CostsTab } from "./costs_tab.jsx";
import { Figure, Rupees, dayText } from "./figures.jsx";
import { JobStatus } from "./job_status.jsx";
import { MonthlyTab } from "./monthly_tab.jsx";
import { OverviewTab } from "./overview_tab.jsx";
import { TradesTab } from "./trades_tab.jsx";

const TABS = [
  ["overview", "Overview"], ["monthly", "Monthly"], ["trades", "Trades"], ["costs", "Costs"], ["check", "Overfitting check"],
  ["compare", "Compare"],
];

/* The figures that say how the result came about. Drawdown is first: a profit nobody could
 * have sat through is not one. */
function Vitals({ head }) {
  const spell = head.drawdown_spell;
  const items = [
    ["Max drawdown", <Rupees key="v" value={head.max_drawdown} />, spell ? `below its best for ${plural(spell.days, "day")}` : ""],
    ["Return", <Figure key="v" value={head.return_pct} digits={1} suffix="%" signed />, "on capital"],
    ["Profit factor", <Figure key="v" value={head.profit_factor} />, "won ÷ lost"],
    ["Win rate", <Figure key="v" value={head.win_rate} digits={0} suffix="%" />, <><Rupees value={head.avg_win} /> win, <Rupees value={head.avg_loss} /> loss</>],
    ["Trades", head.trades.toLocaleString("en-IN"), plural(head.months, "month")],
    ["Index points", <Figure key="v" value={head.points} digits={0} signed />, "before costs"],
  ];
  return (
    <div className="vitals">
      {items.map(([name, value, note]) => (
        <div key={name} className="total"><span className="label">{name}</span><span className="value">{value}</span><span className="muted">{note}</span></div>
      ))}
    </div>
  );
}

/* The head of the last result. It is dimmed while the next one is being worked out, and
 * says so when the strategy has changed since. */
function RunResult({ job, document }) {
  const report = job.result;
  const changed = !sameStrategy(job.resultFor.strategy, document);
  return (
    <div className={job.running ? "holding" : ""}>
      <h2>{report.name}, {dayText(report.period.first)} to {dayText(report.period.last)}</h2>
      {changed && <p className="changed">You have changed the strategy since. Run it again to update these figures.</p>}
      {/* Without a single priced trade there are no rupees to add up, only index points. */}
      {report.headline.priced > 0 && <ContractNote charges={report.charges} />}
      <Vitals head={report.headline} />
      {report.notes.length > 0 && <ul className="run-notes">{report.notes.map((note) => <li key={note}>{note}</li>)}</ul>}
    </div>
  );
}

/* The strategy in plain English, so it is clear what is being tested. It folds away once
 * there is a result to read, and then shows its beginning; a click opens it again. */
function InWords({ rules, folded }) {
  /* What the user chose, or null to follow `folded`. */
  const [chosen, setChosen] = useState(null);
  const open = chosen ?? !folded;
  return (
    <details className="in-words" open={open}>
      <summary onClick={(event) => { event.preventDefault(); setChosen(!open); }}>
        <h2>What is being tested</h2>
        {!open && <span className="muted">{rules.join(" ")}</span>}
      </summary>
      <ul className="rules-in-words">{rules.map((line) => <li key={line}>{line}</li>)}</ul>
    </details>
  );
}

/* Before the first run there is nothing to show, so this says how to get something. */
function NothingYet({ starters, onStarter }) {
  return (
    <div className="nothing-yet">
      <p>Press “Run backtest” to see how this strategy would have done.</p>
      <p>Or start from one of these:</p>
      <div className="shortcuts">
        {starters.map((starter, index) => (
          <button key={starter.name} type="button" onClick={() => onStarter(index)}>{starter.name}</button>
        ))}
      </div>
    </div>
  );
}

/* A tab bar is one stop for the Tab key, and the arrow keys move inside it. */
function TabBar({ tab, onTab }) {
  /* Arrow keys go to the neighbouring tab, around the ends as well. Home and End go to the
   * first and the last. */
  function move(event) {
    const at = TABS.findIndex(([id]) => id === tab);
    const to = { ArrowRight: at + 1, ArrowLeft: at - 1, Home: 0, End: TABS.length - 1 }[event.key];
    if (to === undefined) return;
    event.preventDefault();
    const [id] = TABS[(to + TABS.length) % TABS.length];
    onTab(id);
    document.getElementById(`tab-${id}`).focus();
  }
  return (
    <div className="tabs" role="tablist" aria-label="Results" onKeyDown={move}>
      {TABS.map(([id, title]) => (
        <button key={id} type="button" role="tab" id={`tab-${id}`} aria-selected={tab === id} aria-controls="tab-panel"
          tabIndex={tab === id ? 0 : -1} className={tab === id ? "active" : ""} onClick={() => onTab(id)}>{title}</button>
      ))}
    </div>
  );
}

/* Everything right of the builder. `description` is the server's reading of the strategy
 * on screen: its rules in words, what the check can vary, or why it cannot be tested. */
export function ResultsPanel({ document: strategy, description, run, saved, catalogue, onStarter }) {
  const [tab, setTab] = useState("overview");
  /* Kept here so their results survive a visit to another tab. */
  const check = useJob();
  const compare = useJob();
  const report = run.result;
  const needsReport = !["check", "compare"].includes(tab);

  return (
    <div className="results">
      <section className="pane">
        {description.error
          ? <p className="problem" role="alert">{description.error}</p>
          : <InWords rules={description.rules} folded={Boolean(report)} />}
      </section>

      <section className="pane">
        <JobStatus job={run} />
        {report && <RunResult job={run} document={strategy} />}
        <TabBar tab={tab} onTab={setTab} />
        <div role="tabpanel" id="tab-panel" aria-labelledby={`tab-${tab}`} className={needsReport && run.running && report ? "holding" : ""}>
          {needsReport && !report && !run.running && <NothingYet starters={catalogue.examples} onStarter={onStarter} />}
          {tab === "overview" && report && <OverviewTab key={run.resultId} report={report} />}
          {tab === "monthly" && report && <MonthlyTab report={report} />}
          {tab === "trades" && report && <TradesTab key={run.resultId} report={report} runId={run.resultId} />}
          {tab === "costs" && report && <CostsTab report={report} />}
          {tab === "check" && <CheckTab job={check} document={strategy} settings={description.settings} />}
          {tab === "compare" && <CompareTab job={compare} saved={saved} limit={catalogue.limits.compared} />}
        </div>
      </section>
    </div>
  );
}
