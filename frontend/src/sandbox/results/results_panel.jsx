import { useState } from "react";
import { sameStrategy } from "../strategy_document.js";
import { useJob } from "../use_job.js";
import { CheckTab } from "./check_tab.jsx";
import { CompareTab } from "./compare_tab.jsx";
import { CostsTab } from "./costs_tab.jsx";
import { Figure, Rupees, dayText, plural } from "./figures.jsx";
import { JobStatus } from "./job_status.jsx";
import { MonthlyTab } from "./monthly_tab.jsx";
import { OverviewTab } from "./overview_tab.jsx";
import { TradesTab } from "./trades_tab.jsx";

const TABS = [
  ["overview", "Overview"], ["monthly", "Monthly"], ["trades", "Trades"], ["costs", "Costs"], ["check", "Overfitting check"],
  ["compare", "Compare"],
];

function Headline({ report }) {
  const head = report.headline;
  const spell = head.drawdown_spell;
  const items = [
    ["Net profit", <Rupees key="v" value={head.net} signed />, <><Figure value={head.return_pct} digits={1} suffix="%" /> of capital</>],
    ["Max drawdown", <Rupees key="v" value={head.max_drawdown} />, spell ? `below its best for ${plural(spell.days, "day")}` : ""],
    ["Profit factor", <Figure key="v" value={head.profit_factor} />, "won ÷ lost"],
    ["Win rate", <Figure key="v" value={head.win_rate} digits={0} suffix="%" />, <><Rupees value={head.avg_win} /> win, <Rupees value={head.avg_loss} /> loss</>],
    ["Trades", head.trades.toLocaleString("en-IN"), plural(head.months, "month")],
    ["Index points", <Figure key="v" value={head.points} digits={0} signed />, "before costs"],
  ];
  return (
    <div className="headline">
      {items.map(([name, value, note]) => (
        <div key={name} className="total"><span className="label">{name}</span><span className="value">{value}</span><span className="muted">{note}</span></div>
      ))}
    </div>
  );
}

function RunResult({ job, document }) {
  const report = job.result;
  const changed = !sameStrategy(job.resultFor.strategy, document);
  return (
    <div className={job.running ? "holding" : ""}>
      <p className="muted">
        {report.name}, {dayText(report.period.first)} to {dayText(report.period.last)}
        {changed && <strong className="changed"> You have changed the strategy since. Run it again to update these figures.</strong>}
      </p>
      <Headline report={report} />
      {report.notes.length > 0 && <ul className="run-notes">{report.notes.map((note) => <li key={note}>{note}</li>)}</ul>}
    </div>
  );
}

/* Everything right of the builder. `description` is the server's reading of the strategy
 * on screen: its rules in words, what the check can vary, or why it cannot be tested. */
export function ResultsPanel({ document, description, run, saved, catalogue }) {
  const [tab, setTab] = useState("overview");
  /* Kept here so their results survive a visit to another tab. */
  const check = useJob();
  const compare = useJob();
  const report = run.result;
  const needsReport = !["check", "compare"].includes(tab);

  return (
    <div className="results">
      <section className="pane">
        <h2>What will be tested</h2>
        {description.error
          ? <p className="problem" role="alert">{description.error}</p>
          : <ul className="rules-in-words">{description.rules.map((line) => <li key={line}>{line}</li>)}</ul>}
      </section>

      <section className="pane">
        <JobStatus job={run} />
        {report && <RunResult job={run} document={document} />}
        <div className="tabs" role="tablist" aria-label="Results">
          {TABS.map(([id, title]) => (
            <button key={id} type="button" role="tab" id={`tab-${id}`} aria-selected={tab === id} aria-controls="tab-panel"
              className={tab === id ? "active" : ""} onClick={() => setTab(id)}>{title}</button>
          ))}
        </div>
        <div role="tabpanel" id="tab-panel" aria-labelledby={`tab-${tab}`} className={needsReport && run.running && report ? "holding" : ""}>
          {needsReport && !report && <p className="empty">Press “Run backtest” to see how this strategy would have done.</p>}
          {tab === "overview" && report && <OverviewTab key={run.resultId} report={report} />}
          {tab === "monthly" && report && <MonthlyTab report={report} />}
          {tab === "trades" && report && <TradesTab key={run.resultId} report={report} runId={run.resultId} />}
          {tab === "costs" && report && <CostsTab report={report} />}
          {tab === "check" && <CheckTab job={check} document={document} settings={description.settings} />}
          {tab === "compare" && <CompareTab job={compare} saved={saved} limit={catalogue.limits.compared} />}
        </div>
      </section>
    </div>
  );
}
