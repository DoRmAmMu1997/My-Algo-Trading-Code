/* Every trade as a table that can be sorted, a page at a time. A click shows the trade on a
 * chart. */
import { useMemo, useState } from "react";
import { Text, plural } from "../../shared/values.jsx";
import { Figure, Rupees } from "./figures.jsx";
import { TradeView } from "./trade_view.jsx";

const PAGE = 100;
const HEADINGS = [
  ["n", "Trade"], ["side", "Side"], ["lots", "Lots"], ["entry_time", "Entry"], ["exit_time", "Exit"], ["entry_price", "Index in"],
  ["exit_price", "Index out"], ["points", "Points"], ["option", "Option"], ["entry_premium", "Paid in"], ["exit_premium", "Paid out"],
  ["reason", "Closed by"], ["costs", "Costs"], ["net", "Net"],
];
const TEXT_COLUMNS = new Set(["side", "entry_time", "exit_time", "option", "reason"]);
const OPTION_COLUMNS = new Set(["option", "entry_premium", "exit_premium"]);

/* Empty values go last whichever way the list is sorted. */
function compare(first, second, column, direction) {
  const [a, b] = [first[column], second[column]];
  if (a === null || b === null) return (a === null) - (b === null);
  return (a < b ? -1 : a > b ? 1 : 0) * direction;
}

/* What one column shows for one trade. A price that was missing, old or estimated is marked
 * beside the result it affects. */
function cell(trade, column) {
  if (column === "net") {
    return trade.mark === "unpriced" ? <span className="flag warn" title="No option price was recorded">NO PRICE</span> : (
      <>
        {trade.mark && <span className="flag warn" title={trade.mark === "estimated"
          ? "The strike had left the recorded range, so the exit price is an estimate"
          : "An option price came from an earlier minute"}>{trade.mark.toUpperCase()}</span>}
        <Rupees value={trade.net} signed />
      </>
    );
  }
  if (column === "points") return <Figure value={trade.points} signed />;
  if (column === "costs") return <Rupees value={trade.costs} />;
  return TEXT_COLUMNS.has(column) || column === "lots" ? <Text value={trade[column]} /> : <Figure value={trade[column]} />;
}

/* `runId` names the run on the server, which draws the chart of a single trade. */
export function TradesTab({ report, runId }) {
  const [order, setOrder] = useState({ column: "n", direction: 1 });
  const [page, setPage] = useState(0);
  const [open, setOpen] = useState(null);
  const trades = useMemo(() => {
    const { columns, rows } = report.trades;
    return rows.map((row) => Object.fromEntries(columns.map((column, index) => [column, row[index]])));
  }, [report]);
  const sorted = useMemo(
    () => [...trades].sort((a, b) => compare(a, b, order.column, order.direction)), [trades, order],
  );
  const headings = HEADINGS.filter(([column]) => report.unit === "option" || !OPTION_COLUMNS.has(column));
  const pages = Math.max(1, Math.ceil(sorted.length / PAGE));
  const shown = sorted.slice(page * PAGE, (page + 1) * PAGE);

  /* Sort by a column, or turn the order around when it is that column already. */
  function sortBy(column) {
    setOrder({ column, direction: order.column === column ? -order.direction : 1 });
    setPage(0);
  }

  return (
    <>
      {open && <TradeView runId={runId} trade={open} onClose={() => setOpen(null)} />}
      <p className="menu-note">Click a trade to see it on the chart. Click a heading to sort.</p>
      <div className="scroll trades">
        <table>
          <thead>
            <tr>
              {headings.map(([column, title]) => (
                <th key={column} className={TEXT_COLUMNS.has(column) ? "" : "num"}
                  aria-sort={order.column === column ? (order.direction > 0 ? "ascending" : "descending") : "none"}>
                  <button type="button" onClick={() => sortBy(column)}>
                    {title}{order.column === column && (order.direction > 0 ? " ▲" : " ▼")}
                  </button>
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {shown.map((trade) => (
              <tr key={trade.n} className={open?.n === trade.n ? "chosen" : ""} onClick={() => setOpen(trade)}>
                {headings.map(([column]) => (
                  <td key={column} className={TEXT_COLUMNS.has(column) ? "" : "num"}>
                    {column === "n" ? <button type="button" aria-label={`Show trade ${trade.n}`}>{trade.n}</button> : cell(trade, column)}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {pages > 1 && (
        <div className="pager">
          <button type="button" disabled={page === 0} onClick={() => setPage(page - 1)}>Earlier page</button>
          <span>Page {page + 1} of {pages}, {plural(sorted.length, "trade")}</span>
          <button type="button" disabled={page + 1 === pages} onClick={() => setPage(page + 1)}>Next page</button>
        </div>
      )}
    </>
  );
}
