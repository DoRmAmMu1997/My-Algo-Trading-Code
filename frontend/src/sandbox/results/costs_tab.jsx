import { Rupees } from "./figures.jsx";

/* From profit before costs to what is left. */
export function CostsTab({ report }) {
  const { charges, unit, headline } = report;
  /* An amount per priced trade, or null when there was none. */
  const each = (value) => (headline.priced ? value / headline.priced : null);
  const rows = [
    ["Profit before costs", charges.gross, true], ["Slippage", -charges.slippage], ["Brokerage", -charges.brokerage],
    ["Exchange charges and taxes", -charges.taxes], ["Net profit", charges.net, true],
  ];
  const costs = charges.slippage + charges.brokerage + charges.taxes;
  return (
    <>
      <p>
        Costs took <Rupees value={costs} /> in all, or <Rupees value={each(costs)} /> per trade. Before them, the average
        trade made <Rupees value={each(charges.gross)} signed />.
      </p>
      <div className="scroll">
        <table className="costs">
          <thead><tr><th /><th className="num">All trades</th><th className="num">Per trade</th></tr></thead>
          <tbody>
            {rows.map(([name, value, strong]) => (
              <tr key={name} className={strong ? "strong" : ""}>
                <td>{name}</td>
                <td className="num"><Rupees value={value} signed /></td>
                <td className="num"><Rupees value={each(value)} signed /></td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {unit === "index" && (
        <p className="menu-note">
          An index trade is counted as if a future moved exactly like the index. Futures taxes and rollover are not included.
        </p>
      )}
    </>
  );
}
