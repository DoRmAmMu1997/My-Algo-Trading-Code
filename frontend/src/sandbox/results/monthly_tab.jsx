import { Thousands } from "./figures.jsx";

const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

export function MonthlyTab({ report }) {
  return (
    <>
      <p className="menu-note">
        Net profit in thousands of rupees, booked in the month a trade closed. A dash is a month without a closed trade.
      </p>
      <div className="scroll">
        <table className="months">
          <thead>
            <tr>
              <th>Year</th>{MONTHS.map((month) => <th key={month} className="num">{month}</th>)}
              <th className="num">Total</th><th className="num" title="Deepest fall within the year">Drawdown</th>
            </tr>
          </thead>
          <tbody>
            {report.monthly.map((row) => (
              <tr key={row.year}>
                <td>{row.year}</td>
                {row.months.map((value, index) => <td key={MONTHS[index]} className="num"><Thousands value={value} /></td>)}
                <td className="num total-cell"><Thousands value={row.total} /></td>
                <td className="num"><Thousands value={row.max_drawdown ? -row.max_drawdown : 0} /></td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </>
  );
}
