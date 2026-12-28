/* The open trades, with their newest prices and running profit. */
import { Fragment } from "react";
import { Dash, Money, Price, Text } from "../shared/values.jsx";

/* The colour of a warning: red for "real money" and for "nobody knows what is held". */
function flagClass(flag) {
  if (flag === "LIVE") return "flag live";
  if (flag === "INDETERMINATE" || flag.startsWith("EXIT FAILED")) return "flag bad";
  return flag === "STALE MARK" ? "flag warn" : "flag";
}

/* One trade: a row for the trade, and one per leg when it has more than one. */
function TradeRows({ trade }) {
  const legs = trade.legs || [];
  const main = legs[0] || {};
  return (
    <>
      <tr>
        <td><Text value={trade.strategy} /></td>
        <td className="muted"><Text value={trade.slot} /></td>
        <td><Text value={trade.direction} /></td>
        <td className="mono"><Text value={main.symbol} /></td>
        <td><Text value={main.side} /></td>
        <td className="num">{trade.quantity || <Dash />}</td>
        <td className="mono"><Text value={trade.entry_time} /></td>
        <td className="num"><Price value={main.entry_price} /></td>
        <td className="num"><Price value={main.ltp} /></td>
        <td className="num"><Money value={trade.unrealized_pnl} /></td>
        <td>{(trade.flags || []).map((flag) => <span key={flag} className={flagClass(flag)}>{flag}</span>)}</td>
      </tr>
      {/* With more than one leg, each gets its own row, so the offsetting one is never
          hidden. */}
      {legs.length > 1 && legs.map((leg, index) => (
        <tr key={index} className="leg-row">
          <td colSpan="3"><Text value={leg.label} /></td>
          <td className="mono"><Text value={leg.symbol} /></td>
          <td><Text value={leg.side} /></td>
          <td className="num">{leg.quantity || <Dash />}</td>
          <td />
          <td className="num"><Price value={leg.entry_price} /></td>
          <td className="num"><Price value={leg.ltp} /></td>
          <td colSpan="2">{leg.stale_mark && <span className="flag warn">STALE</span>}</td>
        </tr>
      ))}
    </>
  );
}

/* `phase` is the runner's word for the time of day, so that an empty table can say why it
 * is empty. */
export function OpenTradesTable({ trades, phase }) {
  return (
    <section className="pane wide">
      <h2>Open trades <span className="count">{trades.length}</span></h2>
      <div className="scroll">
        <table>
          <thead>
            <tr>
              <th>Strategy</th><th>Slot</th><th>Dir</th><th>Symbol</th><th>Side</th>
              <th className="num">Qty</th><th>Entry</th><th className="num">Entry px</th>
              <th className="num">LTP</th><th className="num">Unrealised</th><th>Flags</th>
            </tr>
          </thead>
          <tbody>
            {trades.map((trade, index) => (
              <Fragment key={`${trade.strategy}/${trade.slot}/${index}`}><TradeRows trade={trade} /></Fragment>
            ))}
          </tbody>
        </table>
      </div>
      {trades.length === 0 && (
        <p className="empty">{phase === "PRE_OPEN" ? "Market has not opened yet." : "No open positions."}</p>
      )}
    </section>
  );
}
