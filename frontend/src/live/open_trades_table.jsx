/* The open trades, with their newest prices and running profit. */
import { Fragment } from "react";
import { Dash, Money, Price, Text } from "../shared/values.jsx";
import { Flags } from "./flags.jsx";

/* One trade: a row for the trade, and one per leg when it has more than one. */
function TradeRows({ trade }) {
  const legs = trade.legs || [];
  const main = legs[0] || {};
  /* With several legs this row sums the trade up and the rows below hold the prices. The
     first leg's own price up here would read like the whole trade's. */
  const several = legs.length > 1;
  return (
    <>
      <tr>
        <td><Text value={trade.strategy} /></td>
        <td className="muted"><Text value={trade.slot} /></td>
        <td><Text value={trade.direction} /></td>
        <td>{several ? `${legs.length} legs` : <Text value={main.symbol} />}</td>
        <td>{several ? "" : <Text value={main.side} />}</td>
        <td className="num">{trade.quantity || <Dash />}</td>
        <td><Text value={trade.entry_time} /></td>
        <td className="num">{several ? "" : <Price value={main.entry_price} />}</td>
        <td className="num">{several ? "" : <Price value={main.ltp} />}</td>
        <td className="num"><Money value={trade.unrealized_pnl} /></td>
        <td><Flags flags={trade.flags} /></td>
      </tr>
      {/* Each leg gets its own row, so the offsetting one is never hidden. */}
      {several && legs.map((leg, index) => (
        <tr key={index} className="leg-row">
          <td colSpan="3"><Text value={leg.label} /></td>
          <td><Text value={leg.symbol} /></td>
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
    <section className="pane wide" id="open-trades">
      <h2>Open trades <span className="count">{trades.length}</span></h2>
      <div className="scroll">
        <table>
          <thead>
            <tr>
              <th>Strategy</th><th>Slot</th><th>Direction</th><th>Contract</th><th>Side</th>
              <th className="num">Quantity</th><th>Opened</th><th className="num">Entry price</th>
              <th className="num">Last price</th><th className="num">Open P&amp;L</th><th>To check</th>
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
