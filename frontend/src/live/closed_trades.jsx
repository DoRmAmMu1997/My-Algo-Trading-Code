/* Today's finished trades, grouped by strategy. Each group folds open to show its trades. */
import { Dash, Money, Price, Text } from "../shared/values.jsx";

/* One finished trade. A price or time nobody recorded is a dash. */
function TradeRow({ trade }) {
  return (
    <tr>
      <td className="mono"><Text value={trade.entry_time} /></td>
      <td className="mono"><Text value={trade.exit_time} /></td>
      <td><Text value={trade.direction} /></td>
      <td className="mono"><Text value={(trade.symbols || []).join(" + ")} /></td>
      <td className="num">{trade.quantity || <Dash />}</td>
      <td className="num"><Price value={trade.entry_price} /></td>
      <td className="num"><Price value={trade.exit_price} /></td>
      <td className="num"><Money value={trade.pnl} /></td>
      <td><Text value={trade.reason} /></td>
      <td className="muted"><Text value={trade.mode} /></td>
      {/* Which entry an exit belongs to is sometimes a judgement, and then says so. */}
      <td>{trade.pair_confidence !== "EXACT" && (
        <span className="flag warn"><Text value={trade.pair_confidence} /></span>
      )}</td>
    </tr>
  );
}

/* `survivesRestart` is false when the runner keeps no session file, and then the list says
 * so. */
export function ClosedTrades({ groups, survivesRestart }) {
  const total = groups.reduce((sum, group) => sum + group.trades, 0);
  return (
    <section className="pane">
      <h2>Closed trades today <span className="count">{total}</span></h2>
      {!survivesRestart && (
        <p className="note">
          Session state is off, so this list covers the current process only and is lost on restart.
        </p>
      )}
      {/* The browser remembers which groups are open. The key keeps each group the same
          element between polls, so an open one stays open. */}
      {groups.map((group) => (
        <details key={group.strategy}>
          <summary>
            <span className="name"><Text value={group.strategy} /></span>
            <span className="muted">{`${group.trades} trade(s)`}</span>
            <span className="mono"><Money value={group.realized} /></span>
          </summary>
          <div className="scroll">
            <table>
              <thead>
                <tr>
                  <th>Entry</th><th>Exit</th><th>Dir</th><th>Symbol</th><th className="num">Qty</th>
                  <th className="num">Entry px</th><th className="num">Exit px</th><th className="num">P&amp;L</th>
                  <th>Reason</th><th>Mode</th><th>Pairing</th>
                </tr>
              </thead>
              <tbody>{group.rows.map((trade, index) => <TradeRow key={index} trade={trade} />)}</tbody>
            </table>
          </div>
        </details>
      ))}
      {total === 0 && <p className="empty">No trades closed yet today.</p>}
    </section>
  );
}
