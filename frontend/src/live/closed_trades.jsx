/* Today's finished trades, grouped by strategy. Each group folds open to show its trades. */
import { Dash, Money, Price, Text, plural } from "../shared/values.jsx";

/* One finished trade. A price or time nobody recorded is a dash. */
function TradeRow({ trade }) {
  return (
    <tr>
      <td className="digits"><Text value={trade.entry_time} /></td>
      <td className="digits"><Text value={trade.exit_time} /></td>
      <td><Text value={trade.direction} /></td>
      <td className="digits"><Text value={(trade.symbols || []).join(" + ")} /></td>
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
          Session state is off (SESSION_STATE_ENABLED), so this list starts empty after a restart.
        </p>
      )}
      {/* The browser remembers which groups are open. The key keeps each group the same
          element between polls, so an open one stays open. */}
      {groups.map((group) => (
        <details key={group.strategy}>
          <summary>
            <span className="name"><Text value={group.strategy} /></span>
            <span className="muted">{plural(group.trades, "trade")}</span>
            <span className="digits"><Money value={group.realized} /></span>
          </summary>
          <div className="scroll">
            <table>
              <thead>
                <tr>
                  <th>Opened</th><th>Closed</th><th>Direction</th><th>Contract</th><th className="num">Quantity</th>
                  <th className="num">Entry price</th><th className="num">Exit price</th><th className="num">P&amp;L</th>
                  <th>Closed by</th><th>Mode</th>
                  <th title="How the exit was matched with its entry, when that was not certain">Matched by</th>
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
