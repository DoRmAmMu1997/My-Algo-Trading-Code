import { Money, Text } from "../shared/values.jsx";

/* A refusal is news, not a state: it is shown for this long after it happened, then the
 * row goes back to just its mode badge. */
const REFUSAL_SHOWN_SECONDS = 10 * 60;

/* "10:05:00" as seconds after midnight, or null when it is not a time. */
function clockSeconds(value) {
  const match = /^(\d{2}):(\d{2}):(\d{2})$/.exec(value || "");
  return match && Number(match[1]) * 3600 + Number(match[2]) * 60 + Number(match[3]);
}

/* Whether a refused switch is still worth showing. Both times come from the runner's clock,
 * so a wrong clock on this computer does not matter. */
function refusalIsRecent(refusedAt, now) {
  const at = clockSeconds(refusedAt);
  const current = clockSeconds(now);
  if (at === null || current === null) return true;  /* Unknown: keep showing it. */
  return current >= at && current - at < REFUSAL_SHOWN_SECONDS;
}

/* The live/paper switch of one strategy (ADR-0021): what was asked for, and the button.
 * `onAsk` is only given when the runner switched the toggle on. */
function ToggleCell({ row, now, onAsk }) {
  const current = row.live_trading ? "LIVE" : "PAPER";
  const other = row.live_trading ? "PAPER" : "LIVE";
  const inWords = row.requested_mode === "LIVE" ? "Live" : "Paper";
  if (row.toggle_status === "PENDING") {
    return (
      <>
        {" "}<span className="flag warn" title="A switch waits until the strategy holds nothing">{inWords} once flat</span>
        {/* Withdraws the switch by asking for the mode the strategy is already in, which
            the runner settles without changing anything. */}
        {onAsk && " "}
        {onAsk && (
          <button type="button" className="live-toggle" title={`Withdraw the pending switch; stay ${current}`}
            onClick={() => onAsk({ strategy: row.strategy, target: current, cancel: true })}>Withdraw</button>
        )}
      </>
    );
  }
  return (
    <>
      {row.toggle_status === "REFUSED" && refusalIsRecent(row.toggle_at, now) && (
        <>{" "}<span className="flag bad" title={row.toggle_reason}>{inWords} refused</span></>
      )}
      {onAsk && " "}
      {onAsk && (
        <button type="button" className={other === "LIVE" ? "live-toggle to-live" : "live-toggle"}
          title={`Switch to ${other} from the next entry`}
          onClick={() => onAsk({ strategy: row.strategy, target: other, cancel: false })}>{other === "LIVE" ? "Go live" : "Go paper"}</button>
      )}
    </>
  );
}

/* One strategy's result as a bar from the middle, against the largest result of the day.
 * Decoration for the eye: the figure beside it says the same to a screen reader. */
function ShareBar({ total, largest }) {
  return (
    <td className="share" aria-hidden="true">
      <span>{total ? <i className={total > 0 ? "gain" : "loss"} style={{ width: `${100 * Math.abs(total) / largest}%` }} /> : null}</span>
    </td>
  );
}

/* Nothing traded, nothing held and no real money: such a row is written dimmer. A row that
 * could not be read is never idle, because its zeroes may be wrong. */
const isIdle = (row) => !row.trades && !row.open_positions && !row.live_trading && row.snapshot_valid !== false;

/* One row per strategy with its mode and result. `now` is the runner's time of day; `onAsk`
 * opens the switch dialog, or is null when switching is off. */
export function StrategyTable({ rows, now, onAsk }) {
  const largest = Math.max(...rows.map((row) => Math.abs(row.total || 0)), 1);
  return (
    <section className="pane narrow">
      <h2>Per strategy</h2>
      <div className="scroll">
        <table>
          <thead>
            <tr>
              <th>Strategy</th><th>Mode</th><th className="num">Trades</th>
              <th className="num">Realized</th><th className="num">Open</th><th className="num">Total</th>
              <th aria-hidden="true" />
            </tr>
          </thead>
          <tbody>
            {rows.map((row) => (
              <tr key={row.strategy} className={isIdle(row) ? "idle" : ""}>
                <td>
                  <Text value={row.strategy} />
                  {row.snapshot_valid === false && <>{" "}<span className="flag bad">READ FAILED</span></>}
                </td>
                <td>
                  <span className={row.live_trading ? "badge live" : "badge subtle"}><Text value={row.mode} /></span>
                  <ToggleCell row={row} now={now} onAsk={onAsk} />
                </td>
                <td className="num">{row.trades}</td>
                <td className="num"><Money value={row.realized} /></td>
                <td className="num"><Money value={row.open} /></td>
                <td className="num"><Money value={row.total} /></td>
                <ShareBar total={row.total} largest={largest} />
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {rows.length === 0 && <p className="empty">No strategies running.</p>}
    </section>
  );
}
