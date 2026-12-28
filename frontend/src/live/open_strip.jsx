/* Every open trade in one line of the header.
 *
 * The chart fills the window, so the table of open trades starts below it. Without this
 * line, "what am I holding?" would need a scroll. Each entry jumps to that table. */
import { Money, Text } from "../shared/values.jsx";
import { Flags } from "./flags.jsx";

/* One trade: strategy, contract, running profit and warnings. A profit nobody could work
 * out is a dash, with the reason beside it. */
function StripTrade({ trade }) {
  const legs = trade.legs || [];
  return (
    <a href="#open-trades">
      {/* Every name ends in "Strategy"; here that word would only take room. */}
      <Text value={(trade.strategy || "").replace(/ Strategy$/, "")} />
      <span className="muted">{legs.length > 1 ? `${legs.length} legs` : <Text value={legs[0]?.symbol} />}</span>
      <Money value={trade.unrealized_pnl} />
      <Flags flags={trade.flags} />
    </a>
  );
}

/* `trades` is null until the runner has answered once. */
export function OpenStrip({ trades }) {
  return (
    <nav className="open-strip" aria-label="Open trades">
      {!trades && <span className="muted">Waiting for the runner…</span>}
      {trades?.length === 0 && <span className="muted">Nothing is open.</span>}
      {trades?.map((trade, index) => <StripTrade key={`${trade.strategy}/${trade.slot}/${index}`} trade={trade} />)}
    </nav>
  );
}
