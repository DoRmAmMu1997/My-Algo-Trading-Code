# ADR-0026: The Short Straddle sells two unhedged legs, both or neither

**Status:** Accepted
**Date:** 2026-12-24
**Deciders:** repository owner

## Context

The operator asked for a strategy that sells the ATM weekly CE and PE when their
combined price closes a 5-minute candle below its own VWAP, and buys both back
when it closes above. The request has no hedge and no stop inside a candle.

Every other seller in the runner is either hedged (Supertrend Bullish, Donchian
Bearish, Delta-0.2) or sells a single option (CPR AI). Three things were new:

* **Two short legs with no protection.** If only one of the two orders fills, the
  runner holds a directional naked short that nobody asked for.
* **Volume.** The rule needs traded volume, which the runner used to throw away.
* **Two readings of "ATM"** and of the VWAP formula in the request.

## Decision

### 1. Naked, with a daily loss limit

The strategy trades exactly the rule that was requested. Its brake between two
candle closes is the runner's normal daily max loss, Rs 5,000 per lot
(`SHORT_STRADDLE_MAX_LOSS_PER_LOT`), checked on every 2-second poll. When a candle
request is slow, one check can come up to about 10 seconds late (the request's
timeout); the limit is looked at again between the two requests. Bought wings would
cap a gap, but change the strategy and add cost to each of its many re-entries.

### 2. Both legs or neither

Before the first order, both legs must be tradable: the broker lists them, and
neither is one of the operator's own carried contracts (ADR-0023). Otherwise nothing
is sent and the pair is simulated on paper. Then:

| What the broker says | What the worker does |
|---|---|
| CE refused, nothing sold | No PE order. The pair is simulated on paper. |
| CE partly filled, order finished | No PE order. The filled part is booked and bought back at once. |
| CE without a clear answer | No position yet. The shared orphan sweep closes whatever may be open (see below). |
| CE sold, PE sold | Live straddle. |
| CE sold, PE partly filled | Both are booked at their own quantities and bought back at once. |
| CE sold, PE refused | The CE is bought back at once and that real round trip is booked. Only once the account is proven flat is the pair simulated on paper. |
| CE sold, PE unclear | The CE is bought back at once; the PE goes to the orphan sweep. |

An incomplete straddle is written into the books as a normal position with an exit in
progress. Its P&L, retries, alerts, loss limit and shutdown handling are then the
ordinary exit path, not a second one that would be tested less. A single leg found in
the books without an exit in progress is treated the same way.

An order without a clear answer still counts. Until the broker says what happened, the
loss limit assumes the worse of "nothing was sold" and "all of it was sold", and the
option's price feed stays on. Once the leg is proven flat, whatever was really sold is
booked exactly once, at the broker's prices.

An exit tries both legs even when one fails and never buys back a leg that is already
flat. A refused exit is retried after 2 seconds, then 4, 8 and so on up to 30, so that
a lasting refusal cannot use up the broker's order limit for the other strategies.
P&L is booked once, when both legs are flat.

### 3. No exception to the entry freeze

After a PARTIAL or UNKNOWN order the runner freezes new live entries. A short list
in `_frozen_companion_entry_is_authorized` still lets a basket finish, for example
the PE of a long strangle. **The straddle is deliberately not on that list.** A
missing bought leg leaves a limited risk; adding a second naked short to an account
in an unclear state does not.

### 4. The strike is re-picked while flat and locked while in a trade

Each candle uses the strike nearest NIFTY now, with that strike's VWAP rebuilt from
09:15. Fixing the strike at 09:20 was the alternative; after a large move it would
sell one in-the-money and one far option instead of an ATM straddle.

### 5. Combined price, combined volume

VWAP = sum of (tp_ce + tp_pe) x (V_ce + V_pe), divided by the sum of volumes. The
other formula in the request weights each leg by its own volume, which gives the
price of ONE option. The sum of two would almost never be below it.

### 6. Volume is opt-in, and never invented

`fetch_index_1m_ohlc(include_volume=True)` adds the column for option candles.
Every other caller gets the columns it always had. A response without volume is
refused. A single impossible value (Dhan very rarely sends a negative one) drops
that minute. The deciding candle must have all five minutes in both legs;
otherwise the worker waits and asks again.

## Consequences

* The core roster grows from approximately 28 to approximately 29 strategies. This
  one runs on paper by default like the rest and needs the usual two switches to
  go live.
* **The loss limit is not a guaranteed maximum.** It triggers market orders, so a
  gap or a fast market can lose more than Rs 5,000 per lot.
* Live trading needs far more margin than the option-buying strategies. If margin
  covers one leg but not both, every signal sells and buys back a real CE and pays
  for it. Those losses are booked and count towards the limit, but the account
  should be funded for the full straddle before the live switch is turned on.
* **It should stay on paper as it stands.** From November 2021 to December 2026 it
  made Rs 4,59,628 per lot before costs and lost Rs 6,96,843 after them. It trades
  3.5 times a day with four orders per round trip, and brokerage and taxes alone
  exceed what the rule earns. See the
  [backtest results](../../backtest_files/README.md#short-straddle-vwap).
* Crash-resume (ADR-0012) stays single-leg, so an open paper straddle is not
  restored after a crash. Its legs are still in the marks file and on the dashboard.
