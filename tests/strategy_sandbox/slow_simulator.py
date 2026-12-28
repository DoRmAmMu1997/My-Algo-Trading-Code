"""The simulator again, written the slow and obvious way, to check the fast one against.

It walks every minute of every day and carries one open trade in plain variables. Nothing
is shared with `trade_simulator.py` except the rule masks, the prices and the money sums,
so a mistake in how the fast version jumps between signals shows up as a difference.
Index-point stops only; the option side has tests of its own.
"""

from __future__ import annotations

import numpy as np

from strategy_sandbox.indicator_catalog import compute
from strategy_sandbox.rule_evaluator import block_mask


def slow_trades(spec, candles):
    """[(side, entry index, exit index, exit price, reason), ...]"""

    tape, bars = candles.tape, candles.bars(spec.timeframe)
    empty = np.zeros(len(bars.frame), dtype=bool)
    long_in, long_out = (
        (block_mask(bars, spec.long.entry), block_mask(bars, spec.long.exit)) if spec.long else (empty, empty)
    )
    short_in, short_out = (
        (block_mask(bars, spec.short.entry), block_mask(bars, spec.short.exit)) if spec.short else (empty, empty)
    )
    atr = compute(bars, "atr", {"period": 14})["atr"]
    deciding = {}
    for bar, at in enumerate(bars.fill):
        deciding.setdefault(int(at), []).append(bar)
    needs_atr = any(d and d.unit == "atr" for d in (spec.stop, spec.target, spec.trail))
    short_days = set(candles.short_session_numbers)

    def distance(rule, price, bar):
        """A stop or target in index points for a trade opened at ``price``."""

        if rule is None:
            return None
        return rule.value * {"points": 1, "percent": price / 100, "atr": atr[bar]}[rule.unit]

    done, trade, touched, closed_by_rule = [], None, None, None
    for now in range(len(tape.open)):
        session, minute, price = tape.session[now], tape.minute[now], tape.open[now]

        def close(reason, at, value, exit_bar=None):
            """Write the open trade down as finished. An exit bar is remembered, because the same
            bar may not open the same side again.
            """

            nonlocal trade, touched, closed_by_rule
            done.append((trade["side"], trade["entry"], at, value, reason))
            closed_by_rule = (exit_bar, trade["side"]) if exit_bar is not None else None
            trade = touched = None

        # 1. What was touched during the previous minute is closed at this open.
        if trade and touched:
            close(touched, now, price)
        # 2. The clock.
        if trade and spec.hours.hold == "intraday":
            if session != trade["session"]:
                raise AssertionError("an intraday trade survived the night")
            if minute >= spec.hours.square_off:
                close("SQUARE_OFF", now, price)
        # 3. Bars that completed just now: exits first, then entries.
        for bar in deciding.get(now, []):
            if trade and bar > trade["bar"] and (long_out if trade["side"] == 1 else short_out)[bar]:
                close("EXIT_RULE", now, price, exit_bar=bar)
            decision = bars.decision_minute[bar]
            open_now = (
                spec.hours.first_entry <= decision <= spec.hours.last_entry
                and bars.session[bar] not in short_days
                and session not in short_days
                and (np.isfinite(atr[bar]) or not needs_atr)
                and long_in[bar] != short_in[bar]
            )
            side = 1 if long_in[bar] else -1
            if trade is None and open_now and closed_by_rule != (bar, side):
                trade = {
                    "side": side,
                    "entry": now,
                    "bar": bar,
                    "session": session,
                    "price": price,
                    "best": price,
                    "stop": distance(spec.stop, price, bar),
                    "trail": distance(spec.trail, price, bar),
                    "target": distance(spec.target, price, bar),
                }
        # 4. This minute's high and low.
        if trade:
            side, best = trade["side"], trade["best"]
            worst_now, best_now = (tape.low[now], tape.high[now]) if side == 1 else (tape.high[now], tape.low[now])
            if trade["stop"] is not None and (worst_now - trade["price"]) * side <= -trade["stop"]:
                touched = "STOP"
            elif trade["trail"] is not None and (worst_now - best) * side <= -trade["trail"]:
                touched = "TRAILING_STOP"
            elif trade["target"] is not None and (best_now - trade["price"]) * side >= trade["target"]:
                touched = "TARGET"
            trade["best"] = max(best, best_now) if side == 1 else min(best, best_now)
        # 5. The day, or the data, ends with the trade still open.
        last_today = now + 1 == len(tape.open) or tape.session[now + 1] != session
        if trade and last_today and (spec.hours.hold == "intraday" or now + 1 == len(tape.open)):
            close("SQUARE_OFF" if spec.hours.hold == "intraday" else "END_OF_TEST", now, tape.close[now])
    return done
