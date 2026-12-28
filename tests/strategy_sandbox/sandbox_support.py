"""Candles and strategy documents that several sandbox test files build on.

Not a test file itself, so pytest never collects it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

OPTION = {"kind": "option", "action": "BUY", "pick": "premium", "premium": 100, "steps": 0, "expiry_day": "next"}
INTRADAY = {"hold": "intraday", "first_entry": "09:20", "last_entry": "15:00", "square_off": "15:15"}
OVERNIGHT = {"hold": "overnight", "first_entry": "09:15", "last_entry": "15:30", "square_off": "15:15"}


def minute_frame(days: list[str], *, seed: int = 7, base: float = 24_000.0) -> pd.DataFrame:
    """Full 09:15-15:29 sessions of 1-minute candles that wander like a real index."""

    noise = np.random.default_rng(seed)
    parts, price = [], base
    for day in days:
        stamps = pd.date_range(f"{day} 09:15", periods=375, freq="min")
        price += noise.normal(0, 40)  # the overnight gap
        close = price + np.cumsum(noise.normal(0, 6, 375))
        open_ = np.concatenate([[price], close[:-1]]) + noise.normal(0, 1, 375)
        high = np.maximum(open_, close) + noise.uniform(0, 5, 375)
        low = np.minimum(open_, close) - noise.uniform(0, 5, 375)
        parts.append(pd.DataFrame({"timestamp": stamps, "open": open_, "high": high, "low": low, "close": close}))
        price = close[-1]
    frame = pd.concat(parts, ignore_index=True)
    prices = ["open", "high", "low", "close"]
    return frame.assign(**frame[prices].round(2))


def business_days(start: str, count: int) -> list[str]:
    """``count`` weekdays from ``start``, as YYYY-MM-DD text."""

    return [str(day.date()) for day in pd.bdate_range(start, periods=count)]


def ema(period, ago=0):
    """An EMA as one side of a rule."""

    return {"kind": "indicator", "id": "ema", "params": {"period": period}, "line": "ema", "ago": ago}


def number(value):
    """A fixed number as one side of a rule."""

    return {"kind": "number", "value": value}


def block(*conditions, match="all"):
    """Several rules, of which all (or any) must hold."""

    return {"match": match, "conditions": list(conditions)}


def cross_strategy(**changes):
    """EMA 10/25 on 15-minute candles, long only, held overnight: the video's rule."""

    document = {
        "version": 1,
        "name": "EMA cross",
        "instrument": "NIFTY",
        "timeframe": 15,
        "start": "",
        "end": "",
        "trade": {"kind": "index"},
        "long": {
            "entry": block({"left": ema(10), "op": "crosses_above", "right": ema(25)}),
            "exit": block({"left": ema(10), "op": "crosses_below", "right": ema(25)}),
        },
        "short": None,
        "stop": None,
        "target": None,
        "trail": None,
        "hours": {"hold": "overnight", "first_entry": "09:15", "last_entry": "15:30", "square_off": "15:15"},
        "size": {"lot_size": 65, "lots": 1, "capital": 100000, "scaling": None},
        "costs": {"slippage_pct": 0.5, "slippage_points": 1, "brokerage": 20},
    }
    document.update(changes)
    return document
