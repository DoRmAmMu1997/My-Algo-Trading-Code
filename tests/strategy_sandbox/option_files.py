"""Writes small option folders shaped like the real download, with a price formula to check against."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

BAND = 10


def next_thursday(day: date) -> date:
    """The next Thursday, or the day itself when it is one: the weekly expiry of these made-up files."""

    return day + timedelta(days=(3 - day.weekday()) % 7)


def premium(right: str, strike: float, spot: float, days_left: float, shift: float = 0.0) -> float:
    """What it is worth now, plus a time value that fades: easy to work out by hand in a test."""

    intrinsic = max(spot - strike, 0) if right == "CE" else max(strike - spot, 0)
    return round(intrinsic + 60 * np.exp(-abs(spot - strike) / 200) * np.sqrt(days_left + 0.2) + shift, 2)


def write_option_folder(
    folder: Path,
    minutes: pd.DataFrame,
    *,
    weeks_ahead: int = 0,
    only_expiry_days: bool = False,
    skip=lambda stamp, strike, right: False,
) -> None:
    """One CSV per relative strike, as `algo.py fetch-expired-options` writes them."""

    folder.mkdir(parents=True, exist_ok=True)
    days = minutes["timestamp"].dt.date
    expiry = days.map({day: next_thursday(day) + timedelta(weeks=weeks_ahead) for day in days.unique()})
    keep = days == days.map({day: next_thursday(day) for day in days.unique()}) if only_expiry_days else days == days
    minutes, expiry = minutes[keep], expiry[keep]
    atm = (minutes["open"] / 50).round().astype(int) * 50
    for steps in range(-BAND, BAND + 1):
        label = "ATM" if steps == 0 else f"ATM{steps:+d}"
        for right, name in (("CE", "CALL"), ("PE", "PUT")):
            rows = []
            for stamp, spot, close, base, ends in zip(
                minutes["timestamp"], minutes["open"], minutes["close"], atm, expiry, strict=True
            ):
                strike = base + steps * 50
                if skip(stamp, strike, right):
                    continue
                left = (ends - stamp.date()).days
                first, last = premium(right, strike, spot, left), premium(right, strike, close, left)
                rows.append((stamp, first, max(first, last) + 1, min(first, last) - 1, last, strike, ends))
            pd.DataFrame(
                rows, columns=["timestamp", "open", "high", "low", "close", "strike_price", "expiry_date"]
            ).to_csv(folder / f"nifty_1m_WEEK_{label}_{name}.csv", index=False)
