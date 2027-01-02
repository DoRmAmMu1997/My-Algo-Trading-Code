"""Find index and share futures in Dhan's instrument list (pure file reading, no broker).

Every trading day the runner folder holds a file ``all_instrument <date>.csv`` with
every contract Dhan knows. This module answers two questions about it:

- Which price series does a name like "RELIANCE" stand for? (its *underlying*)
- Which future of it should be traded today?

Two traps in that file, both found on real data on 2 January 2027:

- RELIANCE futures exist on NSE *and* on BSE, and the BSE rows point to a different
  share id. Taking "the first RELIANCE row" could mix the two exchanges, so each
  name is tied to one exchange here.
- BSE gives every Sensex future the same name, ``BSXFUT``. In a log that would not
  say WHICH month is open, so contracts get a clear name of our own, such as
  ``SENSEX-Jan2027-FUT`` (the style NSE already uses).

Used by the EMA Swing worker and by the share download script.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import pandas as pd

# Index price series are not linked to their futures in the file, so they are named
# here: (exchange whose futures we use, Dhan id of the index itself).
INDEX_UNDERLYINGS: dict[str, tuple[str, int]] = {
    "NIFTY": ("NSE", 13),
    "BANKNIFTY": ("NSE", 25),
    "SENSEX": ("BSE", 51),
}

_COLUMNS = (
    "EXCH_ID",
    "INSTRUMENT",
    "SECURITY_ID",
    "UNDERLYING_SECURITY_ID",
    "UNDERLYING_SYMBOL",
    "LOT_SIZE",
    "SM_EXPIRY_DATE",
)


@dataclass(frozen=True)
class FutureContract:
    """One tradable future, for example RELIANCE expiring on 25 January 2027."""

    symbol: str  # our own readable name, e.g. "RELIANCE-Jan2027-FUT"
    security_id: int
    exchange_segment: str  # "NSE_FNO" or "BSE_FNO"
    expiry: date
    lot_size: int


@dataclass(frozen=True)
class FuturesUnderlying:
    """An index or share, and every future on it, nearest expiry first."""

    name: str
    security_id: int
    exchange_segment: str  # "IDX_I" for an index, "NSE_EQ" for a share
    instrument_type: str  # "INDEX" or "EQUITY", the words Dhan's candle service expects
    contracts: tuple[FutureContract, ...]

    def contract_for(self, today: date) -> FutureContract | None:
        """The nearest future that does NOT expire today; None when there is none.

        On expiry day the near contract has only hours left, so a trade meant to run
        for days starts in the next month instead.
        """

        return next((contract for contract in self.contracts if contract.expiry > today), None)


def load_futures(instrument_file: Path, names: Iterable[str]) -> dict[str, FuturesUnderlying]:
    """Read the futures of ``names`` from an instrument file.

    A name without futures is simply missing from the answer, so one typo or one
    share that lost its futures never stops the others. The caller reports it.
    Raises OSError or ValueError when the file itself cannot be used.
    """

    wanted = {str(name).strip().upper() for name in names if str(name).strip()}
    rows = pd.read_csv(instrument_file, usecols=list(_COLUMNS), dtype=str, low_memory=False)
    rows = rows[rows["INSTRUMENT"].isin(["FUTIDX", "FUTSTK"]) & rows["UNDERLYING_SYMBOL"].isin(wanted)]
    found: dict[str, FuturesUnderlying] = {}
    for name in sorted(wanted):
        exchange, index_id = INDEX_UNDERLYINGS.get(name, ("NSE", 0))
        kind = "FUTIDX" if index_id else "FUTSTK"
        own = rows[
            (rows["UNDERLYING_SYMBOL"] == name) & (rows["EXCH_ID"] == exchange) & (rows["INSTRUMENT"] == kind)
        ]
        contracts = tuple(sorted((_contract(name, exchange, row) for row in own.to_dict("records")),
                                 key=lambda contract: contract.expiry))
        if not contracts:
            continue
        found[name] = FuturesUnderlying(
            name=name,
            # For a share, every NSE future carries the id of the share it is based on.
            security_id=index_id or int(float(own["UNDERLYING_SECURITY_ID"].iloc[0])),
            exchange_segment="IDX_I" if index_id else "NSE_EQ",
            instrument_type="INDEX" if index_id else "EQUITY",
            contracts=contracts,
        )
    return found


def _contract(name: str, exchange: str, row: dict) -> FutureContract:
    """Turn one row of the file into a contract. Raises ValueError on a broken row."""

    expiry = date.fromisoformat(str(row["SM_EXPIRY_DATE"])[:10])
    # The file writes whole numbers as "65.0", which int() alone refuses.
    lot_size = int(float(row["LOT_SIZE"]))
    if lot_size <= 0:
        raise ValueError(f"{name} future expiring {expiry} has lot size {lot_size}")
    return FutureContract(
        symbol=f"{name}-{expiry:%b%Y}-FUT",
        security_id=int(float(row["SECURITY_ID"])),
        exchange_segment=f"{exchange}_FNO",
        expiry=expiry,
        lot_size=lot_size,
    )
