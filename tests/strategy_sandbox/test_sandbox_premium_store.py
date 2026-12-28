"""Tests for the option prices the sandbox trades on."""

from __future__ import annotations

from datetime import date

import pytest

from backtest_files.expired_option_book import Contract, _key, day_offset
from strategy_sandbox.premium_store import PremiumStore, PremiumsUnavailable, one_key
from tests.strategy_sandbox.option_files import next_thursday, premium, write_option_folder
from tests.strategy_sandbox.sandbox_support import minute_frame

THURSDAY, FRIDAY = date(2026, 1, 8), date(2026, 1, 9)


@pytest.fixture(scope="module")
def minutes():
    """Wednesday to Friday, one minute in five, so the files stay small."""

    return minute_frame(["2026-01-07", "2026-01-08", "2026-01-09"]).iloc[::5].reset_index(drop=True)


@pytest.fixture(scope="module")
def folders(tmp_path_factory, minutes):
    """This week's contracts for every day, and next week's for the expiry day, as the downloader
    writes them.
    """

    root = tmp_path_factory.mktemp("options")
    write_option_folder(root / "nifty", minutes)
    write_option_folder(root / "nifty_next", minutes, weeks_ahead=1, only_expiry_days=True)
    return root


@pytest.fixture(scope="module")
def store(folders, tmp_path_factory):
    """Both folders opened as one store."""

    return PremiumStore.open([folders / "nifty", folders / "nifty_next"], tmp_path_factory.mktemp("cache"))


def spot_at(minutes, stamp):
    """The index at a moment, and the strike nearest to it."""

    row = minutes[minutes["timestamp"] == stamp].iloc[0]
    return row["open"], int(round(row["open"] / 50) * 50)


def test_a_price_belongs_to_the_real_contract_whatever_file_it_sat_in(store, minutes):
    """The files are named after the distance from the money, which moves. The contract does not."""

    spot, strike = spot_at(minutes, "2026-01-07 10:00")
    contract = Contract("CE", THURSDAY, strike + 150)
    price, exact = store.price_at(contract, day_offset(date(2026, 1, 7)), 600)
    assert exact
    assert price == pytest.approx(premium("CE", strike + 150, spot, 1), abs=0.01)


def test_a_minute_without_a_print_uses_the_last_one_and_says_so(store, minutes):
    """Options do not trade every minute. An older price is usable, but it is marked."""

    _spot, strike = spot_at(minutes, "2026-01-07 10:00")
    contract, session = Contract("PE", THURSDAY, strike), day_offset(date(2026, 1, 7))
    close = minutes[minutes["timestamp"] == "2026-01-07 10:00"]["close"].iloc[0]
    price, exact = store.price_at(contract, session, 602)
    assert not exact
    assert price == pytest.approx(premium("PE", strike, close, 1), abs=0.01)
    assert store.price_at(contract, session, 500) is None, "nothing had traded yet"
    assert store.price_at(Contract("PE", THURSDAY, 100), session, 602) is None, "no such contract"


@pytest.mark.parametrize("contract", [Contract("CE", THURSDAY, 50), Contract("PE", date(2031, 12, 31), 99_950)])
def test_the_quick_key_is_the_shared_one(contract):
    """The faster version must give the very same number, or lookups would silently find nothing."""

    for session, minute in ((0, 0), (4_000, 555), (9_999, 929)):
        shared = _key(int(contract.right == "PE"), day_offset(contract.expiry), contract.strike // 50, session, minute)
        assert one_key(contract, session, minute) == int(shared)


def test_the_contract_to_trade_on_each_day(store):
    """This week's until it expires, then the choice between today's and next week's."""

    assert store.expiry_for(day_offset(date(2026, 1, 7)), "same") == THURSDAY
    assert store.expiry_for(day_offset(date(2026, 1, 7)), "next") == THURSDAY, "only expiry day rolls"
    assert store.expiry_for(day_offset(THURSDAY), "same") == THURSDAY
    assert store.expiry_for(day_offset(THURSDAY), "next") == date(2026, 1, 15)
    assert store.expiry_for(day_offset(date(2025, 1, 1)), "same") is None


def test_next_weeks_contract_bought_on_expiry_day_is_still_there_the_next_morning(store, minutes):
    """The two folders hold different days of the SAME contract, and must join up."""

    _spot, strike = spot_at(minutes, "2026-01-08 15:00")
    contract = Contract("CE", date(2026, 1, 15), strike)
    assert store.price_at(contract, day_offset(THURSDAY), 900) is not None
    span = store.span(contract, (day_offset(THURSDAY), 900), (day_offset(FRIDAY), 565))
    assert list(span.session) == [day_offset(THURSDAY)] * 6 + [day_offset(FRIDAY)] * 2
    assert list(span.minute) == [900, 905, 910, 915, 920, 925, 555, 560]


def test_the_nearest_premium_is_found_among_the_recorded_strikes(store, minutes):
    """Checked against looking at all 21 strikes one by one."""

    spot, atm = spot_at(minutes, "2026-01-07 11:00")
    found = store.nearest_premium("CE", THURSDAY, day_offset(date(2026, 1, 7)), 660, spot, 40.0)
    prices = {strike: premium("CE", strike, spot, 1) for strike in range(atm - 500, atm + 501, 50)}
    assert found.strike == min(prices, key=lambda strike: (abs(prices[strike] - 40), strike))


@pytest.mark.parametrize("minute", [500, 555, 602, 660, 929])
@pytest.mark.parametrize("target", [1.0, 40.0, 300.0, 5_000.0])
@pytest.mark.parametrize("right", ["CE", "PE"])
def test_searching_all_strikes_at_once_equals_looking_them_up_one_by_one(store, minutes, right, minute, target):
    """Also at minutes without a candle, where each strike falls back to its last close."""

    spot, atm = spot_at(minutes, "2026-01-07 11:00")
    session = day_offset(date(2026, 1, 7))
    prices = {}
    for strike in range(atm - 500, atm + 501, 50):
        found = store.price_at(Contract(right, THURSDAY, strike), session, minute)
        if found:
            prices[strike] = found[0]
    expected = min(prices, key=lambda strike: (abs(prices[strike] - target), strike)) if prices else None
    contract = store.nearest_premium(right, THURSDAY, session, minute, spot, target)
    assert (contract and contract.strike) == expected


def test_a_price_after_the_strike_left_the_files_is_the_last_one_ever_seen(store, minutes):
    """What is used when the index has run away from a held strike."""

    _spot, strike = spot_at(minutes, "2026-01-07 10:00")
    contract = Contract("CE", THURSDAY, strike)
    last = store.last_seen(contract, day_offset(FRIDAY), 600)
    close = minutes[minutes["timestamp"] == "2026-01-08 15:25"]["close"].iloc[0]
    assert last == pytest.approx(premium("CE", strike, close, 0), abs=0.01)


def test_the_cache_is_reused_until_a_file_changes(folders, tmp_path, minutes):
    """Reading the files takes a minute, so it must not happen on every start."""

    sources, seen = [folders / "nifty"], []
    first = PremiumStore.open(sources, tmp_path, progress=lambda done, total: seen.append((done, total)))
    assert seen[-1] == (42, 42)
    seen.clear()
    again = PremiumStore.open(sources, tmp_path, progress=lambda done, total: seen.append((done, total)))
    assert seen == [], "the second start must not read the files again"
    session, contract = day_offset(date(2026, 1, 7)), Contract("CE", THURSDAY, spot_at(minutes, "2026-01-07 10:00")[1])
    assert again.price_at(contract, session, 600) == first.price_at(contract, session, 600)
    del again, first  # Windows will not replace a file that is still mapped.

    changed = folders / "nifty" / "nifty_1m_WEEK_ATM_CALL.csv"
    changed.write_text(changed.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    PremiumStore.open(sources, tmp_path, progress=lambda done, total: seen.append((done, total)))
    assert seen


@pytest.mark.parametrize("damage", ["missing", "cut short"])
def test_a_lost_or_damaged_cache_file_is_built_again(folders, tmp_path, minutes, damage):
    """They are large and look like something to delete. That must not break every later run."""

    open_store = lambda: PremiumStore.open([folders / "nifty"], tmp_path)  # noqa: E731 - used twice below
    open_store()
    [prices] = tmp_path.glob("prices_*.npy")
    if damage == "missing":
        prices.unlink()
    else:
        prices.write_bytes(prices.read_bytes()[:200])
    _spot, strike = spot_at(minutes, "2026-01-07 10:00")
    assert open_store().price_at(Contract("CE", THURSDAY, strike), day_offset(date(2026, 1, 7)), 600)


def test_missing_files_are_explained(tmp_path):
    """With the command that downloads them."""

    with pytest.raises(PremiumsUnavailable, match="fetch-expired-options"):
        PremiumStore.open([tmp_path / "nowhere"], tmp_path / "cache")


def test_the_formula_used_above_expires_on_thursdays():
    """The made-up prices are only worth something if their own rule is right."""

    assert next_thursday(date(2026, 1, 7)) == next_thursday(THURSDAY) == THURSDAY
    assert next_thursday(FRIDAY) == date(2026, 1, 15)
