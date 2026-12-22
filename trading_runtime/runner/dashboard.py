"""The read-only dashboard's collector and chart data, plus session resume.

`_dashboard_document` builds the JSON the optional dashboard serves, and
`_DashboardChartCache` / `_dashboard_chart_series` build the candle chart (CPR,
VWAP, stochastic, BankNIFTY when enabled). One builder thread calls them and
publishes an immutable blob, so no browser request ever touches a worker.

Safety rules (a test checks them): on a refresh tick this code must never
call `market_data_health.snapshot()` (it MUTATES the liquidation clock's
state), `_get_open_position_pnl` / `_get_option_ltp` (they can fall back to
the broker), or `SessionStateStore.snapshot()`. It reads cached values only.

The same module also restores a session's bookkeeping after a restart
(`_restore_session_bookkeeping`) and, when explicitly enabled, resumes
same-day PAPER single-leg positions (`_resume_open_positions`). Live exposure
is never restored from a file; the broker account is the authority.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from datetime import time as dt_time  # a time of day such as 09:15, not the `time` module
from pathlib import Path
from typing import Any

from ..config import (
    CPR_LOGIC,
    DASHBOARD_BANKNIFTY_ENABLED,
    DASHBOARD_HISTORY_CSVS,
    DASHBOARD_REFRESH_SECONDS,
    DASHBOARD_STALE_MARK_SECONDS,
    LIVE_BROKER,
    MARKET_DATA_SOURCE,
    NIFTY_INDEX_EXCHANGE_SEGMENT,
    NIFTY_INDEX_SECURITY_ID,
    PRIMARY_INSTRUMENT,
    SECONDARY_INSTRUMENT,
    SESSION_STATE_ENABLED,
    SESSION_STATE_SCHEMA_VERSION,
    SIGNAL_GEN_DIR,
    STOCHASTIC_CONFIG,
    LiveModeSlot,
    dashboard_history,
    dashboard_indicators,
    dashboard_snapshot,
    load_module,
    load_session_state,
    logger,
    pd,
    resumable_open_positions,
)
from ..market_data import (
    IST_TIMEZONE,
    OptionSubscription,
    PaperPosition,
    SharedMarketDataStore,
    _ist_now,
    _parse_naive_timestamp,
    resample_ohlc_from_1m,
)
from ..workers.base import (
    BasePaperStrategyWorker,
)
from .session import (
    _position_unrealized_pnl,
    _worker_owned_positions,
)


@dataclass(frozen=True)
class _DashboardChartDeps:
    """Indicator callables and settings, resolved ONCE at import.

    Every callable here is the SAME object a live strategy uses, so a line on
    the chart cannot silently drift from the maths the runner trades on. They
    are injected rather than imported inside `dependencies/dashboard_indicators.py`
    because that module is pure: it may not reach into the
    `signal_generators/` tree, and it may not read configuration.

    Frozen and allocation-free -- the builder thread only ever reads it.
    """

    stochastic_fn: Callable[..., tuple[pd.Series, pd.Series]]
    attach_session_date: Callable[[pd.DataFrame], pd.DataFrame]
    attach_session_vwap: Callable[[pd.DataFrame], pd.DataFrame]
    width_classifier: Callable[[float, float, float], str]
    resample: Callable[[pd.DataFrame, int], pd.DataFrame]
    k_period: int
    d_period: int
    smooth_k: int


def _build_dashboard_chart_deps() -> _DashboardChartDeps:
    """Resolve the strategies' own indicator helpers for the chart.

    `load_module` returns `sys.modules[name]` when a bare name is already
    loaded, and both of these are loaded by the ported signal generators, so
    this hands back the very same module objects -- NOT a second copy. Loading
    them under a prefixed alias instead would create a parallel instance and
    defeat the entire point.
    """

    misc = load_module("misc_strategy_common", SIGNAL_GEN_DIR / "misc_strategy_common.py")
    regime = load_module("regime_common", SIGNAL_GEN_DIR / "regime_adaptive_strategy" / "regime_common.py")
    return _DashboardChartDeps(
        stochastic_fn=misc.stochastic,
        attach_session_date=regime.attach_session_date,
        attach_session_vwap=regime.attach_session_vwap,
        width_classifier=CPR_LOGIC.classify_daily_cpr_width,
        resample=resample_ohlc_from_1m,
        # The SAME periods the Stochastic Oscillator strategy trades on, so the
        # sub-pane shows that strategy's actual oscillator. Clamped anyway: a
        # typo in a strategy knob must not be able to break the monitor.
        k_period=min(max(int(STOCHASTIC_CONFIG.k_period), 2), 60),
        d_period=min(max(int(STOCHASTIC_CONFIG.d_period), 1), 20),
        smooth_k=min(max(int(STOCHASTIC_CONFIG.smooth_k), 1), 20),
    )


_DASHBOARD_CHART_DEPS = _build_dashboard_chart_deps()


#: Extra bars fed to the stochastic beyond what is displayed, so the first
#: visible bar is already warm instead of a run of nulls.
_DASHBOARD_INDICATOR_WARMUP_BARS = 40

#: Minutes per bar in the dashboard's higher timeframe. Several strategies
#: derive exactly this, which is why it is the one the toggle offers.
_DASHBOARD_HIGHER_TIMEFRAME_MINUTES = 5


class _DashboardChartCache:
    """Remembers the last chart series so a poll rarely copies the frame.

    `SharedMarketDataStore.get()` copies the whole ~2,200-row DataFrame, so
    calling it once a second purely to ask "is there a new candle?" would be
    the most expensive thing this dashboard does. `peek_snapshot_meta` answers
    that question for free, and the frame is copied only when the answer is
    yes.

    Four tiers, cheapest first:

    * nothing changed            -> no copy at all;
    * the forming candle moved   -> copy, refresh only the two forming bars;
    * a new minute closed        -> copy, re-serialize the 1-minute tail and
                                    its indicators, bump `series_version`;
    * a 5-minute bucket closed   -> additionally extend the 5-minute series,
                                    resampling ONLY the bucket that just
                                    closed (~9 ms) rather than the whole
                                    window (~54 ms).

    Single-threaded by contract: only the dashboard's builder thread touches
    it, which is why none of this needs a lock.
    """

    def __init__(self, max_bars: int) -> None:
        """Create an empty chart cache that keeps at most ``max_bars`` 1-minute bars.

        The 5-minute view covers the same span of time, every indicator column stays aligned
        to its bars, and CPR is computed once per session rather than on every refresh.
        """
        self.max_bars = max(1, int(max_bars))
        # Same span in both views, so switching timeframe does not change the
        # window the operator is looking at.
        self.max_bars_5m = max(24, math.ceil(self.max_bars / _DASHBOARD_HIGHER_TIMEFRAME_MINUTES))

        self.series: list[dict] = []
        self.series_version = 0
        self.last_bar: dict | None = None
        self.signature: tuple | None = None
        self.source_candle_ts: object = None

        # Indicator columns, aligned to `series`.
        self.vwap: list[float | None] = []
        self.stoch_k: list[float | None] = []
        self.stoch_d: list[float | None] = []
        self.vwap_is_proxy = True

        # The higher timeframe. `completed_5m` is grown a bucket at a time.
        self.completed_5m: pd.DataFrame | None = None
        self.bucket_anchor: pd.Timestamp | None = None
        self.series_5m: list[dict] = []
        self.vwap_5m: list[float | None] = []
        self.stoch_k_5m: list[float | None] = []
        self.stoch_d_5m: list[float | None] = []
        self.forming_5m: dict | None = None

        # CPR is a daily level: computed once per session, not per minute.
        self.cpr: dashboard_indicators.ChartCpr = dashboard_indicators.ChartCpr(False)
        self.cpr_key: tuple[date, int] | None = None

        # The COMPLETED sessions this store still holds, each with its own
        # band. Same cadence as `cpr`, and for the same reason.
        self.cpr_days: list[dict] = []
        self.cpr_days_key: tuple[date, date, int] | None = None


def _bar_record(row: pd.Series[Any]) -> dict:
    """One candle in the shape the charting library expects."""

    timestamp = row["timestamp"]
    return {
        # Seconds since the epoch, as lightweight-charts wants -- but the
        # library always renders a timestamp as UTC and offers no timezone
        # setting. The frame's timestamps are already naive IST wall-clock, so
        # they are labelled UTC here on purpose: the axis then reads 09:15,
        # 09:16 ... exactly as the exchange clock does. Localizing to IST
        # instead would draw the session starting at 03:45.
        "time": int(pd.Timestamp(timestamp).tz_localize("UTC").timestamp()),
        "open": round(float(row["open"]), 2),
        "high": round(float(row["high"]), 2),
        "low": round(float(row["low"]), 2),
        "close": round(float(row["close"]), 2),
    }


def _refresh_chart_indicators(frame: pd.DataFrame, cache: _DashboardChartCache, deps: _DashboardChartDeps) -> None:
    """Recompute the 1-minute series and its indicator columns. Tier A.

    Runs once a minute, not once a poll. Indicators are computed over a window
    wider than the display so the leftmost visible bar is already warm, then
    `timeframe_block` right-aligns the columns to the bars.

    VWAP is computed over the DISPLAY window rather than the whole frame: it
    resets per session anyway, so the slice is equivalent and cheaper.
    """

    display = frame.tail(cache.max_bars)
    warm = frame.tail(cache.max_bars + _DASHBOARD_INDICATOR_WARMUP_BARS)

    cache.series = dashboard_indicators.bar_records(display)
    cache.series_version += 1

    # Each indicator is guarded on its own. A broken one must cost its own
    # line, not the candles: a chart with no VWAP is still worth looking at,
    # and an exception here would freeze the whole dashboard on its last good
    # document for the rest of the session.
    try:
        cache.vwap, cache.vwap_is_proxy = dashboard_indicators.session_vwap_values(
            display,
            attach_session_date=deps.attach_session_date,
            attach_session_vwap=deps.attach_session_vwap,
        )
    except Exception:  # noqa: BLE001 - reporting only
        cache.vwap, cache.vwap_is_proxy = [], True
        logger.debug("Dashboard VWAP unavailable this minute.", exc_info=True)

    try:
        cache.stoch_k, cache.stoch_d = dashboard_indicators.stochastic_values(
            warm,
            stochastic_fn=deps.stochastic_fn,
            k_period=deps.k_period,
            d_period=deps.d_period,
            smooth_k=deps.smooth_k,
        )
    except Exception:  # noqa: BLE001 - reporting only
        cache.stoch_k, cache.stoch_d = [], []
        logger.debug("Dashboard stochastic unavailable this minute.", exc_info=True)


def _refresh_chart_five_minute(frame: pd.DataFrame, cache: _DashboardChartCache, deps: _DashboardChartDeps) -> None:
    """Extend the 5-minute series when a bucket closes. Tier A-prime.

    `resample_ohlc_from_1m` is used UNCHANGED -- its "completed buckets only"
    guarantee is what the 5-minute strategies stand on. It is simply fed the
    five rows of the bucket that just closed (~9 ms) instead of the whole
    window (~54 ms); the output is byte-identical either way.

    A bucket that the resampler rejects (a missing or duplicated minute) is
    absent here too, which is correct: the 5-minute strategies skipped that
    bucket as well.
    """

    minutes = _DASHBOARD_HIGHER_TIMEFRAME_MINUTES
    newest = pd.Timestamp(frame["timestamp"].iloc[-1])
    anchor = newest.floor(f"{minutes}min")
    previous = cache.bucket_anchor

    rebuild = cache.completed_5m is None or previous is None
    if previous is not None and not rebuild:
        # More than one bucket has gone by (a stall, or a restart): the
        # incremental path would silently skip the gap, so rebuild instead.
        elapsed = (anchor - previous) // pd.Timedelta(minutes=minutes)
        rebuild = not 0 <= elapsed <= 1

    if rebuild or previous is None:
        # A ROW tail, not a time window. A time window anchored to "now" reaches
        # back past midnight at the start of a session and so excludes the whole
        # previous day, leaving the 5-minute chart nearly empty every morning --
        # while the 1-minute chart beside it happily shows yesterday's close.
        # Counting rows keeps both views over the same bars. Any partial leading
        # bucket is dropped by the resampler, as it is for the strategies.
        span_rows = (cache.max_bars_5m + _DASHBOARD_INDICATOR_WARMUP_BARS) * minutes
        cache.completed_5m = deps.resample(frame.tail(span_rows), minutes)
    elif anchor != previous:
        closed = frame.loc[(frame["timestamp"] >= previous) & (frame["timestamp"] < anchor)]
        finished = deps.resample(closed, minutes)
        if not finished.empty:
            # De-duplicate on the way in. The bulk rebuild may already hold the
            # bucket this append re-derives -- when the newest minute happened
            # to complete it -- and lightweight-charts requires STRICTLY
            # ascending times: one repeat makes it silently drop bars, which
            # shows up as a chart that is mysteriously half empty.
            cache.completed_5m = (
                pd.concat([cache.completed_5m, finished], ignore_index=True)
                .drop_duplicates(subset="timestamp", keep="last")
                .sort_values("timestamp")
                .reset_index(drop=True)
                .tail(cache.max_bars_5m + _DASHBOARD_INDICATOR_WARMUP_BARS)
            )

    cache.bucket_anchor = anchor
    completed = cache.completed_5m
    if completed is None or completed.empty:
        cache.series_5m, cache.vwap_5m, cache.stoch_k_5m, cache.stoch_d_5m = [], [], [], []
        return

    display = completed.tail(cache.max_bars_5m)
    cache.series_5m = dashboard_indicators.bar_records(display)
    cache.vwap_5m, _ = dashboard_indicators.session_vwap_values(
        display,
        attach_session_date=deps.attach_session_date,
        attach_session_vwap=deps.attach_session_vwap,
    )
    cache.stoch_k_5m, cache.stoch_d_5m = dashboard_indicators.stochastic_values(
        completed,
        stochastic_fn=deps.stochastic_fn,
        k_period=deps.k_period,
        d_period=deps.d_period,
        smooth_k=deps.smooth_k,
    )


def _dashboard_chart_payload(
    store: SharedMarketDataStore,
    cache: _DashboardChartCache,
    deps: _DashboardChartDeps = _DASHBOARD_CHART_DEPS,
    instrument: str = PRIMARY_INSTRUMENT,
) -> dict:
    """The chart half of the `/api/state` document: a version and the forming bars.

    The heavy arrays live behind `/api/chart` and are refetched only when
    `series_version` moves. Everything here is deliberately small enough to
    ride along with every poll.

    One `cache` belongs to one `instrument`. Both store reads below are scoped
    to it, so all four cache tiers -- including Tier C's "signature unchanged,
    copy nothing" -- hold per instrument exactly as they did for the single one.
    A secondary instrument the feed has never published simply reports
    `NO_DATA`, which is what the page already draws before the first candle.
    """

    meta = store.peek_snapshot_meta("1", instrument=instrument)
    if meta is None:
        return {"state": "NO_DATA", "series_version": 0, "last_bar": None, "bars": 0}
    signature, source_candle_ts, _fetched_at = meta

    if signature == cache.signature:
        # TIER C. The store is never touched here, and a test pins that.
        return _chart_state_block(cache)

    snapshot = store.get("1", instrument=instrument)
    if snapshot is None or snapshot.frame.empty:
        return {"state": "NO_DATA", "series_version": cache.series_version, "last_bar": None, "bars": 0}

    frame = snapshot.frame
    if source_candle_ts != cache.source_candle_ts or not cache.series:
        # TIER A, once a minute.
        _refresh_chart_indicators(frame, cache, deps)
        # The higher timeframe and CPR are each expendable: losing one leaves
        # the other two panes intact rather than blanking the chart.
        try:
            _refresh_chart_five_minute(frame, cache, deps)
        except Exception:  # noqa: BLE001 - reporting only
            logger.debug("Dashboard 5-minute series unavailable this minute.", exc_info=True)
        try:
            _refresh_chart_cpr(frame, cache, deps)
        except Exception:  # noqa: BLE001 - reporting only
            logger.debug("Dashboard CPR unavailable this minute.", exc_info=True)
        # Its own guard: losing the back days must not cost today's band too.
        try:
            _refresh_chart_cpr_days(frame, cache)
        except Exception:  # noqa: BLE001 - reporting only
            logger.debug("Dashboard back-day CPR unavailable this minute.", exc_info=True)
        cache.source_candle_ts = source_candle_ts

    # TIER B, at most once a poll: only the two forming bars move.
    cache.last_bar = _bar_record(frame.iloc[-1])
    cache.forming_5m, _anchor = dashboard_indicators.forming_bucket(
        frame, timeframe_minutes=_DASHBOARD_HIGHER_TIMEFRAME_MINUTES
    )
    cache.signature = signature
    return _chart_state_block(cache)


def _refresh_chart_cpr(frame: pd.DataFrame, cache: _DashboardChartCache, deps: _DashboardChartDeps) -> None:
    """Recompute CPR only when the session it is derived from changes.

    A daily level does not move intraday, so this runs about once per session
    rather than once per minute.
    """

    today = frame["timestamp"].iloc[-1].date()
    key = (today, len(frame))
    if cache.cpr_key is not None and cache.cpr_key[0] == today and cache.cpr.available:
        return
    cache.cpr = dashboard_indicators.chart_cpr(frame, width_classifier=deps.width_classifier)
    cache.cpr_key = key


def _live_day_ladder(frame: pd.DataFrame) -> list[dict]:
    """CPR bands for the completed sessions in the runner's own store.

    The chart's stored ladder is built once, from the history CSV, and that
    file is only as fresh as the last `algo.py fetch-data`. The store is seeded
    over REST with `INTRADAY_LOOKBACK_DAYS` of history, so by the end of a week
    the chart is drawing candles for days the ladder has never heard of. Those
    days are what this fills.

    Built by `dashboard_history.day_segments` -- the SAME shift-and-aggregate
    the CSV ladder uses, so the two can only ever differ in the frame they read.

    Two exclusions, both deliberate:

    * a leading PARTIAL session, whose high and low describe only the part of
      the day the store happens to reach back to. Nothing marks it as partial
      once it is a number, and the very next band would take its levels from
      it. The CSV path needs no such guard because a downloaded session is
      whole;
    * TODAY, whose band the page already draws from the live `cpr` block --
      the one its caption describes.
    """

    clipped = dashboard_history.clip_to_session(frame)
    if clipped.empty:
        return []

    dates = clipped["timestamp"].dt.date
    first = dates.iloc[0]
    if clipped.loc[dates == first, "timestamp"].iloc[0].time() > dashboard_indicators.CPR_SESSION_START:
        clipped = clipped.loc[dates != first].reset_index(drop=True)
        if clipped.empty:
            return []
        dates = clipped["timestamp"].dt.date

    today = str(dates.iloc[-1])
    return [band for band in dashboard_history.day_segments(clipped) if band["date"] != today]


def _refresh_chart_cpr_days(frame: pd.DataFrame, cache: _DashboardChartCache) -> None:
    """Recompute the store's own day ladder only when its sessions change.

    Keyed on the frame's first and last date and how many sessions lie between
    them, so it runs when a session opens or an old one rolls off the tail --
    about once a day -- rather than once a minute.
    """

    dates = frame["timestamp"].dt.date
    key = (dates.iloc[0], dates.iloc[-1], int(dates.nunique()))
    if cache.cpr_days_key == key:
        return
    cache.cpr_days = _live_day_ladder(frame)
    cache.cpr_days_key = key


def _chart_state_block(cache: _DashboardChartCache) -> dict:
    """The small per-poll block. No frame, no arrays -- just what moves."""

    return {
        "state": "OK" if cache.series else "NO_DATA",
        "series_version": cache.series_version,
        "last_bar": cache.last_bar,
        "last_bar_5m": cache.forming_5m,
        "bars": len(cache.series),
        "bars_5m": len(cache.series_5m),
    }


def _dashboard_chart_instruments() -> tuple[str, ...]:
    """Instruments the chart offers, primary first.

    The primary always. The secondary only when it is switched on, so with the
    knob off the document, the publisher and the page all look exactly as they
    did before a second instrument existed.
    """

    if DASHBOARD_BANKNIFTY_ENABLED:
        return (PRIMARY_INSTRUMENT, SECONDARY_INSTRUMENT)
    return (PRIMARY_INSTRUMENT,)


def _dashboard_history_instruments() -> dict[str, Path]:
    """Which instruments' back-history to load, and from where.

    The primary always; the secondary only when the chart is actually offering
    it, because the second file costs another ~29 seconds and ~63 MB of RSS and
    an operator who will not look at it should not pay for it.
    """

    wanted = [PRIMARY_INSTRUMENT]
    if DASHBOARD_BANKNIFTY_ENABLED:
        wanted.append(SECONDARY_INSTRUMENT)
    return {name: DASHBOARD_HISTORY_CSVS[name] for name in wanted}


def _dashboard_history_pages() -> dict[str, bytes]:
    """Read each history CSV and render its pages, ready for the transport.

    Runs ONCE, on the dashboard's own builder thread, after the first live
    payload is already on screen. Nothing here touches the market-data store, a
    worker, the broker or the session state -- it opens files -- so the
    dashboard's safety contract is untouched by it.

    The resampler is the strategies' OWN `resample_ohlc_from_1m`, the same
    object the live chart uses. Two resamplers would eventually disagree about a
    bucket boundary and the chart would show a seam exactly where history meets
    the live session.

    The PRIMARY instrument is loaded first, so its scroll-back is ready at the
    measured ~29.5 seconds exactly as it was before a second instrument existed;
    the secondary's pages land after. One instrument's missing or unreadable CSV
    costs only that instrument's scroll-back.
    """

    pages: dict[str, bytes] = {}
    for instrument, path in _dashboard_history_instruments().items():
        history = dashboard_history.build_history(
            path=path,
            renderer=dashboard_snapshot.render_document_bytes,
            resample=_DASHBOARD_CHART_DEPS.resample,
            higher_timeframe_minutes=_DASHBOARD_HIGHER_TIMEFRAME_MINUTES,
            stochastic_fn=_DASHBOARD_CHART_DEPS.stochastic_fn,
            stochastic_settings={
                "k_period": _DASHBOARD_CHART_DEPS.k_period,
                "d_period": _DASHBOARD_CHART_DEPS.d_period,
                "smooth_k": _DASHBOARD_CHART_DEPS.smooth_k,
            },
        )
        if not history.available:
            logger.info(
                "Monitoring dashboard %s chart history unavailable (%s); that "
                "instrument shows the live session only. Run `python algo.py "
                "fetch-data --index %s` to populate it.",
                instrument,
                history.unavailable_reason,
                instrument.lower(),
            )
            continue

        # What actually loaded, not just how many pages: the date range is the
        # part an operator can check against what they expected to download.
        logger.info(
            "Monitoring dashboard %s chart history ready: %s.",
            instrument,
            history.describe(),
        )
        pages.update(dashboard_history.page_map(history, instrument=instrument))
    return pages


def _dashboard_chart_series(
    cache: _DashboardChartCache,
    deps: _DashboardChartDeps = _DASHBOARD_CHART_DEPS,
    instrument: str = PRIMARY_INSTRUMENT,
) -> dict:
    """The full `/api/chart` payload: both timeframes, their indicators, and CPR.

    Read straight out of the cache the state document already filled, so this
    touches neither the store nor its lock. The builder thread calls it only
    when `series_version` has moved -- once a minute rather than once a poll.

    BOTH timeframes ride in one payload on purpose: the toggle then switches
    instantly from data the browser already holds, so it has no way to fail,
    and the transport keeps its single publisher slot and zero-argument
    builder.
    """

    timeframes = {
        "1": dashboard_indicators.timeframe_block(
            minutes=1,
            bars=cache.series,
            vwap=cache.vwap,
            stoch_k=cache.stoch_k,
            stoch_d=cache.stoch_d,
        ),
        str(_DASHBOARD_HIGHER_TIMEFRAME_MINUTES): dashboard_indicators.timeframe_block(
            minutes=_DASHBOARD_HIGHER_TIMEFRAME_MINUTES,
            bars=cache.series_5m,
            vwap=cache.vwap_5m,
            stoch_k=cache.stoch_k_5m,
            stoch_d=cache.stoch_d_5m,
            forming_from=(cache.forming_5m or {}).get("time"),
        ),
    }
    return dashboard_indicators.chart_document(
        series_version=cache.series_version,
        instrument=instrument,
        timeframes=timeframes,
        cpr=cache.cpr,
        cpr_days=cache.cpr_days,
        vwap_is_proxy=cache.vwap_is_proxy,
        stochastic_settings={
            "k_period": deps.k_period,
            "d_period": deps.d_period,
            "smooth_k": deps.smooth_k,
        },
    )


def _dashboard_feed_view(store: SharedMarketDataStore) -> dict:
    """Feed freshness, derived only from observation.

    Deliberately NOT `market_data_health.snapshot()`: that call mutates the
    healthy-streak and unhealthy-since fields feeding the liquidation clock,
    so a dashboard polling it could pull a real risk decision earlier. These
    numbers are read from the published snapshot's own timestamps instead, and
    influence nothing.
    """

    spot = store.get_ltp_by_secid(NIFTY_INDEX_EXCHANGE_SEGMENT, NIFTY_INDEX_SECURITY_ID, fallback=0.0)
    view: dict = {
        "source": MARKET_DATA_SOURCE,
        "spot": round(float(spot), 2) if spot > 0 else None,
        "newest_bar": None,
        "fetch_age_seconds": None,
    }
    meta = store.peek_snapshot_meta("1")
    if meta is not None:
        _signature, source_candle_ts, fetched_at = meta
        if source_candle_ts is not None:
            view["newest_bar"] = pd.Timestamp(source_candle_ts).strftime("%H:%M")
        # `fetched_at` is the timezone-aware exchange clock, so the
        # comparison is made aware too rather than assuming the host runs on
        # IST. Purely a display number; nothing gates on it.
        reference = _ist_now() if fetched_at.tzinfo is not None else datetime.now()
        view["fetch_age_seconds"] = round(max(0.0, (reference - fetched_at).total_seconds()), 1)
    return view


def _dashboard_leg_views(position: object, store: SharedMarketDataStore) -> list[dict]:
    """One row per option leg, with a cached mark and its staleness.

    Legs are discovered by the same `<prefix>security_id` naming convention
    `_position_leg_marks` uses, so this covers the single-leg family
    (`option_*`) and the hedged pairs (`main_*` / `hedge_*`) without knowing
    either shape.

    Staleness is measured with the store's existing public API rather than a
    new accessor: the same read with and without `max_age_seconds` differs
    exactly when a price is cached but old.
    """

    attributes = getattr(position, "__dict__", {}) or {}
    legs: list[dict] = []
    for name, security_id in attributes.items():
        if not name.endswith("security_id") or not isinstance(security_id, int):
            continue
        if security_id <= 0:
            continue
        prefix = name[: -len("security_id")]
        segment = str(attributes.get(f"{prefix}exchange_segment", "") or "")
        if not segment:
            continue
        label = prefix.rstrip("_") or "leg"
        ltp = store.get_ltp_by_secid(segment, int(security_id), fallback=0.0)
        fresh = store.get_ltp_by_secid(
            segment,
            int(security_id),
            fallback=0.0,
            max_age_seconds=DASHBOARD_STALE_MARK_SECONDS,
        )
        legs.append(
            {
                "label": label,
                # The hedged shapes name their legs `main_symbol`/`hedge_symbol`;
                # the single-leg family just has `symbol` beside `option_*`.
                "symbol": str(attributes.get(f"{prefix}symbol", "") or attributes.get("symbol", "") or ""),
                "side": str(attributes.get(f"{prefix}side", "") or attributes.get("option_opening_side", "") or ""),
                "right": str(attributes.get(f"{prefix}right", "") or ""),
                "strike": float(attributes.get(f"{prefix}strike", 0.0) or 0.0),
                "quantity": int(attributes.get(f"{prefix}quantity", attributes.get("quantity", 0)) or 0),
                "entry_price": float(
                    attributes.get(f"{prefix}entry_price", 0.0) or attributes.get("entry_trade_price", 0.0) or 0.0
                ),
                "entry_price_quality": str(
                    attributes.get(f"{prefix}entry_price_quality", "")
                    or attributes.get("entry_price_quality", "")
                    or ""
                ),
                "ltp": round(float(ltp), 2) if ltp > 0 else None,
                "stale_mark": bool(ltp > 0 and fresh <= 0),
            }
        )
    # The primary leg must lead, because the page shows `legs[0]` on the
    # parent row and indents the rest: a hedged pair headed by its HEDGE would
    # read as the wrong trade at a glance.
    order = {"option": 0, "main": 1, "hedge": 2}
    legs.sort(key=lambda leg: (order.get(str(leg["label"]), 9), str(leg["label"])))
    return legs


def _dashboard_position_view(
    strategy: str,
    slot: str,
    position: object,
    store: SharedMarketDataStore,
    ledger: dashboard_snapshot.TradeLedger,
) -> dict:
    """One open position, ready to render.

    Entry time is looked up in the trade ledger by symbol set -- the event
    stream is the only place a single-leg entry's clock time was ever recorded
    for positions opened before `PaperPosition.entry_timestamp` existed -- and
    falls back to the position's own field, then to nothing at all. It is
    never inferred from anything else.
    """

    legs = _dashboard_leg_views(position, store)
    marks = {leg["label"]: leg["ltp"] for leg in legs if leg["ltp"] is not None}
    unrealized = _position_unrealized_pnl(position, marks)

    symbols = frozenset(str(leg["symbol"]).strip().upper() for leg in legs if str(leg["symbol"]).strip())
    entry_time, exit_failed = dashboard_snapshot.entry_time_for(ledger, strategy, symbols)
    if entry_time is None:
        # Fallback for a position the event stream cannot account for -- one
        # resumed from a previous process, most plausibly.
        own_stamp = getattr(position, "entry_timestamp", None)
        if isinstance(own_stamp, datetime):
            entry_time = own_stamp.strftime("%H:%M:%S")

    indeterminate = any(
        getattr(position, attribute, None) is not None
        and getattr(getattr(position, attribute), "exposure_indeterminate", False)
        for attribute in ("live_leg", "main_live_leg", "hedge_live_leg")
    )

    flags = []
    if indeterminate:
        flags.append("INDETERMINATE")
    if exit_failed:
        flags.append("EXIT FAILED - STILL OPEN")
    if any(leg["stale_mark"] for leg in legs):
        flags.append("STALE MARK")

    return {
        "slot": slot,
        "direction": str(getattr(position, "direction", "") or ""),
        "quantity": int(getattr(position, "quantity", 0) or 0) or sum(int(leg["quantity"]) for leg in legs),
        "entry_time": entry_time,
        "unrealized_pnl": unrealized,
        "legs": legs,
        "flags": flags,
    }


def _dashboard_worker_view(
    worker: BasePaperStrategyWorker,
    store: SharedMarketDataStore,
    ledger: dashboard_snapshot.TradeLedger,
) -> dict:
    """One strategy's counters plus every position it currently owns."""

    strategy = str(getattr(worker, "strategy_name", type(worker).__name__))
    view: dict = {
        "strategy": strategy,
        "snapshot_valid": True,
        "completed_trades": int(getattr(worker, "completed_trades", 0) or 0),
        "realized_pnl": round(float(getattr(worker, "realized_pnl", 0.0) or 0.0), 2),
        "live_trading": bool(getattr(worker, "live_trading", False)),
        "positions": [],
    }
    # The dashboard toggle's state (ADR-0021): a lock-guarded copy, no calls out.
    slot = getattr(worker, "live_mode_slot", None)
    if isinstance(slot, LiveModeSlot):
        view.update(slot.view())
    try:
        view["mode"] = worker.session_execution_mode()
    except Exception:  # noqa: BLE001 - reporting only
        view["mode"] = "PAPER"

    for slot, position in _worker_owned_positions(worker):
        try:
            view["positions"].append(_dashboard_position_view(strategy, str(slot), position, store, ledger))
        except Exception:  # noqa: BLE001 - one odd position must not blind the rest
            view["snapshot_valid"] = False
            logger.debug(
                "Could not render %s position %s for the dashboard.",
                strategy,
                slot,
                exc_info=True,
            )
    return view


def _dashboard_session_view(workers: Sequence[BasePaperStrategyWorker]) -> dict:
    """Header facts that do not change during a session."""

    now = datetime.now()
    return {
        "date": now.strftime("%Y-%m-%d"),
        "clock": now.strftime("%H:%M:%S"),
        "phase": _dashboard_session_phase(now),
        "workers": len(workers),
        "session_state_enabled": SESSION_STATE_ENABLED,
        "market_data_source": MARKET_DATA_SOURCE,
        # Read off the workers rather than the env switch, because a strategy
        # trades live only when the GLOBAL gate and its own gate are both on.
        # This badge must reflect what is actually armed, not what is allowed.
        "any_live": any(bool(getattr(worker, "live_trading", False)) for worker in workers),
        "live_broker": LIVE_BROKER,
    }


def _dashboard_session_phase(now: datetime) -> str:
    """PRE_OPEN / OPEN / CLOSED, so empty tables can explain themselves."""

    clock = now.time()
    if clock < dt_time(9, 15):
        return "PRE_OPEN"
    if clock <= dt_time(15, 30):
        return "OPEN"
    return "CLOSED"


def _dashboard_document(
    workers: Sequence[BasePaperStrategyWorker],
    store: SharedMarketDataStore,
    sink: Any,
    chart_caches: Mapping[str, _DashboardChartCache],
) -> dict:
    """Build the whole `/api/state` document. Runs on the builder thread only.

    `chart_caches` is one cache per instrument the chart offers. Each is
    refreshed here and contributes its own small state block, so the page can
    tell which instrument has a new minute without fetching either candle array.
    """

    ledger = dashboard_snapshot.pair_trade_events(sink.events() if sink is not None else [])
    worker_views = [_dashboard_worker_view(worker, store, ledger) for worker in workers]
    return dashboard_snapshot.build_dashboard_document(
        dashboard_snapshot.DocumentInputs(
            generated_at=datetime.now().strftime("%H:%M:%S"),
            version=0,  # the builder thread stamps the real one
            poll_seconds=DASHBOARD_REFRESH_SECONDS,
            session=_dashboard_session_view(workers),
            worker_views=worker_views,
            ledger=ledger,
            chart={
                instrument: _dashboard_chart_payload(store, cache, instrument=instrument)
                for instrument, cache in chart_caches.items()
            },
            feed=_dashboard_feed_view(store),
        )
    )


def _restore_session_bookkeeping(
    workers: Sequence[BasePaperStrategyWorker],
    state: dict | None,
) -> int:
    """Restore today's realized P&L independently of position recovery.

    Exposure and bookkeeping answer different questions.  The broker remains
    authoritative for live exposure, and only explicitly eligible paper
    positions may resume, but every worker must inherit losses already realized
    today so a process restart cannot grant it a fresh max-loss budget.

    Event-derived ``recorded_pnl`` / ``recorded_trades`` values are preferred
    because they are flushed on every exit.  The slower worker snapshot is only
    a fallback for an older record that has no event roll-up.
    """

    if not isinstance(state, dict):
        return 0
    if int(state.get("schema_version", -1)) != SESSION_STATE_SCHEMA_VERSION:
        return 0
    if str(state.get("session_date", "")) != datetime.now(IST_TIMEZONE).date().isoformat():
        return 0
    strategies = state.get("strategies")
    if not isinstance(strategies, dict):
        return 0

    restored = 0
    for worker in workers:
        entry = strategies.get(worker.strategy_name)
        if not isinstance(entry, dict):
            continue
        pnl_raw = entry.get("recorded_pnl", entry.get("realized_pnl"))
        trades_raw = entry.get("recorded_trades", entry.get("completed_trades"))
        if not isinstance(pnl_raw, int | float) or not math.isfinite(float(pnl_raw)):
            continue
        if not isinstance(trades_raw, int | float) or int(trades_raw) < 0:
            continue
        worker.realized_pnl = float(pnl_raw)
        worker.completed_trades = int(trades_raw)
        restored += 1
        logger.warning(
            "RESTORED %s same-day bookkeeping | RealizedPnL=%.2f Trades=%d | "
            "position recovery remains a separate safety decision.",
            worker.strategy_name,
            worker.realized_pnl,
            worker.completed_trades,
        )
    return restored


def _resume_open_positions(
    workers: Sequence[BasePaperStrategyWorker],
    state_source: dict | str,
) -> int:
    """Restore yesterday's-crash state into today's flat workers. Opt-in.

    This is what makes a hung machine recoverable rather than merely auditable:
    the state file preserves each open position's ENTRY PRICE and its last
    known mark, so a restored worker can keep managing the same stop and target
    instead of starting flat and abandoning the trade.

    Every one of these must hold before anything is restored:

    * `SESSION_STATE_RESUME_ENABLED` is on (default off);
    * the file is from TODAY and its session did not end cleanly -- both
      enforced inside `resumable_open_positions`;
    * the strategy traded PAPER in the recorded session AND is not live-enabled
      in THIS one. In live trading the broker account is the authority on open
      exposure and the runner reconciles against it at startup; restoring a
      position from a file could contradict that reconciliation; and
    * the record is a single-leg `PaperPosition`. Hedged and agent-specific
      shapes carry per-leg broker state that this file deliberately does not
      persist, so they are reported and skipped rather than half-restored.

    Returns the number of positions actually restored.
    """
    state = state_source if isinstance(state_source, dict) else load_session_state(state_source)
    if state is None:
        return 0
    # Bookkeeping is always safe to recover and must not depend on whether any
    # exposure record below is eligible.  This is intentionally idempotent.
    _restore_session_bookkeeping(workers, state)
    candidates = resumable_open_positions(
        state,
        session_date=datetime.now(IST_TIMEZONE).date(),
        allow_live=False,
    )
    if not candidates:
        return 0

    restored = 0
    workers_by_name = {worker.strategy_name: worker for worker in workers}
    for strategy, record in candidates.items():
        if strategy == "BTST":
            # BTST's overnight book is its ONLY restore path, so the two can
            # never both restore (and double) the same carried leg.
            logger.info("NOT resuming BTST from session state: its overnight book is its only restore path.")
            continue
        worker = workers_by_name.get(strategy)
        if worker is None:
            logger.warning(
                "Session state holds an open %s position, but that strategy is not "
                "running this session; NOT restoring it.",
                strategy,
            )
            continue
        if worker.live_trading:
            logger.warning(
                "NOT restoring %s from session state: it is LIVE-enabled this session, "
                "so the broker account -- not this file -- decides what is open.",
                strategy,
            )
            continue
        position_type = str(record.get("position_type", ""))
        if position_type != "PaperPosition":
            logger.warning(
                "NOT restoring %s from session state: position shape %s is not supported "
                "by resume (single-leg PaperPosition only). Square it off manually.",
                strategy,
                position_type or "UNKNOWN",
            )
            continue
        try:
            worker.pos = _paper_position_from_record(record)
            worker.store.register_option_subscription(
                OptionSubscription(
                    security_id=worker.pos.option_security_id,
                    exchange_segment=worker.pos.option_exchange_segment,
                    trading_symbol=worker.pos.symbol,
                    right=worker.pos.option_right,
                    strike=worker.pos.option_strike,
                    expiry=worker.pos.option_expiry,
                ),
                owner_id=worker._execution_owner_id,
            )
            restored += 1
            logger.warning(
                "RESUMED %s from session state | %s %s | Qty=%s | EntryOptPx=%.2f | "
                "LastMark=%s | Stop=%.2f | Target=%.2f | carried RealizedPnL=%.2f over %d trades.",
                strategy,
                worker.pos.direction,
                worker.pos.symbol,
                worker.pos.quantity,
                worker.pos.entry_trade_price,
                record.get("last_mark_ltp", "NA"),
                worker.pos.stop_underlying,
                worker.pos.target_underlying,
                worker.realized_pnl,
                worker.completed_trades,
            )
        except Exception:  # noqa: BLE001 - a bad record must leave the worker flat
            worker.pos = PaperPosition()
            logger.exception(
                "Could not restore %s from session state; it starts FLAT. If a real "
                "position is open, square it off manually.",
                strategy,
            )
    return restored


def _paper_position_from_record(record: dict) -> PaperPosition:
    """Rebuild a single-leg PaperPosition from its persisted record.

    Raises if the record is missing anything the position cannot function
    without -- the caller treats that as "start flat" rather than resuming a
    half-populated trade whose stop or size would be wrong. Records created
    before side-aware execution did not contain ``option_opening_side`` and are
    therefore interpreted as BUY, the only single-leg behavior that existed at
    that time. Live exposure is still never restored from this file.
    """
    expiry_raw = record.get("option_expiry")
    expiry = date.fromisoformat(str(expiry_raw)) if expiry_raw else None
    direction = str(record.get("direction", "")).strip().upper()
    symbol = str(record.get("symbol", "")).strip()
    quantity = int(record.get("quantity", 0) or 0)
    entry_trade_price = float(record.get("entry_trade_price", 0.0) or 0.0)
    entry_underlying = float(record.get("entry_underlying", 0.0) or 0.0)
    stop_underlying = float(record.get("stop_underlying", 0.0) or 0.0)
    target_underlying = float(record.get("target_underlying", 0.0) or 0.0)
    security_id = int(record.get("option_security_id", 0) or 0)
    exchange_segment = str(record.get("option_exchange_segment", "")).strip()
    option_right = str(record.get("option_right", "")).strip().upper()
    option_strike = float(record.get("option_strike", 0.0) or 0.0)
    option_lot_size = int(record.get("option_lot_size", 0) or 0)
    option_opening_side = str(record.get("option_opening_side", "BUY") or "BUY").strip().upper()

    # Single-leg direction is LONG/SHORT: that is what every `enter_position`
    # caller writes (BULLISH/BEARISH belongs to the hedged-puts positions, which
    # resume refuses earlier). A stop or target of 0.0 means the worker does not
    # use one -- Renko and Heikin-Ashi enter with neither, Supertrend with no
    # target -- so 0.0 is restored as-is; only a negative or non-finite level is
    # corrupt. Until 25 Nov 2026 this demanded BULLISH/BEARISH and positive
    # levels, so no real single-leg position could ever be resumed.
    missing_or_invalid = (
        direction not in {"LONG", "SHORT"}
        or not symbol
        or quantity <= 0
        or entry_trade_price <= 0
        or entry_underlying <= 0
        or not math.isfinite(stop_underlying)
        or not math.isfinite(target_underlying)
        or stop_underlying < 0
        or target_underlying < 0
        or security_id <= 0
        or not exchange_segment
        or option_right not in {"CE", "PE"}
        or option_strike <= 0
        or expiry is None
        or option_lot_size <= 0
        or quantity % option_lot_size != 0
        or option_opening_side not in {"BUY", "SELL"}
    )
    # Direction and option right form a different valid pair for bought versus
    # sold premium. This matrix rejects a corrupted record instead of guessing
    # whether BULLISH+PE means a short put or a mismatched bought contract.
    direction_contract_mismatch = (
        option_opening_side == "BUY"
        and ((direction == "LONG" and option_right != "CE") or (direction == "SHORT" and option_right != "PE"))
    ) or (
        option_opening_side == "SELL"
        and ((direction == "LONG" and option_right != "PE") or (direction == "SHORT" and option_right != "CE"))
    )
    # Each level that IS set must sit on its own side of the entry.
    stop_set = stop_underlying > 0
    target_set = target_underlying > 0
    invalid_geometry = (
        direction == "LONG"
        and (
            (stop_set and not stop_underlying < entry_underlying)
            or (target_set and not entry_underlying < target_underlying)
        )
    ) or (
        direction == "SHORT"
        and (
            (stop_set and not entry_underlying < stop_underlying)
            or (target_set and not target_underlying < entry_underlying)
        )
    )
    if missing_or_invalid or direction_contract_mismatch or invalid_geometry:
        raise ValueError(
            "incomplete or unsafe persisted position "
            f"(direction={direction!r}, symbol={symbol!r}, quantity={quantity}, "
            f"entry_trade_price={entry_trade_price}, entry_underlying={entry_underlying}, "
            f"stop={stop_underlying}, target={target_underlying}, "
            f"security_id={security_id}, segment={exchange_segment!r}, "
            f"right={option_right!r}, strike={option_strike}, expiry={expiry}, "
            f"lot_size={option_lot_size}, opening_side={option_opening_side!r})"
        )
    return PaperPosition(
        active=True,
        direction=direction,
        symbol=symbol,
        quantity=quantity,
        entry_order_id=str(record.get("entry_order_id", "")),
        entry_underlying=entry_underlying,
        stop_underlying=stop_underlying,
        target_underlying=target_underlying,
        rr_armed=bool(record.get("rr_armed", False)),
        trailing_active=bool(record.get("trailing_active", False)),
        pending_trailing_exit=bool(record.get("pending_trailing_exit", False)),
        bars_in_trade=int(record.get("bars_in_trade", 0) or 0),
        entry_trade_price=entry_trade_price,
        entry_price_quality=str(record.get("entry_price_quality", "UNKNOWN")),
        # Optional and non-validating on purpose: a record from before this
        # field existed resumes fine and simply reports no entry time.
        entry_timestamp=_parse_naive_timestamp(record.get("entry_timestamp")),
        option_security_id=security_id,
        option_exchange_segment=exchange_segment,
        option_right=option_right,
        option_strike=option_strike,
        option_expiry=expiry,
        option_lot_size=option_lot_size,
        option_opening_side=option_opening_side,
        # Never restored: broker exposure is not this file's to assert, and
        # resume is paper-only anyway (see the module docstring).
        live_leg=None,
    )


# Export EVERY name, underscored helpers and imports included, so the root
# facade's `from trading_runtime.<module> import *` recreates the old
# single-module namespace (see nifty_multi_strategy_master.py).
__all__ = [name for name in globals() if not name.startswith("__")]
