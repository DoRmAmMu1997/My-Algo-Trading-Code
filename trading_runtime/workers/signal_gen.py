"""Factory-built ATM workers, and the optional SL Hunting AI worker.

`_build_signal_gen_worker_class` turns a signal module into an ATM single-leg
worker class without a hand-written subclass per strategy. `SIGNAL_GEN_WORKERS`
lists the 13 TradingBot ports plus Regime Adaptive, and `STRATEGY_ENV_PREFIX`
maps every strategy name to its `<PREFIX>_*` env namespace.

`SLHuntingAIWorker` is the optional, LLM-driven Claude agent. It and its
`SL_HUNTING_*` settings exist only when `SL_HUNTING_ENABLED` loaded its
modules; otherwise the name is `None`, which is why the live gate looks those
settings up by name (see `runner/live.py::_runtime_setting`).
"""

from __future__ import annotations

import math
import threading
import time
from dataclasses import replace
from datetime import date, datetime
from typing import Any

from ..config import (
    BANKNIFTY_INDEX_EXCHANGE_SEGMENT,
    BANKNIFTY_INDEX_INSTRUMENT_TYPE,
    BANKNIFTY_INDEX_SECURITY_ID,
    BOLLINGER_BANDS_CONFIG,
    BOLLINGER_BANDS_LOGIC,
    INSTRUMENT_MASTER_GLOB,
    INTRADAY_LOOKBACK_DAYS,
    KELTNER_SQUEEZE_CONFIG,
    KELTNER_SQUEEZE_LOGIC,
    LIVE_BROKER,
    MARKET_DATA_LTP_WAIT_SECONDS,
    MEAN_REVERSION_ZSCORE_CONFIG,
    MEAN_REVERSION_ZSCORE_LOGIC,
    ML_ENSEMBLE_CONFIG,
    ML_ENSEMBLE_LOGIC,
    MULTI_TIMEFRAME_CONFIG,
    MULTI_TIMEFRAME_LOGIC,
    NIFTY_INDEX_EXCHANGE_SEGMENT,
    NIFTY_INDEX_INSTRUMENT_TYPE,
    NIFTY_INDEX_SECURITY_ID,
    OPENING_RANGE_BREAKOUT_CONFIG,
    OPENING_RANGE_BREAKOUT_LOGIC,
    PARABOLIC_SAR_CONFIG,
    PARABOLIC_SAR_LOGIC,
    REGIME_ADAPTIVE_CONFIG,
    REGIME_ADAPTIVE_LOGIC,
    ROOT_DIR,
    RSI_DIVERGENCE_CONFIG,
    RSI_DIVERGENCE_LOGIC,
    RSI_REVERSAL_CONFIG,
    RSI_REVERSAL_LOGIC,
    SL_HUNTING_AGENT_MODULE,
    SL_HUNTING_AVAILABLE,
    SL_HUNTING_DIR,
    SL_HUNTING_EXECUTOR_MODULE,
    SL_HUNTING_INDICATOR_CONFIG,
    SL_HUNTING_INDICATORS_MODULE,
    SL_HUNTING_JOURNAL_MODULE,
    SL_HUNTING_LESSONS_MODULE,
    SMA_CROSSOVER_CONFIG,
    SMA_CROSSOVER_LOGIC,
    STOCHASTIC_CONFIG,
    STOCHASTIC_LOGIC,
    SUPERTREND_PORT_CONFIG,
    SUPERTREND_PORT_LOGIC,
    VOLATILITY_BREAKOUT_CONFIG,
    VOLATILITY_BREAKOUT_LOGIC,
    LiveLegState,
    OrderStatus,
    SizingDecision,
    _env_bool,
    _env_float,
    _env_int,
    _env_str,
    _scaled_float,
    _scaled_int,
    _strategy_size_multiplier,
    load_module,
    pd,
)
from ..market_data import (
    _DEFAULT_MAX_SPREAD_PCT,
    _DEFAULT_MIN_LIQUIDITY_SCORE,
    COACH_ELIGIBLE_PRICE_QUALITIES,
    IST_TIMEZONE,
    PRICE_QUALITY_PAPER_FRESH_MARK,
    PRICE_QUALITY_UNKNOWN,
    OptionsContractResolver,
    OptionSubscription,
    PaperPosition,
    _ist_now,
    _safe_float,
    _should_open_bnf_mirror,
    _to_int_safe,
    is_after_time,
    resample_ohlc_from_1m,
)
from .atm import (
    AtmSingleLegStrategyWorker,
)


def _signal_gen_ops(prefix: str) -> dict:
    """
    Build one ported strategy's operational knobs from its env prefix.

    Returns the per-strategy poll cadence, resample timeframe, trading window,
    lot size, and daily max-loss cap. Every key is <PREFIX>_<NAME> in .env (e.g.
    SMA_CROSSOVER_POLL_SECONDS), so each strategy is tuned independently. The
    defaults are identical across all fourteen; only the prefix differs.

    `<PREFIX>_SIZE_MULTIPLIER` scales both size-bearing values here -- the lot
    count and the absolute daily max-loss cap. This single helper serves the 14
    ported strategies (the 13 TradingBot ports plus Regime Adaptive) AND the SL
    Hunting agent, so those 15 workers are scaled by these two lines. Capital
    and the loss PERCENTAGE stay unscaled; only their product carries the
    multiplier, so the cap grows exactly once.
    """
    starting_capital = _env_float(f"{prefix}_STARTING_CAPITAL", 600000.0)
    return {
        "poll_seconds": _env_int(f"{prefix}_POLL_SECONDS", 5),
        "derived_timeframe_minutes": _env_int(f"{prefix}_DERIVED_TIMEFRAME_MINUTES", 5),
        "trading_start_hour": _env_int(f"{prefix}_TRADING_START_HOUR", 9),
        "trading_start_minute": _env_int(f"{prefix}_TRADING_START_MINUTE", 25),
        "square_off_hour": _env_int(f"{prefix}_SQUARE_OFF_HOUR", 15),
        "square_off_minute": _env_int(f"{prefix}_SQUARE_OFF_MINUTE", 15),
        "lots": _scaled_int(prefix, f"{prefix}_LOTS", 1),
        "max_loss": (
            starting_capital * _env_float(f"{prefix}_DAILY_MAX_LOSS_PCT", 0.03) * _strategy_size_multiplier(prefix)
        ),
        # Bid/ask spread cap. NOT a size knob (it caps a market property, not our
        # exposure), so it reads through plain `_env_float` rather than
        # `_scaled_float`. The in-code default comes from `_DEFAULT_MAX_SPREAD_PCT`
        # so deleting the .env line cannot silently disarm the gate for a strategy
        # that ships with it on.
        "max_spread_pct": _env_float(f"{prefix}_MAX_SPREAD_PCT", _DEFAULT_MAX_SPREAD_PCT.get(prefix, 0.0)),
        "min_liquidity_score": _env_float(
            f"{prefix}_MIN_LIQUIDITY_SCORE", _DEFAULT_MIN_LIQUIDITY_SCORE.get(prefix, 0.0)
        ),
    }


def _build_signal_gen_worker_class(
    class_name: str,
    display_name: str,
    logic_module,
    engine_attr: str,
    build_attr: str,
    position_attr: str,
    config,
    env_prefix: str,
):
    """
    Return a concrete AtmSingleLegStrategyWorker subclass for one ported strategy.

    A "worker" is one trading thread. Every poll it does the same four steps via
    the base class: read the shared 1-min candles, build this strategy's frame,
    ask the strategy engine for a decision, and act on it (buy/sell an ATM option).
    All fourteen do those steps identically and differ only by which logic
    module/config/env-prefix they plug in - which is what this factory captures,
    so we avoid fourteen near-identical copy-pasted classes.

    Parameters:
    - class_name / display_name: the worker's Python class name and its log/UI name
      (display_name is what shows on Telegram, e.g. "SMA Crossover").
    - logic_module: the loaded strategy module (e.g. SMA_CROSSOVER_LOGIC).
    - engine_attr / build_attr / position_attr: names of the engine class, the
      indicator-builder function, and the position-context class inside that module.
    - config: the strategy's frozen indicator config object.
    - env_prefix: the .env namespace for this strategy's operational knobs
      (e.g. "SMA_CROSSOVER").
    """
    ops = _signal_gen_ops(env_prefix)

    class _SignalGenWorker(AtmSingleLegStrategyWorker):
        strategy_name = display_name
        timeframe = "1"
        poll_seconds = ops["poll_seconds"]
        lots = ops["lots"]
        max_loss = ops["max_loss"]
        trading_start_hour = ops["trading_start_hour"]
        trading_start_minute = ops["trading_start_minute"]
        square_off_hour = ops["square_off_hour"]
        square_off_minute = ops["square_off_minute"]
        derived_timeframe_minutes = ops["derived_timeframe_minutes"]
        max_spread_pct = ops["max_spread_pct"]
        min_liquidity_score = ops["min_liquidity_score"]

        def __init__(self, store, stop_event, broker):
            """Set up the shared worker machinery, then create this strategy's own signal engine.

            ``logic_module``, ``engine_attr`` and ``config`` come from the enclosing factory
            call, so every generated class builds the engine of its own strategy file.
            """
            super().__init__(store, stop_event, broker)
            self.signal_engine = getattr(logic_module, engine_attr)(config)

        def minimum_strategy_rows(self) -> int:
            """Return how many candles the engine needs before its first signal can be trusted."""
            # Each engine reports its own warm-up requirement.
            return self.signal_engine.minimum_history_bars()

        def build_strategy_frame(self, ohlc: pd.DataFrame) -> pd.DataFrame:
            """Turn raw 1-minute candles into the table this strategy reads.

            First group them into the strategy's own timeframe (5 minutes, say), then let
            the strategy file add its indicator columns.
            """
            ohlc_n = resample_ohlc_from_1m(ohlc, self.derived_timeframe_minutes)
            return getattr(logic_module, build_attr)(ohlc_n, config)

        def process_strategy_frame(self, strategy_frame: pd.DataFrame) -> None:
            """Ask the engine about the latest candle and act on its answer.

            While a position is open only an EXIT is obeyed. While flat, ENTER_LONG buys
            an ATM call (CE) and ENTER_SHORT buys an ATM put (PE).
            """
            # If we already hold a position, tell the engine about it so it only
            # checks EXIT rules (it will not open a second, overlapping trade).
            position_ctx = None
            if self.pos.active:
                position_ctx = getattr(logic_module, position_attr)(
                    direction=self.pos.direction,
                    entry_underlying=self.pos.entry_underlying,
                    stop_underlying=self.pos.stop_underlying,
                    target_underlying=self.pos.target_underlying,
                )

            # Ask the strategy engine what to do with the latest candle.
            decision = self.signal_engine.evaluate_candle(strategy_frame, position=position_ctx)

            # In a trade -> only honour an EXIT and then stop for this candle.
            if self.pos.active:
                if decision.action == "EXIT":
                    self.exit_position(decision.exit_reason or "SIGNAL_EXIT")
                return

            # Flat -> a LONG buys an ATM CE, a SHORT buys an ATM PE (see enter_position).
            if decision.action in ("ENTER_LONG", "ENTER_SHORT"):
                # Log WHY before acting. For most ports `reason` is a short rule
                # name, but for the Regime Adaptive router it also names the
                # branch that fired ("BREAKOUT_long" / "MEANREV_short"), which is
                # otherwise invisible: the entry line below records the option and
                # the levels, never which rule chose them. Without this you cannot
                # confirm from a session log that the router actually switched
                # branch as ADX crossed -- the one thing its porting notes ask you
                # to verify in paper.
                self.log.info(
                    "SIGNAL %s | %s | reason=%s | entry=%.2f stop=%.2f target=%.2f%s",
                    decision.action,
                    self.strategy_name,
                    getattr(decision, "reason", "") or "-",
                    _safe_float(decision.entry_underlying, 0.0),
                    _safe_float(decision.stop_underlying, 0.0),
                    _safe_float(getattr(decision, "target_underlying", 0.0), 0.0),
                    f" | {decision.debug}" if getattr(decision, "debug", None) else "",
                )
            if decision.action == "ENTER_LONG":
                self.enter_position(
                    "LONG",
                    decision.entry_underlying,
                    decision.stop_underlying,
                    target_underlying=decision.target_underlying,
                )
            elif decision.action == "ENTER_SHORT":
                self.enter_position(
                    "SHORT",
                    decision.entry_underlying,
                    decision.stop_underlying,
                    target_underlying=decision.target_underlying,
                )

    _SignalGenWorker.__name__ = class_name
    _SignalGenWorker.__qualname__ = class_name
    return _SignalGenWorker


# (class name, display/log name, logic module, engine attr, build attr,
#  position attr, config, env prefix)
_SIGNAL_GEN_WORKER_SPECS = [
    (
        "SMACrossoverWorker",
        "SMA Crossover",
        SMA_CROSSOVER_LOGIC,
        "SMACrossoverSignalEngine",
        "build_sma_crossover_with_indicators",
        "SMACrossoverPositionContext",
        SMA_CROSSOVER_CONFIG,
        "SMA_CROSSOVER",
    ),
    (
        "BollingerBandsWorker",
        "Bollinger Bands",
        BOLLINGER_BANDS_LOGIC,
        "BollingerBandsSignalEngine",
        "build_bollinger_bands_with_indicators",
        "BollingerBandsPositionContext",
        BOLLINGER_BANDS_CONFIG,
        "BOLLINGER_BANDS",
    ),
    (
        "KeltnerSqueezeWorker",
        "Keltner Squeeze",
        KELTNER_SQUEEZE_LOGIC,
        "KeltnerSqueezeSignalEngine",
        "build_keltner_squeeze_with_indicators",
        "KeltnerSqueezePositionContext",
        KELTNER_SQUEEZE_CONFIG,
        "KELTNER_SQUEEZE",
    ),
    (
        "MeanReversionZscoreWorker",
        "Mean Reversion Zscore",
        MEAN_REVERSION_ZSCORE_LOGIC,
        "MeanReversionZscoreSignalEngine",
        "build_mean_reversion_zscore_with_indicators",
        "MeanReversionZscorePositionContext",
        MEAN_REVERSION_ZSCORE_CONFIG,
        "MEAN_REVERSION_ZSCORE",
    ),
    (
        "MLEnsembleWorker",
        "ML Ensemble",
        ML_ENSEMBLE_LOGIC,
        "MLEnsembleSignalEngine",
        "build_ml_ensemble_with_indicators",
        "MLEnsemblePositionContext",
        ML_ENSEMBLE_CONFIG,
        "ML_ENSEMBLE",
    ),
    (
        "MultiTimeframeWorker",
        "Multi Timeframe",
        MULTI_TIMEFRAME_LOGIC,
        "MultiTimeframeSignalEngine",
        "build_multi_timeframe_with_indicators",
        "MultiTimeframePositionContext",
        MULTI_TIMEFRAME_CONFIG,
        "MULTI_TIMEFRAME",
    ),
    (
        "OpeningRangeBreakoutWorker",
        "Opening Range Breakout",
        OPENING_RANGE_BREAKOUT_LOGIC,
        "OpeningRangeBreakoutSignalEngine",
        "build_opening_range_breakout_with_indicators",
        "OpeningRangeBreakoutPositionContext",
        OPENING_RANGE_BREAKOUT_CONFIG,
        "OPENING_RANGE_BREAKOUT",
    ),
    (
        "ParabolicSARWorker",
        "Parabolic SAR",
        PARABOLIC_SAR_LOGIC,
        "ParabolicSARSignalEngine",
        "build_parabolic_sar_with_indicators",
        "ParabolicSARPositionContext",
        PARABOLIC_SAR_CONFIG,
        "PARABOLIC_SAR",
    ),
    (
        "RSIDivergenceWorker",
        "RSI Divergence",
        RSI_DIVERGENCE_LOGIC,
        "RSIDivergenceSignalEngine",
        "build_rsi_divergence_with_indicators",
        "RSIDivergencePositionContext",
        RSI_DIVERGENCE_CONFIG,
        "RSI_DIVERGENCE",
    ),
    (
        "RSIReversalWorker",
        "RSI Reversal",
        RSI_REVERSAL_LOGIC,
        "RSIReversalSignalEngine",
        "build_rsi_reversal_with_indicators",
        "RSIReversalPositionContext",
        RSI_REVERSAL_CONFIG,
        "RSI_REVERSAL",
    ),
    (
        "StochasticOscillatorWorker",
        "Stochastic Oscillator",
        STOCHASTIC_LOGIC,
        "StochasticOscillatorSignalEngine",
        "build_stochastic_oscillator_with_indicators",
        "StochasticOscillatorPositionContext",
        STOCHASTIC_CONFIG,
        "STOCHASTIC",
    ),
    (
        "SupertrendPortWorker",
        "Supertrend",
        SUPERTREND_PORT_LOGIC,
        "SupertrendSignalEngine",
        "build_supertrend_with_indicators",
        "SupertrendPositionContext",
        SUPERTREND_PORT_CONFIG,
        "SUPERTREND_PORT",
    ),
    (
        "VolatilityBreakoutWorker",
        "Volatility Breakout",
        VOLATILITY_BREAKOUT_LOGIC,
        "VolatilityBreakoutSignalEngine",
        "build_volatility_breakout_with_indicators",
        "VolatilityBreakoutPositionContext",
        VOLATILITY_BREAKOUT_CONFIG,
        "VOLATILITY_BREAKOUT",
    ),
    (
        "RegimeAdaptiveWorker",
        "Regime Adaptive",
        REGIME_ADAPTIVE_LOGIC,
        "RegimeAdaptiveSignalEngine",
        "build_regime_adaptive_with_indicators",
        "RegimeAdaptivePositionContext",
        REGIME_ADAPTIVE_CONFIG,
        "REGIME_ADAPTIVE",
    ),
]

# Concrete worker classes, ready to instantiate in main().
SIGNAL_GEN_WORKERS = [_build_signal_gen_worker_class(*spec) for spec in _SIGNAL_GEN_WORKER_SPECS]


# Links each strategy to the prefix used for ITS .env settings.
#
# Each strategy's knobs in .env share a prefix, e.g. Renko uses RENKO_LOTS,
# RENKO_MAX_LOSS, and (the one that matters here) RENKO_LIVE_TRADING. This dict
# answers "given a running worker, which prefix do I look up?" so we can find the
# right <PREFIX>_LIVE_TRADING flag for it. Key = the worker's strategy_name.
#
# The first 11 entries are typed out by hand (their strategy_name is set on the
# class); the 14 ported strategies are added automatically from their build
# specs (spec[1] is the name, spec[7] is the prefix) so the two lists can never
# drift out of sync.
STRATEGY_ENV_PREFIX = {
    "Renko": "RENKO",
    "EMA": "EMA",
    "HeikinAshi": "HEIKIN",
    "ProfitShooter": "PROFIT_SHOOTER",
    "Goldmine": "GOLDMINE",
    "MoneyMachine": "MONEY_MACHINE",
    "OpeningStrike": "OPENING_STRIKE",
    "CPR": "CPR",
    "CPRAlgo3": "CPR_ALGO3",
    "CPRAlgo4": "CPR_ALGO4",
    "CPR AI": "CPR_AI",
    "SupertrendBullish": "BULLISH",
    "DonchianBearish": "BEARISH",
    "Delta20Hedged": "DELTA20",
    "LongStrangle": "STRANGLE",
    "ShortStraddleVWAP": "SHORT_STRADDLE",
    # Optional overnight option buyer; constructed only when BTST_ENABLED=true.
    "BTST": "BTST",
    # Optional multi-day futures worker (paper only); built only when EMA_SWING_ENABLED=true.
    "EMASwing": "EMA_SWING",
    **{spec[1]: spec[7] for spec in _SIGNAL_GEN_WORKER_SPECS},
}


# -----------------------------------------------------------------------------
# SL Hunting AI Agent worker (optional, LLM brain)
# -----------------------------------------------------------------------------
# Unlike the deterministic ATM workers above, this one asks a Claude agent for a
# decision once per completed N-min bar. The agent ACTS by calling its single
# env-selected order tool, which routes through a MasterWorkerExecutor back into
# this worker's own safe enter_position / exit_position -- so paper-vs-live, the
# broker choice (LIVE_BROKER), max-loss, square-off and Telegram all behave
# exactly like every other strategy. Defined only when the optional agent loaded;
# otherwise SLHuntingAIWorker stays None and main() simply skips it.
SLHuntingAIWorker: Any = None
if SL_HUNTING_AVAILABLE:
    _sl_hunting_ops = _signal_gen_ops("SL_HUNTING")
    # Dynamic position sizing: the NIFTY leg never exceeds the configured risk
    # budget. The agent does NOT choose lots; the runner floors affordable lots
    # from the agent's underlying stop distance and caps them at MAX_LOTS.
    # Both scale with SL_HUNTING_SIZE_MULTIPLIER. NOTE: the BankNIFTY mirror
    # below already roughly DOUBLES the basket's rupee risk beyond this budget,
    # so a multiplier of M leaves the basket at roughly 2*M times the single-leg
    # budget. The daily max-loss kill-switch (also scaled) still caps the day.
    SL_HUNTING_RISK_BUDGET = _scaled_float("SL_HUNTING", "SL_HUNTING_RISK_BUDGET", 2500.0)
    SL_HUNTING_MAX_LOTS = _scaled_int("SL_HUNTING", "SL_HUNTING_MAX_LOTS", 5)
    # BankNIFTY mirror (Intraday Hunter style): every NIFTY entry is mirrored
    # with the SAME lot count on the BankNIFTY ATM option of the CURRENT
    # BankNIFTY monthly expiry (rolling forward inside its final week -- see
    # the knob below), entered and exited together as ONE basket. The mirror is
    # mechanical -- the agent does not choose it -- and NOTE: it roughly doubles
    # the basket's rupee risk beyond SL_HUNTING_RISK_BUDGET (operator-accepted;
    # the daily max-loss kill-switch still caps the day). Fail-soft: any mirror
    # problem only skips the mirror, never the NIFTY leg.
    SL_HUNTING_BNF_MIRROR = _env_bool("SL_HUNTING_BNF_MIRROR", True)
    # Mirror expiry rule (BNF-001 + BNF-002): BankNIFTY lists only MONTHLY
    # series, so the ATM family's "next-next" rule would put an intraday mirror
    # in the SECOND month out. The mirror therefore ALWAYS trades the NEAREST
    # monthly expiry and NEVER rolls to the next month -- Kotak rejects MIS
    # (intraday) orders on next-month contracts, which silently killed the live
    # mirror leg over and over (operator finding, 2026-07-23).
    #
    # Expiry week is instead handled on the STRIKE axis: once fewer than
    # ..._ROLLOVER_DAYS remain to that nearest expiry, the mirror buys a
    # ..._NEAR_EXPIRY_ITM_STEPS-deep IN-THE-MONEY strike instead of the ATM one.
    # A deep-ITM contract is mostly intrinsic value, so it tracks BankNIFTY
    # closely instead of bleeding the near-expiry ATM time premium.
    #
    # NOTE the retained key name: "_ROLLOVER_DAYS" no longer rolls anything, it
    # is purely the days-to-expiry threshold at which the mirror switches to ITM
    # strikes. The name is kept so existing .env files keep working.
    SL_HUNTING_BNF_MIRROR_ROLLOVER_DAYS = _env_int("SL_HUNTING_BNF_MIRROR_ROLLOVER_DAYS", 7)
    SL_HUNTING_BNF_MIRROR_NEAR_EXPIRY_ITM_STEPS = _env_int("SL_HUNTING_BNF_MIRROR_NEAR_EXPIRY_ITM_STEPS", 4)
    # Post-exit re-entry cooldown (SLH-005). Once a close leaves the WHOLE
    # NIFTY/BankNIFTY basket flat, the agent's order tool REFUSES a new entry
    # for this many minutes. A lone or partly closed leg does not start it.
    # The prompt already carries
    # a judgement-based POST-EXIT RE-ENTRY GATE, but the live journal showed the
    # agent talking past it twice (23 and 27 Jul 2026) by relabelling the same
    # price structure as a fresh setup -- so the time arm is enforced in code,
    # where it cannot be reasoned away.
    #
    # Why 5 and not the prompt's older "~15 bars": replaying both journals, a
    # 5-minute floor blocks exactly the losing snap-backs while a 15-minute one
    # would ALSO have blocked 27 Jul's +Rs.18,858 winner (entered 12.4 min after
    # the prior exit). 5 also matches POST_EXIT_COOLDOWN_MINUTES, the same guard
    # the hedged-puts worker has always used. Set 0 to disable.
    SL_HUNTING_POST_EXIT_COOLDOWN_MINUTES = _env_int("SL_HUNTING_POST_EXIT_COOLDOWN_MINUTES", 5)
    # Entry-drift sizing guard (SLH-031, operator 2026-12-08). The agent sizes
    # off the price it SAW; at the 09:15 open the order filled 32-35 points
    # worse on 3 Dec and 7 Dec 2026, so a 9- and a 16-point stop were really
    # 44 and 48 points and the lots ran 2.5-4.6x the budget, tripping the daily
    # max loss. When the live spot is at least this many points AGAINST the
    # agent's entry, the lots are sized from the live spot instead (which may
    # refuse the entry). Over 31 logged entries a 20-point threshold changes
    # only those two. Favourable drift never adds lots. Set 0 to disable.
    SL_HUNTING_MAX_ENTRY_DRIFT_POINTS = _env_float("SL_HUNTING_MAX_ENTRY_DRIFT_POINTS", 20.0)
    # Stop-room guard (SLH-032, operator 2026-12-13), OFF by default (0). The
    # mirror image of SLH-031: on 11 Dec 2026 a short sized off 25,619.65 filled
    # with the live spot at 25,641.00, only 4 points under its 25,645 stop, and
    # the stop fired the next minute. When this is above 0, an entry whose LIVE
    # spot leaves less than this many points to the stop (or is already through
    # it) is refused. It ships OFF because, across 40 logged entries, a 5-point
    # guard would have refused three: two winners (+7,680 and +1,250.75) and that
    # one loser (-655.50). The closing-basis stop (SLH-027) lets most tight fills
    # survive, so turn this on only if that changes.
    SL_HUNTING_MIN_STOP_ROOM_POINTS = _env_float("SL_HUNTING_MIN_STOP_ROOM_POINTS", 0.0)
    # Closing-basis stop (SLH-027, operator 2026-10-22). The NIFTY stop exits only
    # when a COMPLETED strategy-timeframe candle (1-min by default) closes beyond
    # it, not when a wick pokes through -- whipsaw had been taking stops that the
    # candle then closed back above. An intrabar BACKSTOP at
    # SL_HUNTING_STOP_BACKSTOP_MULTIPLE x the stop's distance from the entry still
    # exits at once, so one fast candle costs at most about that multiple of the
    # risk the lots were sized on (1.5x by default; the daily max-loss and the
    # 15:15 square-off are unchanged). The target still fires on a touch.
    # Set SL_HUNTING_STOP_ON_CLOSE=false to restore the plain intrabar stop.
    # A backstop multiple outside 1-3 falls back to 1.5 here (paper) and blocks
    # live trading in `_live_config_errors`.
    SL_HUNTING_STOP_ON_CLOSE = _env_bool("SL_HUNTING_STOP_ON_CLOSE", True)
    SL_HUNTING_STOP_BACKSTOP_MULTIPLE = _env_float("SL_HUNTING_STOP_BACKSTOP_MULTIPLE", 1.5)
    if not (math.isfinite(SL_HUNTING_STOP_BACKSTOP_MULTIPLE) and 1.0 <= SL_HUNTING_STOP_BACKSTOP_MULTIPLE <= 3.0):
        SL_HUNTING_STOP_BACKSTOP_MULTIPLE = 1.5
    # Trade journal (v3): record each trade's entry context + exit outcome to a
    # gitignored JSONL the reflection coach reads. Best-effort; never blocks trading.
    SL_HUNTING_JOURNAL_ENABLED = _env_bool("SL_HUNTING_JOURNAL_ENABLED", True)
    SL_HUNTING_JOURNAL_PATH = _env_str(
        "SL_HUNTING_JOURNAL_PATH", str(ROOT_DIR / "backtest_outputs" / "sl_hunting_journal.jsonl")
    )
    # Decision log: record EVERY agent decision (HOLD included) to a SEPARATE gitignored
    # JSONL so the operator can review what the agent decided each bar. Kept apart from
    # the trade journal above so the coach's win/loss stats aren't diluted by no-trade
    # bars. Best-effort; never blocks trading.
    SL_HUNTING_DECISIONS_ENABLED = _env_bool("SL_HUNTING_DECISIONS_ENABLED", True)
    SL_HUNTING_DECISIONS_PATH = _env_str(
        "SL_HUNTING_DECISIONS_PATH", str(ROOT_DIR / "backtest_outputs" / "sl_hunting_decisions.jsonl")
    )
    # Learned lessons (v3): inject APPROVED lessons into the agent's prompt ONLY when
    # explicitly enabled (default OFF) -- human-gated + paper-first. The live store
    # lives in the agent folder so it ships with the strategy.
    SL_HUNTING_LESSONS_ENABLED = _env_bool("SL_HUNTING_LESSONS_ENABLED", False)
    SL_HUNTING_LESSONS_PATH = _env_str("SL_HUNTING_LESSONS_PATH", str(SL_HUNTING_DIR / "lessons.json"))
    # Pre-open analyst note (SLH-006): a DATED, third-party read of today's session
    # that the operator writes before the open. ADVISORY ONLY -- it never satisfies
    # pattern+confirmation and never overrides a RISK rule (the injected block says
    # so in its own text). The note declares the trading day it is for and is
    # SILENTLY IGNORED unless that date is today, so a stale note can never steer a
    # later session. Off by default, like lessons.
    SL_HUNTING_PREMARKET_NOTE_ENABLED = _env_bool("SL_HUNTING_PREMARKET_NOTE_ENABLED", False)
    SL_HUNTING_PREMARKET_NOTE_PATH = _env_str(
        "SL_HUNTING_PREMARKET_NOTE_PATH", str(SL_HUNTING_DIR / "premarket_note.json")
    )
    SL_HUNTING_PREMARKET_MODULE = load_module("sl_hunting_premarket", SL_HUNTING_DIR / "sl_hunting_premarket.py")

    # Deliberate conditional definition: the sentinel above is the disabled
    # case and main() tests `is not None` before using it. Redefining a name
    # this way is the standard optional-feature shape and cannot be expressed
    # to the checker any other way without restructuring the whole block.
    class SLHuntingAIWorker(AtmSingleLegStrategyWorker):  # type: ignore[no-redef]
        """ATM single-leg worker whose entries/exits come from the SL Hunting agent."""

        strategy_name = "SL Hunting AI"
        timeframe = "1"
        poll_seconds = _sl_hunting_ops["poll_seconds"]
        lots = _sl_hunting_ops["lots"]
        max_loss = _sl_hunting_ops["max_loss"]
        trading_start_hour = _sl_hunting_ops["trading_start_hour"]
        trading_start_minute = _sl_hunting_ops["trading_start_minute"]
        square_off_hour = _sl_hunting_ops["square_off_hour"]
        square_off_minute = _sl_hunting_ops["square_off_minute"]
        # SL Hunting runs on the 1-MINUTE timeframe by design (the method's "daily trades"
        # are 1-min; 5-min is only the opening-setup nuance), so override the shared
        # 5-min default. NOTE: the agent makes one LLM/subscription call PER completed bar,
        # so 1-min is ~5x the calls/usage of 5-min — raise this if usage/cost is a concern.
        derived_timeframe_minutes = _env_int("SL_HUNTING_DERIVED_TIMEFRAME_MINUTES", 1)
        # Stop opening NEW positions at/after this time (default 10:30), mirroring the
        # manual no-fresh-entry cutoff. This does NOT square off open
        # positions -- only the existing square_off_* gate (15:15) force-closes; exits
        # (stop/target, AI exit, max-loss) keep working. See process_strategy_frame.
        no_new_entry_hour = _env_int("SL_HUNTING_NO_NEW_ENTRY_HOUR", 10)
        no_new_entry_minute = _env_int("SL_HUNTING_NO_NEW_ENTRY_MINUTE", 30)

        def __init__(self, store, stop_event, broker):
            """Prepare the worker, its Claude agent, and the state the two threads share.

            The agent thinks on a background thread while this worker thread keeps
            enforcing stops, so everything both can touch is guarded by a lock. Learned
            lessons and today's pre-open note are read once, here, for the whole session.
            """
            super().__init__(store, stop_event, broker)
            # Agent actions and mechanical liquidation share this lock. The
            # tool context rechecks its generation/deadline while holding it,
            # so square-off cannot race a late agent entry.
            self._agent_action_lock = threading.RLock()
            # Optional learned-lessons block (loaded ONCE at construction so the prompt
            # prefix stays stable per session — preserves prompt caching). Gated + off
            # by default; only APPROVED lessons are in the live store.
            lessons_block = ""
            if SL_HUNTING_LESSONS_ENABLED:
                try:
                    lessons_block = SL_HUNTING_LESSONS_MODULE.format_lessons(
                        SL_HUNTING_LESSONS_MODULE.load_lessons(SL_HUNTING_LESSONS_PATH)
                    )
                    if lessons_block:
                        self.log.info("SL Hunting: injected %d learned lesson chars.", len(lessons_block))
                except Exception as exc:  # noqa: BLE001 - lessons are advisory, never fatal
                    self.log.warning("SL Hunting lessons load failed: %s", exc)
            # Optional PRE-OPEN ANALYST NOTE for TODAY (SLH-006). Loaded once here for
            # the same prompt-caching reason. The IST date is passed in explicitly so
            # the note's own `for_date` decides whether it applies -- a note left over
            # from a previous session renders to "" and is never injected.
            premarket_block = ""
            if SL_HUNTING_PREMARKET_NOTE_ENABLED:
                try:
                    premarket_block = SL_HUNTING_PREMARKET_MODULE.load_premarket_block(
                        SL_HUNTING_PREMARKET_NOTE_PATH, _ist_now().date()
                    )
                    if premarket_block:
                        self.log.info(
                            "SL Hunting: injected %d pre-open note chars for %s (ADVISORY).",
                            len(premarket_block),
                            _ist_now().date().isoformat(),
                        )
                    else:
                        self.log.info(
                            "SL Hunting: no pre-open note applies today (absent, malformed, "
                            "or dated for another session)."
                        )
                except Exception as exc:  # noqa: BLE001 - the note is advisory, never fatal
                    self.log.warning("SL Hunting pre-open note load failed: %s", exc)
            self.agent = SL_HUNTING_AGENT_MODULE.SLHuntingAgent(
                model=_env_str("SL_HUNTING_MODEL", "claude-opus-4-8"),
                fast_mode=_env_bool("SL_HUNTING_FAST_MODE", False),
                indicator_config=SL_HUNTING_INDICATOR_CONFIG,
                lessons_block=lessons_block,
                premarket_block=premarket_block,
                # Bound the off-loop SDK call to 5-120 seconds (default 90).
                # Mechanical stop/target, max-loss and square-off keep polling
                # independently while this inference is running.
                sdk_timeout_seconds=_env_float("SL_HUNTING_SDK_TIMEOUT_SECONDS", 90.0),
                # SLH-013: WARN when one decision takes this long. Latency is the
                # real ceiling on prompt growth -- past the deadline a bar is held
                # with no decision at all -- so creep needs to be visible daily.
                slow_decision_warn_seconds=_env_float("SL_HUNTING_SLOW_DECISION_WARN_SECONDS", 60.0),
            )
            # The order tool routes through this executor into our own safe methods.
            self._executor = SL_HUNTING_EXECUTOR_MODULE.MasterWorkerExecutor(self)
            self._agent_inference_lock = threading.Lock()
            self._agent_inference_thread = None
            self._agent_inference_result = None
            self._agent_generation = 0
            # Throttle: consult the LLM only once per NEW completed bar (not per poll).
            self._last_decision_bar = None
            # Optional BankNIFTY cross-confirmation, fetched per bar via self.broker
            # exactly like CPR Algo 3 fetches its observation legs.
            self._use_bnf = _env_bool("SL_HUNTING_USE_BNF", True)
            # v6e: earlier sessions' NIFTY 3:15 levels for the up-run count, from ONE
            # longer fetch per session (the shared frame is only INTRADAY_LOOKBACK_DAYS
            # long, which hides the fourth rise in a holiday week). Only the levels
            # reach the agent, never the bars, so no other strategy or tool changes.
            self._up_run_lookback_days = max(INTRADAY_LOOKBACK_DAYS, _env_int("SL_HUNTING_UP_RUN_LOOKBACK_DAYS", 10))
            self._up_run_history: list[tuple[Any, float]] | None = None
            self._up_run_history_date: Any = None
            self._up_run_history_retry_at = 0.0
            # Trade journal (v3): open a row on entry here, close it in after_exit
            # (the universal post-close hook, so EVERY exit path is captured).
            self._journal: Any = (
                SL_HUNTING_JOURNAL_MODULE.TradeJournal(SL_HUNTING_JOURNAL_PATH) if SL_HUNTING_JOURNAL_ENABLED else None
            )
            self._open_trade_id = None
            self._entry_realized_pnl = 0.0
            self._journal_pnl_evidence_eligible = True
            # When the NIFTY leg is cut alone (exit_leg=NIFTY) but the mirror survives,
            # we DEFER the journal close so option_pnl captures BOTH legs. This holds the
            # NIFTY-leg exit context until the mirror finally closes (BNF exit / square-off
            # / max-loss), at which point the row is finalized with basket P&L.
            self._pending_journal_exit = None
            # SLH-021: a trade the in-flight pass opened AND that already closed
            # (a stop hit seconds after the fill). after_exit has no row to close
            # yet, so it parks what the row needs here, and the harvest in
            # _consume_agent_decision writes it from the pass's own decision.
            self._closed_inside_pass: dict[str, Any] | None = None
            # Separate per-bar decision log (HOLD included); None disables it.
            self._decisions_path = SL_HUNTING_DECISIONS_PATH if SL_HUNTING_DECISIONS_ENABLED else None
            # BankNIFTY mirror leg (Intraday Hunter style). A second resolver
            # against the SAME instrument master, pointed at BANKNIFTY; the
            # mirror position uses the same PaperPosition bookkeeping as the
            # main leg but is owned entirely by this worker (the base class
            # never sees it).
            self._mirror_enabled = SL_HUNTING_BNF_MIRROR
            self._bnf_resolver = (
                OptionsContractResolver(
                    underlying="BANKNIFTY",
                    instrument_master_glob=INSTRUMENT_MASTER_GLOB,
                    log=self.log,
                )
                if self._mirror_enabled
                else None
            )
            self._mirror_pos = PaperPosition()
            # When True, the next after_exit() will NOT close the mirror -- set only by
            # exit_nifty_leg_only() so the agent can cut the NIFTY leg alone on
            # premise-invalidation while the BankNIFTY mirror keeps running. Every other
            # exit path (SL/target, max-loss, square-off, EXIT BOTH) leaves it False, so
            # the mirror stays tied for hard risk exactly as before.
            self._suppress_mirror_close = False
            # The cooldown belongs to a complete SL Hunting trade, not either
            # individual basket leg. A successful NIFTY entry opens this small
            # state machine; the final confirmed leg close consumes it once.
            self._cooldown_trade_open = False
            self._post_exit_cooldown_deadline_monotonic: float | None = None
            # SLH-027: the stop fires on a completed candle's close, so the worker
            # must know which candles closed AFTER the entry -- one that finished
            # before the fill says nothing about this trade. Stamped (naive IST,
            # like the candles) when an entry succeeds; None (e.g. a resumed
            # position) lets any completed candle count, the conservative side.
            self._stop_on_close = SL_HUNTING_STOP_ON_CLOSE
            self._stop_backstop_multiple = SL_HUNTING_STOP_BACKSTOP_MULTIPLE
            self._stop_clock_from: datetime | None = None
            # SLH-020: the last COMPLETE trade this session (whole basket flat),
            # stated to the model while it is flat and on a same-side re-entry
            # after a win. Informational only -- nothing reads it to refuse an
            # order. Filled at the one transition every close path goes through.
            self._trade_direction = ""
            self._trade_realized_before = 0.0
            self._last_closed_trade: dict[str, Any] | None = None
            # Latest BankNIFTY close seen this session (refreshed each decision
            # bar from the same fetch that feeds cross-confirmation); used to
            # pick the mirror's ATM strike.
            self._last_bnf_close = 0.0

        def _journal_open_row(self, decision, nifty_df, bnf_df, *, parked: dict[str, Any] | None = None) -> None:
            """Open a journal row for a trade the agent just entered (best-effort).

            ``parked`` (SLH-021) is a trade that already CLOSED inside its own
            pass: its levels, entry order and P&L basis come from what after_exit
            parked, because the live position is flat by now.
            """
            pos = self.pos if parked is None else parked["position"]
            try:
                lot_size = max(int(getattr(pos, "option_lot_size", 0)), 1)
                # If the SDK call timed out (or its final JSON failed to parse) AFTER the
                # order tool already fired this ENTER, `decision` is the fail-soft
                # placeholder ("agent_error"/"Agent call timed out; holding."). Recover the
                # model's real rationale from the order tool payload the executor captured.
                order_payload = (
                    getattr(self._executor, "last_entry_order", None) if parked is None else parked["entry_order"]
                )
                setup, confidence, reasoning = SL_HUNTING_JOURNAL_MODULE.resolve_entry_narrative(
                    decision, order_payload
                )
                entry = SL_HUNTING_JOURNAL_MODULE.make_entry_record(
                    direction=getattr(pos, "direction", ""),
                    setup=setup,
                    confidence=confidence,
                    reasoning=reasoning,
                    stop=float(getattr(pos, "stop_underlying", 0.0)),
                    target=float(getattr(pos, "target_underlying", 0.0)),
                    entry_underlying=float(getattr(pos, "entry_underlying", 0.0)),
                    lots=int(getattr(pos, "quantity", 0)) // lot_size,
                    nifty_df=nifty_df,
                    bnf_df=bnf_df,
                    entry_price_quality=str(getattr(pos, "entry_price_quality", PRICE_QUALITY_UNKNOWN)),
                )
                entry_qualities = [pos.entry_price_quality]
                if parked is None:
                    if self._mirror_pos.active:
                        entry_qualities.append(self._mirror_pos.entry_price_quality)
                elif parked["mirror_entry_quality"] is not None:
                    entry_qualities.append(parked["mirror_entry_quality"])
                self._journal_pnl_evidence_eligible = all(
                    quality in COACH_ELIGIBLE_PRICE_QUALITIES for quality in entry_qualities
                )
                self._open_trade_id = self._journal.open_trade(entry)
                self._entry_realized_pnl = self.realized_pnl if parked is None else parked["realized_before"]
            except Exception as exc:  # noqa: BLE001 - journaling must never disturb trading
                self.log.warning("SL Hunting journal open failed: %s", exc)
            finally:
                # Consume the captured ENTER payload either way so it can never leak into
                # a later bar's journal row. A parked trade's payload was consumed when
                # it was parked.
                if parked is None and getattr(self, "_executor", None) is not None:
                    self._executor.last_entry_order = None

        def _journal_closed_inside_pass(self, decision, nifty_df, bnf_df, parked) -> None:
            """SLH-021: open AND close the row for a trade that closed inside its pass."""
            self._journal_open_row(decision, nifty_df, bnf_df, parked=parked)
            if self._open_trade_id is None:
                return  # the open failed, and has already been logged
            if parked["mirror_survived"] and self._mirror_pos.active:
                # The NIFTY leg was cut alone and its mirror is still running:
                # close the row when the mirror closes, as the ordinary
                # deferred path does, so option_pnl covers both legs.
                self._pending_journal_exit = parked["static"]
                return
            self._finalize_journal(parked["static"])

        def _entry_expiry(self):
            """SLH-008: trade the CURRENT-WEEK NIFTY contract, not the next-next one.

            Two independent reasons, found together on 2026-07-29:

            1. Instrument. This strategy holds for two to ten minutes. The next-next
               expiry is 7-13 days out — wide spreads, a thin book, and low gamma.
               The method it is distilled from (Intraday Hunter) always trades the
               near/expiring series; every expiry-aware rule in the knowledge base
               was written from that reality, so the agent was reasoning about one
               instrument while holding another.
            2. Live orders. Kotak's RMS allows MIS (intraday) orders ONLY on the
               current weekly or the monthly contract. `get_target_expiry()` lands on
               neither in roughly three weeks out of four, so live entries were
               rejected outright ("MIS ORDERS ALLOWED ONLY IN CURRENT WEEKY AND
               MONTHLY EXPIRY CONTRACT") and silently fell back to paper. This is the
               same failure BNF-002 fixed for the BankNIFTY mirror on 2026-07-23; the
               fix simply was never extended to the NIFTY leg.

            Deliberately NOT mirrored from BNF-002: the near-expiry deep-ITM strike
            shift. That exists because the mirror is mechanical and has no judgement.
            Here the agent decides, and PREMIUM ASYMMETRY in the knowledge base now
            tells it to tighten its booking threshold as ITS OWN contract nears
            expiry — so an expiry-day position is handled by the method, not by
            moving the strike.
            """
            return self.contract_resolver.get_current_week_expiry()

        # --------------------------------------------------------------
        # BankNIFTY mirror leg (Intraday Hunter style)
        # --------------------------------------------------------------
        def enter_position(
            self,
            direction: str,
            entry_underlying: float,
            stop_underlying: float = 0.0,
            target_underlying: float = 0.0,
            trailing_active: bool = False,
            pending_trailing_exit: bool = False,
            *,
            option_opening_side: str = "BUY",
            option_contract_direction: str | None = None,
            use_current_expiry: bool = False,
        ) -> bool:
            """Open the NIFTY leg as usual, then mechanically mirror it on
            BankNIFTY with the SAME lot count (one basket). The mirror is
            best-effort: any failure logs and skips it, never the NIFTY leg."""
            ok = super().enter_position(
                direction,
                entry_underlying,
                stop_underlying,
                target_underlying,
                trailing_active,
                pending_trailing_exit,
                option_opening_side=option_opening_side,
                option_contract_direction=option_contract_direction,
                use_current_expiry=use_current_expiry,
            )
            if ok:
                self._cooldown_trade_open = True
                self._stop_clock_from = _ist_now().replace(tzinfo=None)
                # SLH-020: what this trade books is measured from here, on the
                # same realized_pnl basis SLH-019's realised_pnl uses.
                self._trade_direction = str(direction).strip().upper()
                self._trade_realized_before = float(self.realized_pnl)
            mirror_safe = _should_open_bnf_mirror(
                self.live_trading,
                bool(ok and self.pos.live_legs_open),
            )
            if ok and self._mirror_enabled and mirror_safe:
                try:
                    self._open_bnf_mirror(direction)
                except Exception as exc:  # noqa: BLE001 - mirror must never disturb the main leg
                    self.log.warning("BNF mirror entry failed (NIFTY leg unaffected): %s", exc)
            elif ok and self._mirror_enabled and self.live_trading:
                self.log.warning("BNF mirror skipped: NIFTY entry is paper fallback, not a broker-confirmed live fill.")
            return ok

        def exit_position(self, reason: str) -> None:
            """Close NIFTY, then evaluate the basket after the base resets it.

            The base worker intentionally calls ``after_exit`` before replacing
            ``self.pos`` with its flat value. Waiting until the base method
            returns keeps the cooldown tied to the real basket-flat transition.
            """
            super().exit_position(reason)
            self._arm_post_exit_cooldown_if_flat()

        def _open_bnf_mirror(self, direction: str) -> None:
            """Buy the BankNIFTY CE/PE at the same lot COUNT as the just-opened
            NIFTY leg, ALWAYS on the NEAREST BankNIFTY monthly expiry.

            Strike rule (BNF-002): normally ATM, but once fewer than
            SL_HUNTING_BNF_MIRROR_ROLLOVER_DAYS remain to that expiry the leg
            switches to a deep IN-THE-MONEY strike. The mirror never rolls to
            the next month, because Kotak rejects MIS orders on next-month
            contracts and the live leg simply never fired.
            """
            if self._mirror_pos.active or self._bnf_resolver is None:
                return
            nifty_lot_size = max(int(self.pos.option_lot_size), 1)
            lots = max(int(self.pos.quantity) // nifty_lot_size, 1)

            bnf_spot = float(self._last_bnf_close)
            if bnf_spot <= 0:
                self.log.warning("BNF mirror skipped: no BankNIFTY close seen yet this session.")
                return
            # Explicit expiry at the call site, like every other expiry rule in
            # this file: the nearest monthly, never rolled forward.
            mirror_expiry = self._bnf_resolver.get_nearest_monthly_expiry()
            days_to_expiry = (mirror_expiry - datetime.now().date()).days
            near_expiry = days_to_expiry < SL_HUNTING_BNF_MIRROR_ROLLOVER_DAYS
            if near_expiry:
                # Expiry week: buy intrinsic value instead of decaying premium.
                contract = self._bnf_resolver.get_itm_option(
                    bnf_spot,
                    direction,
                    SL_HUNTING_BNF_MIRROR_NEAR_EXPIRY_ITM_STEPS,
                    expiry_date=mirror_expiry,
                )
                self.log.info(
                    "BNF mirror in expiry week (%s day(s) to %s): using %s-step ITM strike "
                    "instead of ATM (never rolls to next month -- Kotak rejects MIS there).",
                    days_to_expiry,
                    mirror_expiry.isoformat(),
                    SL_HUNTING_BNF_MIRROR_NEAR_EXPIRY_ITM_STEPS,
                )
            else:
                contract = self._bnf_resolver.get_atm_option(bnf_spot, direction, expiry_date=mirror_expiry)
            sec_id = int(contract["security_id"])
            segment = str(contract["exchange_segment"])
            symbol = str(contract["trading_symbol"])
            lot_size = _to_int_safe(contract["lot_size"], 0)
            if not symbol or sec_id <= 0 or lot_size <= 0:
                self.log.warning("BNF mirror skipped: unusable contract %r.", symbol)
                return
            # Subscribe BEFORE pricing. The mirror used to ask for a price first and
            # only subscribe on success, so a strike the feed had never carried --
            # or one whose snapshot was evicted when a previous mirror closed -- had
            # no price and no way to get one. On 2026-07-31 that skipped three
            # mirrors, one of them on a strike traded ten minutes earlier.
            mirror_subscription = OptionSubscription(
                security_id=sec_id,
                exchange_segment=segment,
                trading_symbol=symbol,
                right=str(contract["option_type"]),
                strike=float(contract["strike"]),
                expiry=contract["expiry_date"],
            )
            owns_mirror_feed_leg = self.store.register_option_subscription(
                mirror_subscription, owner_id=self._execution_owner_id
            )

            def _release_mirror_feed_leg() -> None:
                """Withdraw a subscription this mirror opened and never used."""
                if owns_mirror_feed_leg:
                    self.store.unregister_option_subscription(segment, sec_id, owner_id=self._execution_owner_id)

            # The NIFTY leg is already open, so a couple of seconds spent waiting for
            # this leg's first tick costs far less than dropping the mirror entirely.
            option_ltp, mark_is_fresh = self._get_dealable_option_ltp(
                segment, sec_id, wait_seconds=MARKET_DATA_LTP_WAIT_SECONDS
            )
            if option_ltp <= 0:
                self.log.warning(
                    "BNF mirror skipped: no LTP for %s (security_id=%s) after waiting %.1fs.",
                    symbol,
                    sec_id,
                    MARKET_DATA_LTP_WAIT_SECONDS,
                )
                _release_mirror_feed_leg()
                return
            if self.live_trading and not mark_is_fresh:
                self.log.error("BNF mirror skipped: refusing a LIVE entry on a stale option mark.")
                _release_mirror_feed_leg()
                return

            quantity = lot_size * lots
            order_id = self._next_paper_order_id("BUY")
            mirror_leg = {
                "option_type": contract["option_type"],
                "strike": contract["strike"],
                "expiry": contract["expiry_date"],
                "quantity": quantity,
                "dhan_symbol": symbol,
                "underlying": "BANKNIFTY",
                "role": "B",
            }
            main_live_leg = self.pos.live_leg
            if main_live_leg is not None:
                # Both orders belong to one auditable basket while retaining a
                # distinct role in the execution ledger and broker order tag.
                mirror_leg["correlation_id"] = main_live_leg.spec.correlation_id
            order_result = self._place_real_leg(
                "BUY",
                mirror_leg,
                opens_exposure=True,
            )
            live_leg = mirror_leg.get("live_leg")
            entry_bookkeeping_allowed = self._entry_outcome_allows_position(
                order_result,
                live_leg,
            )
            recovery_live_leg = live_leg if isinstance(live_leg, LiveLegState) and live_leg.exposure_possible else None
            if not entry_bookkeeping_allowed and recovery_live_leg is None:
                return
            position_live_leg = live_leg if isinstance(live_leg, LiveLegState) and live_leg.entry_complete else None
            option_ltp, entry_price_quality = self._accounting_price(
                position_live_leg or recovery_live_leg,
                option_ltp,
                mark_is_fresh=mark_is_fresh,
                phase="ENTRY",
            )
            tracked_quantity = quantity
            if not entry_bookkeeping_allowed:
                # The guard above proves this is a quantity-bearing recovery
                # record, not a paper fallback.
                assert recovery_live_leg is not None
                # UNKNOWN can mean zero *confirmed* units while the whole order
                # may still fill.  MTM/max-loss must use the conservative risk
                # quantity so indeterminate BankNIFTY exposure never looks flat.
                tracked_quantity = recovery_live_leg.risk_quantity
            # Already subscribed above, before this leg was priced; re-registering
            # is a no-op that keeps ownership correct if the call site ever moves.
            self.store.register_option_subscription(mirror_subscription, owner_id=self._execution_owner_id)
            self._mirror_pos = PaperPosition(
                active=True,
                direction=direction,
                symbol=symbol,
                quantity=tracked_quantity,
                # A terminal zero-fill rejection remains a paper fallback. A
                # confirmed or unresolved live entry keeps the ledger snapshot
                # that every later close attempt must refresh and reassign.
                live_leg=(
                    live_leg
                    if isinstance(live_leg, LiveLegState) and (live_leg.entry_complete or live_leg.exposure_possible)
                    else None
                ),
                entry_order_id=str(order_id),
                entry_underlying=bnf_spot,
                entry_trade_price=float(option_ltp),
                entry_price_quality=entry_price_quality,
                entry_timestamp=datetime.now(),
                option_security_id=sec_id,
                option_exchange_segment=segment,
                option_right=str(contract["option_type"]),
                option_strike=float(contract["strike"]),
                option_expiry=contract["expiry_date"],
                option_lot_size=lot_size,
            )
            if not entry_bookkeeping_allowed:
                # A partial/unknown mirror BUY is not a paper position, but its
                # confirmed quantity must remain reachable by square-off and
                # reconciliation paths. The ledger separately preserves any
                # still-indeterminate remainder.
                assert recovery_live_leg is not None
                self.log.error(
                    "MANUAL ACTION NEEDED | BNF mirror BUY not fully confirmed | "
                    "%s target=%s confirmed=%s risk=%s | mirror state retained for "
                    "broker reconciliation and risk-reducing exit.",
                    symbol,
                    quantity,
                    recovery_live_leg.confirmed_live_quantity,
                    recovery_live_leg.risk_quantity,
                )
                return
            self.log.info(
                "MIRROR ENTRY %s | OptionSymbol=%s | Strike=%.2f | Qty=%s (lots=%s x %s) | "
                "BNFSpot=%.2f | EntryOptPx=%.2f | PaperRef=%s",
                direction,
                symbol,
                float(contract["strike"]),
                quantity,
                lots,
                lot_size,
                bnf_spot,
                option_ltp,
                order_id,
            )
            self.publish_trade_event(
                {
                    "action": "ENTRY",
                    "mode": self._exec_mode_tag(order_result),
                    "direction": direction,
                    "lots": lots,
                    "lot_size": lot_size,
                    "quantity": quantity,
                    "spot": bnf_spot,
                    "expiry": contract["expiry_date"].isoformat() if contract["expiry_date"] else "NA",
                    "legs": [
                        {
                            "symbol": symbol,
                            "side": "BUY",
                            "right": str(contract["option_type"]),
                            "strike": float(contract["strike"]),
                            "entry_price": option_ltp,
                            "entry_price_quality": entry_price_quality,
                        }
                    ],
                }
            )

        def _close_bnf_mirror(self, reason: str) -> None:
            """Sell the mirror leg and fold its P&L into this worker's books.

            Called from `after_exit`, so EVERY main-leg exit path (AI exit,
            stop/target, max-loss, square-off) also closes the basket. For a LIVE
            leg, an unconfirmed sell keeps the mirror record open so neither logs
            nor paper bookkeeping can claim the BankNIFTY exposure is flat."""
            if not self._mirror_pos.active:
                return
            mirror = self._mirror_pos
            exit_ltp, exit_mark_is_fresh = self._get_dealable_option_ltp(
                mirror.option_exchange_segment, mirror.option_security_id
            )
            if exit_ltp <= 0:
                exit_ltp = mirror.entry_trade_price
                exit_mark_is_fresh = False
            # Only close a REAL mirror leg. A live mirror BUY that fell back to
            # paper (rejected / symbol-master miss) opened nothing at the broker,
            # so a SELL now would be a phantom BankNIFTY short. A live position,
            # however, must carry its exact immutable ledger snapshot across every
            # partial/unknown close attempt.
            live_state = mirror.live_leg
            had_live_leg = live_state is not None
            confirmed_before = live_state.confirmed_live_quantity if live_state is not None else 0
            closing_started_before = bool(live_state is not None and live_state.closing_started)
            if live_state is not None:
                exit_leg = {
                    "option_type": mirror.option_right,
                    "strike": mirror.option_strike,
                    "expiry": mirror.option_expiry,
                    "quantity": live_state.spec.target_quantity,
                    "dhan_symbol": mirror.symbol,
                    "underlying": "BANKNIFTY",
                    "role": "B",
                    "live_leg": live_state,
                }
                order_result = self._place_real_leg(
                    "SELL",
                    exit_leg,
                    opens_exposure=False,
                )
                refreshed_live_leg = exit_leg.get("live_leg")
                if isinstance(refreshed_live_leg, LiveLegState):
                    mirror.live_leg = refreshed_live_leg
                confirmed_after = (
                    mirror.live_leg.confirmed_live_quantity if mirror.live_leg is not None else confirmed_before
                )
                if closing_started_before:
                    closed_quantity = max(0, confirmed_before - confirmed_after)
                else:
                    # Reconciliation can discover additional entry fills just
                    # before the first reducing order is submitted. Compare the
                    # total confirmed entry quantity with what remains live so
                    # those same-call close fills are still booked exactly once.
                    confirmed_entry_quantity = (
                        mirror.live_leg.filled_quantity if mirror.live_leg is not None else confirmed_before
                    )
                    closed_quantity = max(
                        0,
                        confirmed_entry_quantity - confirmed_after,
                    )
                mirror.quantity = (
                    mirror.live_leg.risk_quantity
                    if mirror.live_leg is not None and mirror.live_leg.exposure_possible
                    else confirmed_after
                )
            else:
                order_result = self._synthetic_order_result(
                    mirror.quantity,
                    OrderStatus.FILLED,
                    "No live mirror leg was open, so no broker exit was submitted.",
                    broker_state="PAPER",
                )
                closed_quantity = mirror.quantity

            if had_live_leg and (mirror.live_leg is None or not mirror.live_leg.broker_confirmed_flat):
                self.log.error(
                    "MANUAL ACTION NEEDED | BNF mirror SELL not confirmed | %s qty=%s -> a LIVE "
                    "BankNIFTY long may be OPEN at the broker. Mirror record kept OPEN; "
                    "square it off manually if reconciliation cannot confirm it.",
                    mirror.symbol,
                    mirror.quantity,
                )
                self.publish_trade_event(
                    {
                        "action": "EXIT_FAILED",
                        "mode": self._exec_mode_tag(order_result, is_exit=True),
                        "direction": mirror.direction,
                        "reason": reason,
                        "quantity": mirror.quantity,
                        "filled_quantity": closed_quantity,
                        "remaining_quantity": mirror.quantity,
                        "legs": [{"symbol": mirror.symbol, "side": "SELL"}],
                    }
                )
                return
            if had_live_leg and mirror.live_leg is not None:
                closed_quantity = mirror.live_leg.filled_quantity
                (
                    mirror.entry_trade_price,
                    mirror.entry_price_quality,
                ) = self._accounting_price(
                    mirror.live_leg,
                    mirror.entry_trade_price,
                    mark_is_fresh=(mirror.entry_price_quality == PRICE_QUALITY_PAPER_FRESH_MARK),
                    phase="ENTRY",
                )
            exit_ltp, exit_price_quality = self._accounting_price(
                mirror.live_leg if had_live_leg else None,
                exit_ltp,
                mark_is_fresh=exit_mark_is_fresh,
                phase="EXIT",
            )
            mirror.exit_price_quality = exit_price_quality
            self._journal_pnl_evidence_eligible = (
                self._journal_pnl_evidence_eligible
                and mirror.entry_price_quality in COACH_ELIGIBLE_PRICE_QUALITIES
                and exit_price_quality in COACH_ELIGIBLE_PRICE_QUALITIES
            )
            # Wait for broker-confirmed flat before booking the live leg. This
            # lets the ledger's cumulative weighted close price account for
            # every partial/retry exactly once.
            pnl = (exit_ltp - mirror.entry_trade_price) * closed_quantity
            self.realized_pnl += pnl
            self.store.unregister_option_subscription(
                mirror.option_exchange_segment,
                mirror.option_security_id,
                owner_id=self._execution_owner_id,
            )
            self.log.info(
                "MIRROR EXIT %s | OptionSymbol=%s | Qty=%s | Reason=%s | EntryOptPx=%.2f | "
                "ExitOptPx=%.2f | P&L=%.2f | CumPnL=%.2f",
                mirror.direction,
                mirror.symbol,
                closed_quantity,
                reason,
                mirror.entry_trade_price,
                exit_ltp,
                pnl,
                self.realized_pnl,
            )
            self.publish_trade_event(
                {
                    "action": "EXIT",
                    "mode": self._exec_mode_tag(
                        order_result,
                        live_legs_open=had_live_leg,
                        is_exit=True,
                    ),
                    "direction": mirror.direction,
                    "reason": reason,
                    "pnl": pnl,
                    "quantity": closed_quantity,
                    "legs": [
                        {
                            "symbol": mirror.symbol,
                            "side": "SELL",
                            "right": mirror.option_right,
                            "strike": mirror.option_strike,
                            "entry_price": mirror.entry_trade_price,
                            "entry_price_quality": mirror.entry_price_quality,
                            "exit_price": exit_ltp,
                            "exit_price_quality": exit_price_quality,
                        }
                    ],
                }
            )
            self._mirror_pos = PaperPosition()
            self._arm_post_exit_cooldown_if_flat()
            # If the NIFTY leg was cut alone earlier, its journal row was held open so
            # option_pnl would include this mirror leg. Now that the mirror is realized
            # (folded into realized_pnl above), finalize that row with the basket P&L.
            if self._pending_journal_exit is not None:
                self._finalize_journal(self._pending_journal_exit)

        def _get_open_position_pnl(self) -> float:
            """Basket MTM: the NIFTY leg plus the BankNIFTY mirror, so the daily
            max-loss kill-switch and the agent's position_state tool both see the
            whole basket."""
            pnl = super()._get_open_position_pnl()
            if self._mirror_pos.active:
                pnl += self._mirror_leg_pnl()
            return pnl

        def _mirror_leg_pnl(self) -> float:
            """Mark-to-market of the BankNIFTY mirror leg alone (0 when flat)."""
            if not self._mirror_pos.active:
                return 0.0
            live = self._get_option_ltp(
                self._mirror_pos.option_exchange_segment,
                self._mirror_pos.option_security_id,
                fallback=self._mirror_pos.entry_trade_price,
            )
            unit_pnl = live - self._mirror_pos.entry_trade_price
            quantity = self._mirror_pos.quantity
            state = self._mirror_pos.live_leg
            if state is not None and state.exposure_indeterminate and unit_pnl > 0:
                # Possible unconfirmed fills count against us when adverse, but
                # never as phantom profit that could hide a basket max-loss.
                quantity = state.confirmed_live_quantity
            return unit_pnl * quantity

        def nifty_leg_pnl(self) -> float:
            """MTM of the NIFTY leg ALONE (excludes the mirror) for the agent's per-leg read."""
            return super()._get_open_position_pnl()

        def mirror_snapshot(self):
            """The BankNIFTY mirror as its own position for the agent's `position_state`,
            or None when there is no open mirror. Lets the agent judge the mirror's
            premise independently of the NIFTY leg."""
            if not self._mirror_pos.active:
                return None
            return {
                "in_position": True,
                "underlying": "BANKNIFTY",
                "direction": self._mirror_pos.direction,
                "entry": round(float(self._mirror_pos.entry_underlying), 2),
                "strike": round(float(self._mirror_pos.option_strike), 2),
                "unrealized_pnl": round(self._mirror_leg_pnl(), 2),
            }

        def raise_target_underlying(self, new_target: float, reason: str) -> bool:
            """MODIFY_TARGET (operator, 2026-10-21): move the NIFTY leg's mechanical
            target further in the trade's favour. Returns True when it moved.

            The target is enforced by the per-poll `stop_or_target_hit` check in
            `process_strategy_frame` -- no broker order rests there -- so raising it
            is a state change, made under the action lock the mechanical exits also
            hold. The executor validates the new level against price before calling
            this; the hook keeps the raise-only invariant on its own so nothing
            outside it can pull a target in. The BankNIFTY mirror carries no target
            (hard risk closes it with this leg), and the 30-second session-state
            snapshot reads the new level straight from `self.pos`.
            """
            with self._agent_action_lock:
                if not self.pos.active:
                    return False
                old = float(self.pos.target_underlying or 0.0)
                new = float(new_target)
                if not math.isfinite(new) or new <= 0:
                    return False
                raises = new > old if self.pos.direction == "LONG" else (self.pos.direction == "SHORT" and new < old)
                if not raises:
                    return False
                self.pos.target_underlying = new
                stop = float(self.pos.stop_underlying or 0.0)
            self.log.info(
                "SL Hunting: target raised %.2f -> %.2f (stop %.2f unchanged) :: %s",
                old,
                new,
                stop,
                reason,
            )
            return True

        def _last_close_since_entry(self, strategy_frame: pd.DataFrame) -> float | None:
            """SLH-027: the close of the newest candle that has FINISHED since the entry.

            A candle carries its START time, so it has finished once start + the
            strategy timeframe is at or before now; the shared one-minute frame can
            also hold the still-forming minute, and that one is skipped. A candle that
            finished before the entry is skipped too. None means no candle has closed
            on this trade yet, and then only the backstop can stop it.
            """
            if strategy_frame is None or strategy_frame.empty:
                return None
            if "timestamp" not in strategy_frame.columns or "close" not in strategy_frame.columns:
                return None
            stamps = pd.to_datetime(strategy_frame["timestamp"], errors="coerce")
            if stamps.dt.tz is not None:
                stamps = stamps.dt.tz_convert(IST_TIMEZONE).dt.tz_localize(None)
            ends = stamps + pd.Timedelta(minutes=max(1, int(self.derived_timeframe_minutes)))
            done = ends <= pd.Timestamp(_ist_now().replace(tzinfo=None))
            if self._stop_clock_from is not None:
                done = done & (ends > pd.Timestamp(self._stop_clock_from))
            closes = strategy_frame["close"].to_numpy()[done.to_numpy(dtype=bool)]
            if not len(closes):
                return None
            close = float(closes[-1])
            return close if math.isfinite(close) and close > 0 else None

        def stop_rule(self) -> str:
            """SLH-027: one line for `position_state` saying how THIS stop fires."""
            if not self._stop_on_close:
                return "the moment NIFTY spot touches the stop"
            backstop = SL_HUNTING_EXECUTOR_MODULE.backstop_level(
                self.pos.direction,
                self.pos.entry_underlying,
                self.pos.stop_underlying,
                self._stop_backstop_multiple,
            )
            return (
                f"when a completed {int(self.derived_timeframe_minutes)}-minute NIFTY candle "
                f"CLOSES beyond the stop (a wick does not count); intrabar at the backstop "
                f"{backstop:.2f} ({self._stop_backstop_multiple:g}x the stop distance)"
            )

        def contract_expiry_state(self) -> dict[str, Any]:
            """v6a: for `position_state`, when the held NIFTY option expires.

            Read from the contract this position actually holds (``option_expiry``,
            locked at entry) against the IST trading date, so the agent never has to
            work expiry out from the weekday or the pre-open note. Empty when no
            expiry was recorded: better to say nothing than to guess.
            """
            expiry = getattr(self.pos, "option_expiry", None)
            if not isinstance(expiry, date):
                return {}
            return {
                "contract_expiry": expiry.isoformat(),
                "contract_expires_today": expiry == _ist_now().date(),
            }

        def nifty_expiry_state(self) -> dict[str, Any]:
            """v6h: is today NIFTY's weekly expiry? Known before any position exists.

            `contract_expiry_state` only answers for an option already held, but v6h
            reads the OPENING gap, before an entry. This asks the resolver for the
            first NIFTY expiry on or after today -- the same cached option chain the
            entry path uses -- and compares it with the IST trading date. Any failure
            returns {} so the field is simply absent: better silent than wrong.
            """
            try:
                expiry = self.contract_resolver.get_current_week_expiry()
            except Exception:
                return {}
            if not isinstance(expiry, date):
                return {}
            return {
                "nifty_weekly_expiry": expiry.isoformat(),
                "nifty_expiry_today": expiry == _ist_now().date(),
            }

        def exit_nifty_leg_only(self, reason: str) -> None:
            """Close ONLY the NIFTY leg (premise-invalidation on NIFTY), leaving the
            BankNIFTY mirror running. Sets the suppress flag so after_exit does not
            drag the mirror; the flag is always reset, even on error."""
            self._suppress_mirror_close = True
            try:
                self.exit_position(reason)
            finally:
                self._suppress_mirror_close = False

        def exit_bnf_mirror_only(self, reason: str) -> None:
            """Close ONLY the BankNIFTY mirror (premise-invalidation on BankNIFTY),
            leaving the NIFTY leg running. Does not touch self.pos or the journal row."""
            self._close_bnf_mirror(reason)

        def _live_mode_change_deferred(self) -> bool:
            """Defer a dashboard live/paper flip while an inference pass exists.

            The agent places orders from its `sl-hunting-inference` thread, via
            the locked tool context, not from this loop thread. The pass also
            told the agent `live_active` when it began, so the mode must not
            change until that pass is harvested.
            """

            with self._agent_inference_lock:
                return self._agent_inference_thread is not None

        def _paper_positions_active(self) -> bool:
            """Treat either NIFTY or its BankNIFTY mirror as owned exposure."""

            return super()._paper_positions_active() or self._mirror_pos.active

        def _owned_open_positions(self) -> tuple[tuple[str, Any], ...]:
            """The NIFTY leg from the base class, plus the BankNIFTY mirror."""

            positions = list(super()._owned_open_positions())
            if self._mirror_pos.active:
                positions.append(("mirror_pos", self._mirror_pos))
            return tuple(positions)

        def _flatten_additional_positions(self, reason: str) -> None:
            """Retry a lone BankNIFTY mirror on every due flatten pass."""
            self._invalidate_agent_inference(reason)
            with self._agent_action_lock:
                if self._mirror_pos.active:
                    self._close_bnf_mirror(reason)

        def request_worker_shutdown(self, reason: str) -> None:
            """Disarm any in-flight inference before the shared flatten lifecycle."""
            self._invalidate_agent_inference(reason)
            super().request_worker_shutdown(reason)

        def handle_max_loss_and_stop(self, total_pnl: float, open_pnl: float) -> None:
            """Basket-level max-loss uses the shared retrying lifecycle."""
            self._invalidate_agent_inference("MAX_LOSS")
            with self._agent_action_lock:
                super().handle_max_loss_and_stop(total_pnl, open_pnl)

        def handle_square_off_and_stop(self) -> None:
            """15:15 square-off uses the shared retrying lifecycle."""
            self._invalidate_agent_inference("TIME_CUTOFF")
            with self._agent_action_lock:
                super().handle_square_off_and_stop()

        def _journal_exit_static(self, closed_position, reason: str) -> dict:
            """The NIFTY-leg exit context for the journal row (everything EXCEPT the
            option_pnl, which is computed at finalize time so it reflects the whole
            basket once both legs are realized)."""
            entry_u = float(getattr(closed_position, "entry_underlying", 0.0))
            direction = getattr(closed_position, "direction", "")
            spot = self._get_underlying_spot(fallback=entry_u)
            points = (spot - entry_u) if direction == "LONG" else (entry_u - spot)
            lot_size = max(int(getattr(closed_position, "option_lot_size", 0)), 1)
            return {
                "exit_underlying": round(spot, 2),
                "exit_reason": reason,
                "points": round(points, 2),
                "lots": int(getattr(closed_position, "quantity", 0)) // lot_size,
                "entry_price_quality": str(
                    getattr(
                        closed_position,
                        "entry_price_quality",
                        PRICE_QUALITY_UNKNOWN,
                    )
                ),
                "exit_price_quality": str(
                    getattr(
                        closed_position,
                        "exit_price_quality",
                        PRICE_QUALITY_UNKNOWN,
                    )
                ),
            }

        def _finalize_journal(self, static: dict) -> None:
            """Close the open journal row: `static` (NIFTY-leg exit context) plus the
            LIVE basket option_pnl (realized delta since entry -- both legs by now)."""
            if self._journal is None or self._open_trade_id is None:
                self._pending_journal_exit = None
                return
            try:
                self._journal_pnl_evidence_eligible = (
                    self._journal_pnl_evidence_eligible
                    and static.get("entry_price_quality") in COACH_ELIGIBLE_PRICE_QUALITIES
                    and static.get("exit_price_quality") in COACH_ELIGIBLE_PRICE_QUALITIES
                )
                self._journal.close_trade(
                    self._open_trade_id,
                    {
                        **static,
                        "option_pnl": round(self.realized_pnl - self._entry_realized_pnl, 2),
                        "pnl_evidence_eligible": self._journal_pnl_evidence_eligible,
                    },
                )
            except Exception as exc:  # noqa: BLE001
                self.log.warning("SL Hunting journal close failed: %s", exc)
            finally:
                self._open_trade_id = None
                self._pending_journal_exit = None
                self._journal_pnl_evidence_eligible = True

        def after_exit(self, closed_position, reason: str) -> None:
            """Universal post-close hook for the NIFTY leg (fires for stop/target,
            max-loss, square-off, and the agent's EXIT). Normally closes the BankNIFTY
            mirror too (basket) then closes the journal row with basket P&L. When the
            agent cut the NIFTY leg ALONE (exit_leg=NIFTY) and the mirror survives, the
            mirror stays open AND the journal close is DEFERRED so option_pnl still
            captures both legs -- finalized when the mirror closes."""
            # SLH-021: read before the basket close below, which resets the mirror.
            mirror_entry_quality = self._mirror_pos.entry_price_quality if self._mirror_pos.active else None
            super().after_exit(closed_position, reason)
            if not self._suppress_mirror_close:
                try:
                    self._close_bnf_mirror(reason)
                except Exception as exc:  # noqa: BLE001 - mirror close must never block the journal
                    self.log.warning("BNF mirror close failed: %s", exc)
            if self._journal is None:
                return
            if self._open_trade_id is None:
                # SLH-021: no row is open because the pass that placed this entry
                # has not been harvested yet. Park what its row needs, or the
                # trade never reaches the journal at all.
                self._park_close_inside_pass(closed_position, reason, mirror_entry_quality)
                return
            try:
                static = self._journal_exit_static(closed_position, reason)
            except Exception as exc:  # noqa: BLE001
                self.log.warning("SL Hunting journal close failed: %s", exc)
                self._open_trade_id = None
                return
            if self._mirror_pos.active:
                # Any surviving mirror exposure defers the basket journal. This
                # includes a normal BOTH exit whose broker SELL only partly filled,
                # not just an intentional NIFTY-only cut.
                self._pending_journal_exit = static
                return
            self._finalize_journal(static)

        def _park_close_inside_pass(self, closed_position, reason: str, mirror_entry_quality) -> None:
            """SLH-021: keep a trade that opened and closed inside one decision pass.

            A trade's journal row is opened when its pass is HARVESTED. A trade the
            pass entered and the mechanical stop closed before that reached
            after_exit with no row to close, and the harvest then saw a flat
            position and wrote nothing either -- so it was missing from the journal
            AND the decisions log. Measured on 10 Aug, 4 Sep, 15 Sep and 30 Sep
            2026, each an AI_STOP three to four seconds after the fill. SLH-012
            covered only the stale pass whose position was still OPEN.

            The executor's unconsumed entry order is the proof that the in-flight
            pass placed this trade; without one there is nothing to park.
            Best-effort: a failure here must never disturb the close.
            """
            executor = getattr(self, "_executor", None)
            entry_order = getattr(executor, "last_entry_order", None)
            if executor is None or entry_order is None:
                return
            try:
                self._closed_inside_pass = {
                    # The base exit hands over the old position object and starts a
                    # fresh one, so this reference is never mutated again.
                    "position": closed_position,
                    "entry_order": entry_order,
                    "static": self._journal_exit_static(closed_position, reason),
                    "realized_before": float(self._trade_realized_before),
                    "mirror_entry_quality": mirror_entry_quality,
                    "mirror_survived": bool(self._mirror_pos.active),
                }
            except Exception as exc:  # noqa: BLE001 - journaling must never disturb trading
                self.log.warning("SL Hunting journal could not park a close (SLH-021): %s", exc)
            finally:
                executor.last_entry_order = None

        def _arm_post_exit_cooldown_if_flat(self) -> None:
            """Start one full cooldown when this trade's final leg is flat.

            A premise exit may close NIFTY or BankNIFTY first. Partial and
            indeterminate broker exits deliberately retain an active position,
            so they cannot consume this transition early.
            """
            if not self._cooldown_trade_open:
                return
            if self.pos.active or self._mirror_pos.active:
                return
            self._cooldown_trade_open = False
            # Recorded before the cooldown's own early return, so a disabled
            # cooldown does not also switch SLH-020 off.
            self._record_closed_trade()
            if SL_HUNTING_POST_EXIT_COOLDOWN_MINUTES <= 0:
                self._post_exit_cooldown_deadline_monotonic = None
                return
            self._post_exit_cooldown_deadline_monotonic = (
                time.monotonic() + SL_HUNTING_POST_EXIT_COOLDOWN_MINUTES * 60.0
            )

        def _record_closed_trade(self) -> None:
            """SLH-020: remember the trade that just went flat, for the model to see.

            ``booked_pnl`` is the change in ``realized_pnl`` since the entry --
            both basket legs book there, the basis SLH-019's realised_pnl uses.
            ``nifty_when_flat`` comes from the shared store only (never a broker
            call on an exit path) and is omitted when the store holds none.
            Best-effort: the close has already happened, and a failure here
            must never disturb it.
            """
            try:
                now = _ist_now()
                record: dict[str, Any] = {
                    "session_date": now.date().isoformat(),
                    "direction": self._trade_direction,
                    "closed_at": now.strftime("%H:%M:%S"),
                    "booked_pnl": round(float(self.realized_pnl) - self._trade_realized_before, 2),
                }
                spot = float(
                    self.store.get_ltp_by_secid(
                        NIFTY_INDEX_EXCHANGE_SEGMENT,
                        NIFTY_INDEX_SECURITY_ID,
                        fallback=0.0,
                    )
                )
                if spot > 0:
                    record["nifty_when_flat"] = round(spot, 2)
                self._last_closed_trade = record
            except Exception as exc:  # noqa: BLE001 - informational; never disturbs a close
                self.log.warning("SL Hunting: could not record the closed trade (SLH-020): %s", exc)

        def last_closed_trade_today(self) -> dict[str, Any] | None:
            """The last complete trade closed THIS session, or None (SLH-020).

            Read by the agent's executor to put that close in front of the model:
            in position_state while flat, and on an accepted same-side ENTRY
            after a winning exit. Never used to refuse anything -- v5m and v5n
            measured a same-side re-entry after a win as the weak trade, but not
            robustly enough to block it.
            """
            record = self._last_closed_trade
            if not record or record.get("session_date") != _ist_now().date().isoformat():
                return None
            return {key: value for key, value in record.items() if key != "session_date"}

        def post_exit_cooldown_remaining_seconds(self) -> float:
            """Seconds still to run on the post-exit re-entry cooldown (SLH-005).

            0.0 means a new entry is allowed. Read by the agent's entry path
            (`MasterWorkerExecutor.enter`) so a fresh ENTER inside the window is
            REJECTED with a reason the model can see, rather than relying on the
            prompt's judgement-based POST-EXIT RE-ENTRY GATE -- which the live
            journal showed being talked past on 23 and 27 Jul 2026 by relabelling
            the same price structure as a new setup.

            Set `SL_HUNTING_POST_EXIT_COOLDOWN_MINUTES=0` to disable entirely.
            EXITS are never affected: this is consulted on the entry path only.
            """
            deadline = self._post_exit_cooldown_deadline_monotonic
            if SL_HUNTING_POST_EXIT_COOLDOWN_MINUTES <= 0 or deadline is None:
                return 0.0
            return max(deadline - time.monotonic(), 0.0)

        def minimum_strategy_rows(self) -> int:
            """Return how many candles the agent's price-action detectors need to be useful."""
            # Enough derived bars for swings / fibo / structure, with a margin.
            return max(40, int(getattr(SL_HUNTING_INDICATOR_CONFIG, "swing_lookback", 120)) // 2)

        def _compute_entry_sizing(
            self,
            entry_underlying: float,
            stop_underlying: float,
            lot_size: int,
        ) -> SizingDecision:
            """Return the shared hard-budget decision for the NIFTY leg.

            The equal-lot BankNIFTY mirror remains operator-accepted and can
            roughly double total basket risk; this budget applies to NIFTY.

            Entry-drift guard (SLH-031): the agent's ``entry_underlying`` is
            the price it SAW, but the order fills at the live spot. When the
            cached live NIFTY spot sits at least
            ``SL_HUNTING_MAX_ENTRY_DRIFT_POINTS`` WORSE than the agent's entry
            (above it for a LONG, below it for a SHORT), the lots are sized
            from the live spot instead, so the real stop distance -- not the
            stale one -- meets the budget. A favourable drift is ignored, so
            the guard can only ever shrink or refuse a position, never grow it.

            Stop-room guard (SLH-032, off unless
            ``SL_HUNTING_MIN_STOP_ROOM_POINTS`` > 0): an entry whose live spot
            leaves less than that many points to the stop is refused outright.
            """
            room_refusal = self._stop_room_refusal(entry_underlying, stop_underlying)
            if room_refusal is not None:
                self.log.warning("SL Hunting %s", room_refusal)
                return SizingDecision._rejected(
                    room_refusal,
                    lot_size=lot_size,
                    risk_points=abs(entry_underlying - stop_underlying),
                    one_lot_risk=abs(entry_underlying - stop_underlying) * lot_size,
                    budget=SL_HUNTING_RISK_BUDGET,
                    max_lots=SL_HUNTING_MAX_LOTS,
                )
            entry_underlying, drift_points = self._drift_adjusted_entry(entry_underlying, stop_underlying)
            decision = SizingDecision.from_risk_budget(
                entry=entry_underlying,
                stop=stop_underlying,
                lot_size=lot_size,
                budget=SL_HUNTING_RISK_BUDGET,
                max_lots=SL_HUNTING_MAX_LOTS,
            )
            self.log.info(
                "SL Hunting dynamic sizing: entry=%.2f stop=%.2f lot_size=%s "
                "risk_budget=%.0f max_lots=%s -> accepted=%s lots=%s qty=%s.",
                entry_underlying,
                stop_underlying,
                lot_size,
                SL_HUNTING_RISK_BUDGET,
                SL_HUNTING_MAX_LOTS,
                decision.accepted,
                decision.lots,
                decision.quantity,
            )
            if drift_points > 0.0 and not decision.accepted:
                # Name the drift in the refusal the agent reads back, so it
                # learns why a setup that fit the budget on ITS price did not.
                decision = replace(
                    decision,
                    reason=(
                        f"{decision.reason} Sized from the live spot "
                        f"{entry_underlying:.2f}, which had drifted "
                        f"{drift_points:.2f} points against the entry."
                    ),
                )
            return decision

        def _stop_room_refusal(self, entry_underlying: float, stop_underlying: float) -> str | None:
            """Return a refusal reason when the live spot sits too close to the stop.

            Reads the cached live NIFTY spot only (no broker call). Returns
            ``None`` when the guard is off, the cache is empty, the direction
            cannot be told from the stop, or the room is at least the minimum.
            "Room" is how far the live spot is from the stop on the trade's
            side: below the spot for a LONG, above it for a SHORT. A spot
            already through the stop has negative room and is always refused.
            """
            minimum = float(SL_HUNTING_MIN_STOP_ROOM_POINTS)
            if not minimum > 0.0 or stop_underlying == entry_underlying:
                return None
            spot = self.store.get_ltp_by_secid(
                NIFTY_INDEX_EXCHANGE_SEGMENT,
                NIFTY_INDEX_SECURITY_ID,
                fallback=0.0,
            )
            if not (math.isfinite(spot) and spot > 0.0):
                return None
            # A stop below the entry means a LONG; above it, a SHORT.
            is_long = stop_underlying < entry_underlying
            room = (spot - stop_underlying) if is_long else (stop_underlying - spot)
            if room >= minimum:
                return None
            return (
                f"Stop-room guard (SLH-032): the live spot {spot:.2f} leaves only "
                f"{room:.2f} points to the stop {stop_underlying:.2f} (minimum "
                f"{minimum:.2f})."
            )

        def _drift_adjusted_entry(self, entry_underlying: float, stop_underlying: float) -> tuple[float, float]:
            """Return ``(entry_to_size_from, adverse_drift_points)``.

            Reads the live NIFTY spot from the shared cache only (no broker
            call). Returns the agent's own entry and ``0.0`` when the guard is
            off, the cache is empty, the direction cannot be told from the
            stop, or the adverse drift is below the threshold.
            """
            threshold = float(SL_HUNTING_MAX_ENTRY_DRIFT_POINTS)
            if not threshold > 0.0 or stop_underlying == entry_underlying:
                return entry_underlying, 0.0
            spot = self.store.get_ltp_by_secid(
                NIFTY_INDEX_EXCHANGE_SEGMENT,
                NIFTY_INDEX_SECURITY_ID,
                fallback=0.0,
            )
            if not (math.isfinite(spot) and spot > 0.0):
                return entry_underlying, 0.0
            # A stop below the entry means a LONG; above it, a SHORT.
            is_long = stop_underlying < entry_underlying
            adverse = (spot - entry_underlying) if is_long else (entry_underlying - spot)
            if adverse < threshold:
                return entry_underlying, 0.0
            self.log.warning(
                "SL Hunting entry drift (SLH-031): live spot %.2f is %.2f points "
                "against the agent's entry %.2f (threshold %.2f) -- sizing from "
                "the live spot.",
                spot,
                adverse,
                entry_underlying,
                threshold,
            )
            return float(spot), float(adverse)

        def build_strategy_frame(self, ohlc: pd.DataFrame) -> pd.DataFrame:
            """Group 1-minute candles into the agent's timeframe; the agent adds its own indicators."""
            return resample_ohlc_from_1m(ohlc, self.derived_timeframe_minutes)

        def _agent_generation_is_current(self, generation: int) -> bool:
            """Called inside the tool's final execution lock."""
            return generation == self._agent_generation and not self.stop_event.is_set()

        def _invalidate_agent_inference(self, reason: str) -> None:
            """Make every previously issued tool capability stale immediately."""
            with self._agent_action_lock:
                self._agent_generation += 1
            self.log.debug("SL Hunting inference invalidated: %s", reason)

        def _consume_agent_decision(self) -> None:
            """Collect a completed background pass without ever waiting for it.

            The harvest half of the inference cycle: `_start_agent_inference`
            launches a daemon thread and returns immediately; every later poll
            calls this first to pick up the finished decision (log + journal
            it) -- never `join()`ing, so a hung SDK call can never delay the
            stop/target, max-loss, or 15:15 square-off checks that run right
            after.  Any real order the agent placed already happened DURING
            the pass via the locked tool context; a stale generation here only
            skips the bookkeeping, never an order.
            """
            payload = None
            with self._agent_inference_lock:
                thread = self._agent_inference_thread
                if thread is None or thread.is_alive():
                    return
                payload = self._agent_inference_result
                self._agent_inference_thread = None
                self._agent_inference_result = None
            # SLH-021: a trade THIS pass opened that has already closed. Taken
            # before anything can return, so it can never attach to a later pass.
            parked, self._closed_inside_pass = self._closed_inside_pass, None
            if payload is None:
                return
            generation, decision, was_active, strategy_frame, bnf_candles = payload
            opened_a_position = (
                self._journal is not None and self._open_trade_id is None and not was_active and self.pos.active
            )
            closed_inside_pass = parked is not None and self._journal is not None and self._open_trade_id is None
            if generation != self._agent_generation:
                # SLH-012: the guard is about ACTING, not about record-keeping.
                # A stale pass may still have executed a real order through the
                # locked tool context before it went stale, and dropping the
                # whole payload then loses the only record of WHY.
                #
                # That is not merely a missing log line. `_finalize_journal`
                # returns early when `_open_trade_id is None`, so a trade whose
                # open row was skipped here gets no close row either -- it is
                # absent from the per-trade journal entirely, which is what the
                # reflection coach reads. Measured on 2026-08-26: the 09:15 long
                # executed, the pass was discarded as stale generation 2, and the
                # trade (+842.25, closed by the mechanical stop) never reached the
                # journal in any form.
                #
                # So when a stale pass left a position open, still record it --
                # the decision is stale as GUIDANCE but it is the accurate
                # account of an order that really happened, and
                # `_tool_authoritative` has already forced it to match what
                # executed. Nothing here acts: no order is placed, and a stale
                # pass that opened nothing is still simply dropped.
                if not opened_a_position and not closed_inside_pass:
                    self.log.info("Discarding late SL Hunting result for stale generation %s.", generation)
                    return
                self.log.warning(
                    "Late SL Hunting result for stale generation %s %s; "
                    "recording its journal row and decision so the trade is not invisible to "
                    "the coach. The decision is stale as guidance and was NOT acted on.",
                    generation,
                    "left a position OPEN" if opened_a_position else "opened a trade that has already CLOSED (SLH-021)",
                )
            if decision.action != "HOLD":
                self.log.info(
                    "SL Hunting AI: %s (conf=%d, setup=%s) stop=%s target=%s :: %s",
                    decision.action,
                    decision.confidence,
                    decision.setup,
                    decision.stop,
                    decision.target,
                    decision.reasoning,
                )
            if self._decisions_path is not None:
                try:
                    SL_HUNTING_JOURNAL_MODULE.append_decision(
                        self._decisions_path,
                        SL_HUNTING_JOURNAL_MODULE.make_decision_record(decision, strategy_frame, bnf_candles),
                    )
                except Exception as exc:
                    self.log.warning("SL Hunting decision-log failed: %s", exc)
            if closed_inside_pass:
                self._journal_closed_inside_pass(decision, strategy_frame, bnf_candles, parked)
            # Re-checked: a parked row deferred behind a surviving mirror still owns
            # the open row id, and a second row must never overwrite it.
            if opened_a_position and self._open_trade_id is None:
                self._journal_open_row(decision, strategy_frame, bnf_candles)

        def _start_agent_inference(self, strategy_frame: pd.DataFrame, bnf_candles: pd.DataFrame | None) -> bool:
            """Start one daemon inference pass; return immediately to the risk loop.

            At most one pass exists at a time (returns False while one is
            running).  Bumping the generation counter first makes every
            previously issued tool capability stale, and deep-copying both
            frames gives the pass an immutable market snapshot the fetcher
            thread cannot mutate mid-inference.
            """
            with self._agent_inference_lock:
                if self._agent_inference_thread is not None:
                    return False
                with self._agent_action_lock:
                    self._agent_generation += 1
                    generation = self._agent_generation
                    was_active = self.pos.active
                nifty_snapshot = strategy_frame.copy(deep=True)
                bnf_snapshot = bnf_candles.copy(deep=True) if bnf_candles is not None else None
                history_levels: list[tuple[Any, float]] | None = getattr(self, "_up_run_history", None)
                up_run_history = tuple(history_levels) if history_levels else None

                def _run_agent() -> None:
                    """Background thread body: get one decision and leave it for the worker to collect.

                    The result carries its ``generation`` number, so an answer that arrives
                    after a stop or square-off is recognised as out of date.
                    """
                    decision = self.agent.decide(
                        nifty_snapshot,
                        self._executor,
                        bnf_candles=bnf_snapshot,
                        live_active=bool(self.live_trading),
                        broker=LIVE_BROKER,
                        generation=generation,
                        generation_is_current=self._agent_generation_is_current,
                        execution_lock=self._agent_action_lock,
                        up_run_history=up_run_history,
                    )
                    with self._agent_inference_lock:
                        self._agent_inference_result = (
                            generation,
                            decision,
                            was_active,
                            nifty_snapshot,
                            bnf_snapshot,
                        )

                self._agent_inference_thread = threading.Thread(
                    target=_run_agent,
                    name="sl-hunting-inference",
                    daemon=True,
                )
                self._agent_inference_thread.start()
                return True

        def process_strategy_frame(self, strategy_frame: pd.DataFrame) -> None:
            """Run one poll: collect a finished decision, enforce the stop, maybe ask again.

            The order matters. The stop and target are checked on EVERY poll, before the
            entry cutoff and before the agent, so protection never waits for the model.
            The agent itself is asked at most once per completed candle.
            """
            if strategy_frame is None or strategy_frame.empty:
                return

            # Harvest only completed work. This never joins or waits, so the
            # mechanical stop/max-loss/square-off path remains responsive.
            self._consume_agent_decision()

            # Enforce the agent's UNDERLYING stop/target on EVERY poll (not just once
            # per bar), so the configured risk guard stays active between the agent's
            # bar-cadence decisions -- the agent only re-decides per completed bar, so
            # we cannot wait for it to call EXIT. Mirrors CPR Algo 3's spot stop/target
            # check; _get_underlying_spot reads the live LTP cache.
            # SLH-027: by default the STOP is judged on the last completed candle's
            # close (plus an intrabar backstop) instead of on the live price; the
            # target still fires on a touch.
            if self.pos.active:
                spot = self._get_underlying_spot(fallback=0.0)
                if spot > 0:
                    if self._stop_on_close:
                        try:
                            last_close = self._last_close_since_entry(strategy_frame)
                        except Exception as exc:  # noqa: BLE001 - never lose the stop
                            # A frame the helper cannot read must not switch the
                            # stop OFF: judge it on the live price this poll,
                            # exactly as the intrabar stop always did.
                            self.log.warning(
                                "SL Hunting closing-stop read failed (%s); using spot=%.2f as the close this poll.",
                                exc,
                                spot,
                            )
                            last_close = spot
                        fired = SL_HUNTING_EXECUTOR_MODULE.closing_stop_or_target_hit(
                            self.pos.direction,
                            self.pos.entry_underlying,
                            self.pos.stop_underlying,
                            self.pos.target_underlying,
                            spot,
                            last_close,
                            self._stop_backstop_multiple,
                        )
                        hit = fired[0] if fired else None
                        if fired and fired[1] == "close":
                            self.log.info(
                                "SL Hunting %s: a completed candle closed at %.2f beyond the "
                                "stop %.2f (spot=%.2f); exiting.",
                                hit,
                                last_close,
                                self.pos.stop_underlying,
                                spot,
                            )
                        elif fired and fired[1] == "backstop":
                            self.log.info(
                                "SL Hunting %s: spot=%.2f reached the intrabar backstop "
                                "(%gx the stop distance, stop %.2f); exiting.",
                                hit,
                                spot,
                                self._stop_backstop_multiple,
                                self.pos.stop_underlying,
                            )
                        elif hit:
                            self.log.info("SL Hunting %s hit at spot=%.2f; exiting.", hit, spot)
                    else:
                        hit = SL_HUNTING_EXECUTOR_MODULE.stop_or_target_hit(
                            self.pos.direction, self.pos.stop_underlying, self.pos.target_underlying, spot
                        )
                        if hit:
                            self.log.info("SL Hunting %s hit at spot=%.2f; exiting.", hit, spot)
                    if hit:
                        self._invalidate_agent_inference(hit)
                        with self._agent_action_lock:
                            self.exit_position(hit)
                        return

            # No NEW positions at/after the entry cutoff (default 10:30). If we are FLAT
            # past the cutoff, don't consult the agent at all -- it could only ENTER, and
            # skipping it also saves the per-bar LLM call all afternoon. An OPEN position
            # is unaffected: the per-poll stop/target above, a discretionary AI exit
            # below, max-loss, and the 15:15 square-off all still run, so exits and the
            # force-square-off gate are NEVER blocked by this.
            if not self.pos.active and is_after_time(self.no_new_entry_hour, self.no_new_entry_minute):
                return

            # Only call the agent when a NEW bar has completed since last time.
            latest_bar = strategy_frame["timestamp"].iloc[-1]
            if latest_bar == self._last_decision_bar:
                return
            self._last_decision_bar = latest_bar

            # Optional BankNIFTY for the agent's NF/BNF cross-confirmation. Fetched
            # on-demand via the shared broker (same fetch_index_1m_ohlc path as the
            # central fetcher / CPR Algo 3). A flat worker skips the decision when
            # this stream is unavailable or timestamp-skewed; an open worker may
            # still use the NIFTY-only pass for a discretionary EXIT.
            bnf_candles = None
            bnf_ready = not self._use_bnf
            if self._use_bnf:
                # NOT reset per bar, deliberately. Inference runs on its own
                # thread with a 90s deadline, so the order tool for bar N can
                # fire AFTER bar N+1 has started; clearing the close here left
                # that entry unmirrored, which is the very thing the
                # entry-evaluation guard below exists to prevent. Staleness is
                # already bounded by that guard (a FLAT worker never evaluates
                # an entry without aligned BankNIFTY data) plus the deadline,
                # so the value can only ever be a bar or two old.
                try:
                    bnf_1m = self.broker.fetch_index_1m_ohlc(
                        BANKNIFTY_INDEX_SECURITY_ID,
                        BANKNIFTY_INDEX_EXCHANGE_SEGMENT,
                        BANKNIFTY_INDEX_INSTRUMENT_TYPE,
                    )
                    bnf_candles = resample_ohlc_from_1m(bnf_1m, self.derived_timeframe_minutes)
                    if bnf_candles is not None and not bnf_candles.empty:
                        bnf_latest_bar = bnf_candles["timestamp"].iloc[-1]
                        if bnf_latest_bar == latest_bar:
                            bnf_ready = True
                            # Remember only an aligned BankNIFTY close for the
                            # mirror's ATM pick (no stale cross-index mirror).
                            self._last_bnf_close = float(bnf_candles["close"].iloc[-1])
                        else:
                            self.log.warning(
                                "BankNIFTY latest bar %s is not aligned with NIFTY %s; cross-index input is discarded.",
                                bnf_latest_bar,
                                latest_bar,
                            )
                            bnf_candles = None
                except Exception as exc:
                    self.log.warning("BankNIFTY fetch failed (%s); cross-index input is unavailable this bar.", exc)

            # A flat worker must not create an unmirrored NIFTY position from a
            # stale/missing BankNIFTY confirmation. Open positions may still ask
            # the agent for a discretionary EXIT; their mechanical risk checks
            # already ran above and never depend on BankNIFTY availability.
            if self._use_bnf and not bnf_ready and not self.pos.active:
                self.log.warning("SL Hunting entry evaluation skipped: current/aligned BankNIFTY data is required.")
                return

            self._refresh_up_run_history()

            # Inference runs on its own daemon thread. At most one pass exists;
            # later polls keep enforcing hard risk and only harvest when complete.
            self._start_agent_inference(strategy_frame, bnf_candles)

        def _refresh_up_run_history(self) -> None:
            """v6e: fetch earlier sessions' NIFTY 3:15 levels once per session.

            One REST call of `SL_HUNTING_UP_RUN_LOOKBACK_DAYS` (default 10) calendar
            days, reduced to (date, 3:15 level) pairs for the days BEFORE today and
            cached for the rest of the session. A failure is never fatal: the agent
            then counts from the shared frame alone (as before), and the fetch is
            retried no sooner than five minutes later so a broken feed does not add a
            REST call to every bar.
            """
            today = datetime.now().date()
            if self._up_run_history_date == today:
                return
            if time.monotonic() < self._up_run_history_retry_at:
                return
            try:
                frame = self.broker.fetch_index_1m_ohlc(
                    NIFTY_INDEX_SECURITY_ID,
                    NIFTY_INDEX_EXCHANGE_SEGMENT,
                    NIFTY_INDEX_INSTRUMENT_TYPE,
                    lookback_days=self._up_run_lookback_days,
                )
                levels = SL_HUNTING_INDICATORS_MODULE.session_315_levels(frame)
            except Exception as exc:
                self._up_run_history_retry_at = time.monotonic() + 300.0
                self.log.warning(
                    "SL Hunting up-run history fetch failed (%s); v6e counts from the "
                    "shared %d-day frame until a retry succeeds.",
                    exc,
                    INTRADAY_LOOKBACK_DAYS,
                )
                return
            self._up_run_history = [(day, level) for day, level in levels if day < today]
            self._up_run_history_date = today
            self.log.info(
                "SL Hunting up-run history: %d earlier session(s) over %d days.",
                len(self._up_run_history),
                self._up_run_lookback_days,
            )

    SLHuntingAIWorker.__name__ = "SLHuntingAIWorker"
    SLHuntingAIWorker.__qualname__ = "SLHuntingAIWorker"
    # Wire the live-trading flag lookup (same pattern as every other strategy).
    STRATEGY_ENV_PREFIX["SL Hunting AI"] = "SL_HUNTING"


# =============================================================================
# END-OF-DAY HELPERS
# =============================================================================

# Export EVERY name, underscored helpers and imports included, so the root
# facade's `from trading_runtime.<module> import *` recreates the old
# single-module namespace (see nifty_multi_strategy_master.py).
__all__ = [name for name in globals() if not name.startswith("__")]
