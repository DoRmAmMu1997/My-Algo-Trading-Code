"""Turns a strategy's rules into yes/no for every candle, all candles at once."""

from __future__ import annotations

import numpy as np

from strategy_sandbox.candle_store import Bars
from strategy_sandbox.indicator_catalog import compute
from strategy_sandbox.strategy_spec import Block, Condition, Operand


def _earlier(values: np.ndarray, count: int) -> np.ndarray:
    """Each candle gets the value of ``count`` candles before it; the first few get none."""

    if count == 0:
        return values
    return np.concatenate([np.full(min(count, len(values)), np.nan), values[:-count]])


def operand_values(bars: Bars, operand: Operand) -> np.ndarray:
    """One number per candle for a price, an indicator line or a fixed number."""

    if operand.kind == "number":
        return np.full(len(bars.frame), operand.value)
    if operand.kind == "price":
        values = bars.frame[operand.field].to_numpy(float)
    else:
        values = compute(bars, operand.id, operand.params or {})[operand.line]
    return _earlier(values, operand.ago)


def _condition_mask(bars: Bars, condition: Condition) -> np.ndarray:
    """Comparing with NaN is always False, so an unknown value can never give a signal."""

    now = operand_values(bars, condition.left)
    before = _earlier(now, 1)
    if condition.right is None:
        return now > before if condition.op == "rising" else now < before
    other = operand_values(bars, condition.right)
    other_before = _earlier(other, 1)
    if condition.op == "above":
        return now > other
    if condition.op == "below":
        return now < other
    if condition.op == "crosses_above":
        return (now > other) & (before <= other_before)
    return (now < other) & (before >= other_before)


def block_mask(bars: Bars, block: Block) -> np.ndarray:
    """Where the block's rules hold. A block without rules holds nowhere."""

    if not block.conditions:
        return np.zeros(len(bars.frame), dtype=bool)
    masks = [_condition_mask(bars, condition) for condition in block.conditions]
    return np.logical_and.reduce(masks) if block.match == "all" else np.logical_or.reduce(masks)
