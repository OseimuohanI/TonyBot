"""Causal Market Structure Shift (MSS), Double BOS, and Inducement detectors."""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from src.config import StrategyConfig
from src.types import BreakType, Direction, Inducement, StructureBreak, SwingPoint


def detect_structure_breaks(
    df: pd.DataFrame,
    swings: list[SwingPoint],
    cfg: StrategyConfig,
) -> list[StructureBreak]:
    """Causally detect all Market Structure Shifts (MSS) and Double Breaks of Structure (Double BOS).

    Strict Tony Iyke rules enforced:
    - Single BOS is IGNORED (only MSS for reversals and Double BOS >= 2 zones for continuations).
    - Levels are anchored on regular wick tips (news spikes excluded).
    - Breaks require a candle BODY CLOSE beyond the swing wick tip.
    - Strictly causal: bar `i` only sees swings with `confirmed_idx <= i`.
    """
    n = len(df)
    if n == 0 or not swings:
        return []

    closes = df["close"].to_numpy(dtype=float)
    highs = df["high"].to_numpy(dtype=float)
    lows = df["low"].to_numpy(dtype=float)
    timestamps = df["timestamp"].tolist()

    # Index swings by confirmation bar so lookup inside causal loop is O(1)
    by_conf: dict[int, list[SwingPoint]] = {}
    for s in swings:
        if s.is_news_spike and cfg.exclude_news_manipulation_wicks:
            continue
        by_conf.setdefault(s.confirmed_idx, []).append(s)

    active_highs: list[SwingPoint] = []
    active_lows: list[SwingPoint] = []
    broken_high_bars: set[int] = set()
    broken_low_bars: set[int] = set()

    # Running local structural trend state
    local_trend: Direction = Direction.NEUTRAL
    breaks: list[StructureBreak] = []

    for i in range(n):
        if i in by_conf:
            for s in by_conf[i]:
                if s.kind == "HIGH":
                    active_highs.append(s)
                    # Update local bearish/bullish structure classification from confirmed sequence
                    if len(active_highs) >= 2 and len(active_lows) >= 2:
                        if active_highs[-1].price > active_highs[-2].price and active_lows[-1].price >= active_lows[-2].price:
                            local_trend = Direction.LONG
                        elif active_highs[-1].price <= active_highs[-2].price and active_lows[-1].price < active_lows[-2].price:
                            local_trend = Direction.SHORT
                else:
                    active_lows.append(s)
                    if len(active_highs) >= 2 and len(active_lows) >= 2:
                        if active_lows[-1].price < active_lows[-2].price and active_highs[-1].price <= active_highs[-2].price:
                            local_trend = Direction.SHORT
                        elif active_lows[-1].price > active_lows[-2].price and active_highs[-1].price >= active_highs[-2].price:
                            local_trend = Direction.LONG

        c = closes[i]
        # Keep only recent unbroken swings (last 12 swings prevents stale ancient levels)
        unbroken_highs = [s for s in active_highs[-12:] if s.bar_idx not in broken_high_bars]
        unbroken_lows = [s for s in active_lows[-12:] if s.bar_idx not in broken_low_bars]

        # --- Check Bullish Breaks (close above prior swing high(s)) ---
        newly_broken_highs = [
            s for s in unbroken_highs if (c > s.price if cfg.require_body_close_for_mss else highs[i] > s.price)
        ]
        if newly_broken_highs:
            for s in newly_broken_highs:
                broken_high_bars.add(s.bar_idx)

            # Find lowest low origin since the earliest broken swing high
            earliest_ref = min(s.bar_idx for s in newly_broken_highs)
            search_slice_lows = lows[earliest_ref : i + 1]
            origin_offset = int(np.argmin(search_slice_lows))
            origin_bar = earliest_ref + origin_offset
            origin_price = float(lows[origin_bar])

            # Classify: MSS (reversal from bearish/downleg) vs Double BOS (>= 2 broken highs)
            # Note: A single break during a bullish trend is a SINGLE BOS -> IGNORED!
            is_reversal_from_down = (
                local_trend == Direction.SHORT
                or (
                    len(active_lows) >= 2
                    and active_lows[-1].price < active_lows[-2].price
                    and active_lows[-1].bar_idx >= earliest_ref
                )
            )
            if is_reversal_from_down:
                breaks.append(
                    StructureBreak(
                        break_type=BreakType.MSS,
                        direction=Direction.LONG,
                        break_bar_idx=i,
                        timestamp=timestamps[i],
                        broken_levels=tuple(sorted(s.price for s in newly_broken_highs)),
                        origin_bar_idx=origin_bar,
                        origin_price=origin_price,
                        swing_indices_broken=tuple(s.bar_idx for s in newly_broken_highs),
                    )
                )
                local_trend = Direction.LONG
            elif len(newly_broken_highs) >= 2:
                breaks.append(
                    StructureBreak(
                        break_type=BreakType.DOUBLE_BOS,
                        direction=Direction.LONG,
                        break_bar_idx=i,
                        timestamp=timestamps[i],
                        broken_levels=tuple(sorted(s.price for s in newly_broken_highs)),
                        origin_bar_idx=origin_bar,
                        origin_price=origin_price,
                        swing_indices_broken=tuple(s.bar_idx for s in newly_broken_highs),
                    )
                )
                local_trend = Direction.LONG

        # --- Check Bearish Breaks (close below prior swing low(s)) ---
        newly_broken_lows = [
            s for s in unbroken_lows if (c < s.price if cfg.require_body_close_for_mss else lows[i] < s.price)
        ]
        if newly_broken_lows:
            for s in newly_broken_lows:
                broken_low_bars.add(s.bar_idx)

            earliest_ref = min(s.bar_idx for s in newly_broken_lows)
            search_slice_highs = highs[earliest_ref : i + 1]
            origin_offset = int(np.argmax(search_slice_highs))
            origin_bar = earliest_ref + origin_offset
            origin_price = float(highs[origin_bar])

            is_reversal_from_up = (
                local_trend == Direction.LONG
                or (
                    len(active_highs) >= 2
                    and active_highs[-1].price > active_highs[-2].price
                    and active_highs[-1].bar_idx >= earliest_ref
                )
            )
            if is_reversal_from_up:
                breaks.append(
                    StructureBreak(
                        break_type=BreakType.MSS,
                        direction=Direction.SHORT,
                        break_bar_idx=i,
                        timestamp=timestamps[i],
                        broken_levels=tuple(sorted((s.price for s in newly_broken_lows), reverse=True)),
                        origin_bar_idx=origin_bar,
                        origin_price=origin_price,
                        swing_indices_broken=tuple(s.bar_idx for s in newly_broken_lows),
                    )
                )
                local_trend = Direction.SHORT
            elif len(newly_broken_lows) >= 2:
                breaks.append(
                    StructureBreak(
                        break_type=BreakType.DOUBLE_BOS,
                        direction=Direction.SHORT,
                        break_bar_idx=i,
                        timestamp=timestamps[i],
                        broken_levels=tuple(sorted((s.price for s in newly_broken_lows), reverse=True)),
                        origin_bar_idx=origin_bar,
                        origin_price=origin_price,
                        swing_indices_broken=tuple(s.bar_idx for s in newly_broken_lows),
                    )
                )
                local_trend = Direction.SHORT

    return breaks


def detect_inducement_for_break(
    df: pd.DataFrame,
    brk: StructureBreak,
    max_bar_idx: int,
    cfg: StrategyConfig,
    max_wait_bars: int = 32,
) -> Optional[Inducement]:
    """Causally detect the first valid post-break Inducement (single-candle OR multi-candle).

    Verified against `c2_03` (XAUUSD 15m single-candle IDM), `cb_02b` (GBPJPY 15m),
    `c1_05` (multi-candle IDM), and `q06` (80-95% continuation break rule).

    Strictly causal: only reads bars in `[brk.break_bar_idx, min(max_bar_idx, brk.break_bar_idx + max_wait_bars)]`.
    Returns the earliest confirmed Inducement, or None if not yet confirmed by `max_bar_idx`.
    """
    end_idx = min(max_bar_idx, brk.break_bar_idx + max_wait_bars, len(df) - 1)
    if end_idx <= brk.break_bar_idx + 1:
        return None

    highs = df["high"].to_numpy(dtype=float)
    lows = df["low"].to_numpy(dtype=float)
    timestamps = df["timestamp"].tolist()

    if brk.direction == Direction.LONG:
        peak_high = float(highs[brk.break_bar_idx])
        in_pullback = False
        pullback_low = float("inf")
        pullback_bar = -1
        pullback_start = -1

        for j in range(brk.break_bar_idx + 1, end_idx + 1):
            if not in_pullback:
                if highs[j] > peak_high:
                    peak_high = float(highs[j])
                # First pullback candle making a lower low than previous bar (color-agnostic!)
                if lows[j] < lows[j - 1]:
                    in_pullback = True
                    pullback_start = j
                    pullback_low = float(lows[j])
                    pullback_bar = j
            else:
                if lows[j] < pullback_low:
                    pullback_low = float(lows[j])
                    pullback_bar = j
                # Continuation push above pre-pullback high confirms Inducement
                broke_extreme = highs[j] > peak_high
                denom = max(peak_high - pullback_low, 1e-12)
                push_ratio = (float(highs[j]) - pullback_low) / denom
                if broke_extreme or (not cfg.require_continuation_break and push_ratio >= 0.90):
                    is_single = (j - pullback_start) <= 2
                    if is_single and not cfg.allow_single_candle_inducement:
                        return None
                    return Inducement(
                        direction=Direction.LONG,
                        level=pullback_low,
                        pullback_bar_idx=pullback_bar,
                        confirmed_bar_idx=j,
                        timestamp=timestamps[pullback_bar],
                        is_single_candle=is_single,
                        broke_prior_extreme=bool(broke_extreme),
                        push_ratio=float(push_ratio),
                        pre_pullback_extreme=peak_high,
                    )
    else:
        trough_low = float(lows[brk.break_bar_idx])
        in_pullback = False
        pullback_high = float("-inf")
        pullback_bar = -1
        pullback_start = -1

        for j in range(brk.break_bar_idx + 1, end_idx + 1):
            if not in_pullback:
                if lows[j] < trough_low:
                    trough_low = float(lows[j])
                # First pullback candle making a higher high than previous bar (color-agnostic!)
                if highs[j] > highs[j - 1]:
                    in_pullback = True
                    pullback_start = j
                    pullback_high = float(highs[j])
                    pullback_bar = j
            else:
                if highs[j] > pullback_high:
                    pullback_high = float(highs[j])
                    pullback_bar = j
                broke_extreme = lows[j] < trough_low
                denom = max(pullback_high - trough_low, 1e-12)
                push_ratio = (pullback_high - float(lows[j])) / denom
                if broke_extreme or (not cfg.require_continuation_break and push_ratio >= 0.90):
                    is_single = (j - pullback_start) <= 2
                    if is_single and not cfg.allow_single_candle_inducement:
                        return None
                    return Inducement(
                        direction=Direction.SHORT,
                        level=pullback_high,
                        pullback_bar_idx=pullback_bar,
                        confirmed_bar_idx=j,
                        timestamp=timestamps[pullback_bar],
                        is_single_candle=is_single,
                        broke_prior_extreme=bool(broke_extreme),
                        push_ratio=float(push_ratio),
                        pre_pullback_extreme=trough_low,
                    )

    return None
