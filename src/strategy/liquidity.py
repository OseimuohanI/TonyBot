"""Class 3 Liquidity & Take-Profit (Draw on Liquidity) detectors + approach-quality metrics.

Implements all 4 Tony Iyke liquidity types (verified against c3_01..c3_07):
  1. Trendline Liquidity (TLL — ~80% of setups): targets origin/base of the opposing trendline.
  2. Ranging Liquidity (BSL / SSL): strict opposite range boundary ("nowhere further, nowhere before").
  3. Equal Highs / Equal Lows (EQH / EQL): horizontal sweep target.
  4. Last High / Last Low before POI trigger: immediate pre-pullback structural extreme.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from src.config import StrategyConfig
from src.types import Direction, LiquidityTarget, LiquidityType, SwingPoint


def _fit_trendline_r2(xs: np.ndarray, ys: np.ndarray) -> tuple[float, float]:
    """Return (slope, r2) for a 1D OLS line fit."""
    if len(xs) < 2:
        return 0.0, 0.0
    x_mean = float(np.mean(xs))
    y_mean = float(np.mean(ys))
    ss_xx = float(np.sum((xs - x_mean) ** 2))
    if ss_xx <= 1e-12:
        return 0.0, 0.0
    slope = float(np.sum((xs - x_mean) * (ys - y_mean)) / ss_xx)
    intercept = y_mean - slope * x_mean
    y_hat = slope * xs + intercept
    ss_res = float(np.sum((ys - y_hat) ** 2))
    ss_tot = float(np.sum((ys - y_mean) ** 2))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-12 else 1.0
    return slope, float(max(0.0, min(1.0, r2)))


def detect_trendline_liquidity(
    swings: list[SwingPoint],
    direction: Direction,
    eval_bar_idx: int,
    entry_price: float,
    lookback_bars: int = 160,
) -> Optional[LiquidityTarget]:
    """Detect opposing Trendline Liquidity (TLL) and return its origin/base price.

    - For LONG setups: look for >= 3 falling regular swing highs (LH sequence) above entry;
      target = the origin (highest swing high where the descending TLL started).
    - For SHORT setups: look for >= 3 rising regular swing lows (HL sequence) below entry;
      target = the origin (lowest swing low where the ascending TLL started).
    """
    min_bar = max(0, eval_bar_idx - lookback_bars)
    want_kind = "HIGH" if direction == Direction.LONG else "LOW"
    pts = [
        s
        for s in swings
        if s.confirmed_idx <= eval_bar_idx
        and s.bar_idx >= min_bar
        and not s.is_news_spike
        and s.kind == want_kind
    ]
    if len(pts) < 3:
        return None

    # Walk backward from the most recent swing to find the longest monotonic TLL chain
    chain = [pts[-1]]
    for s in reversed(pts[:-1]):
        if direction == Direction.LONG and s.price > chain[-1].price:
            chain.append(s)
        elif direction == Direction.SHORT and s.price < chain[-1].price:
            chain.append(s)
        else:
            if len(chain) >= 3:
                break
            chain = [s]

    if len(chain) < 3:
        return None

    chain.reverse()  # chronological: chain[0] is the trendline origin!
    xs = np.array([s.bar_idx for s in chain], dtype=float)
    ys = np.array([s.price for s in chain], dtype=float)
    slope, r2 = _fit_trendline_r2(xs, ys)

    if direction == Direction.LONG and (slope >= 0 or r2 < 0.70):
        return None
    if direction == Direction.SHORT and (slope <= 0 or r2 < 0.70):
        return None

    origin = chain[0]
    if direction == Direction.LONG and origin.price <= entry_price:
        return None
    if direction == Direction.SHORT and origin.price >= entry_price:
        return None

    return LiquidityTarget(
        liquidity_type=LiquidityType.TRENDLINE,
        direction=direction,
        target_price=origin.price,
        anchor_bar_idx=origin.bar_idx,
        touch_count=len(chain),
        fit_r2=r2,
    )


def detect_ranging_liquidity(
    swings: list[SwingPoint],
    direction: Direction,
    eval_bar_idx: int,
    entry_price: float,
    atr: float,
    lookback_bars: int = 120,
) -> Optional[LiquidityTarget]:
    """Detect bounded horizontal consolidation (BSL/SSL) per Class 3 NZDCAD 4H (`c3_06`).

    Requires >= 2 highs clustered within 0.55 * ATR AND >= 2 lows clustered within 0.55 * ATR.
    Target is strictly the opposite range boundary ("nowhere further, nowhere before").
    """
    min_bar = max(0, eval_bar_idx - lookback_bars)
    recent = [
        s
        for s in swings
        if s.confirmed_idx <= eval_bar_idx and s.bar_idx >= min_bar and not s.is_news_spike
    ]
    highs = [s for s in recent if s.kind == "HIGH"][-4:]
    lows = [s for s in recent if s.kind == "LOW"][-4:]
    if len(highs) < 2 or len(lows) < 2:
        return None

    tol = 0.55 * max(atr, 1e-12)
    h_prices = [s.price for s in highs]
    l_prices = [s.price for s in lows]

    # Check if top >= 2 highs and bottom >= 2 lows form horizontal bands
    top_h = sorted(h_prices, reverse=True)[:2]
    bot_l = sorted(l_prices)[:2]
    if (top_h[0] - top_h[1]) > tol or (bot_l[1] - bot_l[0]) > tol:
        return None

    range_high = float(np.mean(top_h))
    range_low = float(np.mean(bot_l))
    if (range_high - range_low) < 1.5 * max(atr, 1e-12):
        return None

    if direction == Direction.LONG and range_high > entry_price:
        return LiquidityTarget(
            liquidity_type=LiquidityType.RANGING,
            direction=direction,
            target_price=range_high,
            anchor_bar_idx=highs[-1].bar_idx,
            touch_count=len(highs) + len(lows),
            fit_r2=1.0,
            range_low=range_low,
            range_high=range_high,
        )
    if direction == Direction.SHORT and range_low < entry_price:
        return LiquidityTarget(
            liquidity_type=LiquidityType.RANGING,
            direction=direction,
            target_price=range_low,
            anchor_bar_idx=lows[-1].bar_idx,
            touch_count=len(highs) + len(lows),
            fit_r2=1.0,
            range_low=range_low,
            range_high=range_high,
        )
    return None


def detect_equal_extremes(
    swings: list[SwingPoint],
    direction: Direction,
    eval_bar_idx: int,
    entry_price: float,
    atr: float,
    lookback_bars: int = 120,
) -> Optional[LiquidityTarget]:
    """Detect Equal Highs (EQH) or Equal Lows (EQL) within 0.25 * ATR (`c3_05`)."""
    min_bar = max(0, eval_bar_idx - lookback_bars)
    want_kind = "HIGH" if direction == Direction.LONG else "LOW"
    pts = [
        s
        for s in swings
        if s.confirmed_idx <= eval_bar_idx
        and s.bar_idx >= min_bar
        and not s.is_news_spike
        and s.kind == want_kind
    ]
    if len(pts) < 2:
        return None

    tol = 0.25 * max(atr, 1e-12)
    best: Optional[LiquidityTarget] = None
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            if abs(pts[i].price - pts[j].price) <= tol:
                lvl = max(pts[i].price, pts[j].price) if direction == Direction.LONG else min(pts[i].price, pts[j].price)
                if direction == Direction.LONG and lvl > entry_price:
                    cand = LiquidityTarget(
                        liquidity_type=LiquidityType.EQUAL_EXTREMES,
                        direction=direction,
                        target_price=lvl,
                        anchor_bar_idx=pts[j].bar_idx,
                        touch_count=2,
                        fit_r2=1.0,
                    )
                    if best is None or cand.target_price < best.target_price:
                        best = cand
                elif direction == Direction.SHORT and lvl < entry_price:
                    cand = LiquidityTarget(
                        liquidity_type=LiquidityType.EQUAL_EXTREMES,
                        direction=direction,
                        target_price=lvl,
                        anchor_bar_idx=pts[j].bar_idx,
                        touch_count=2,
                        fit_r2=1.0,
                    )
                    if best is None or cand.target_price > best.target_price:
                        best = cand
    return best


def detect_last_extreme_before_poi(
    df: pd.DataFrame,
    direction: Direction,
    break_bar_idx: int,
    eval_bar_idx: int,
    entry_price: float,
) -> Optional[LiquidityTarget]:
    """Type 4 Liquidity (`c3_07`): Last High (buys) or Last Low (sells) formed before POI tap."""
    if eval_bar_idx <= break_bar_idx:
        return None
    if direction == Direction.LONG:
        slice_h = df["high"].iloc[break_bar_idx : eval_bar_idx + 1].to_numpy(dtype=float)
        off = int(np.argmax(slice_h))
        lvl = float(slice_h[off])
        if lvl > entry_price:
            return LiquidityTarget(
                liquidity_type=LiquidityType.LAST_EXTREME,
                direction=direction,
                target_price=lvl,
                anchor_bar_idx=break_bar_idx + off,
                touch_count=1,
            )
    else:
        slice_l = df["low"].iloc[break_bar_idx : eval_bar_idx + 1].to_numpy(dtype=float)
        off = int(np.argmin(slice_l))
        lvl = float(slice_l[off])
        if lvl < entry_price:
            return LiquidityTarget(
                liquidity_type=LiquidityType.LAST_EXTREME,
                direction=direction,
                target_price=lvl,
                anchor_bar_idx=break_bar_idx + off,
                touch_count=1,
            )
    return None


def select_take_profit_target(
    df: pd.DataFrame,
    swings: list[SwingPoint],
    direction: Direction,
    break_bar_idx: int,
    eval_bar_idx: int,
    entry_price: float,
    sl_price: float,
    htf_cycle_target: Optional[float],
    atr: float,
    cfg: StrategyConfig,
    min_rr_floor: float = 1.5,
) -> Optional[LiquidityTarget]:
    """Select the Take Profit target following Tony Iyke's Class 3 & Class 4 rules."""
    risk = abs(entry_price - sl_price)
    if risk <= 1e-12:
        return None

    # Swing mode: hold directly to HTF cycle target (as in GBPJPY 5-trade stacking cb_03)
    if cfg.tp_mode == "htf_cycle" and htf_cycle_target is not None:
        reward = (htf_cycle_target - entry_price) if direction == Direction.LONG else (entry_price - htf_cycle_target)
        if reward >= min_rr_floor * risk:
            return LiquidityTarget(
                liquidity_type=LiquidityType.HTF_CYCLE,
                direction=direction,
                target_price=htf_cycle_target,
                anchor_bar_idx=eval_bar_idx,
            )

    # Intraday nearest Draw-on-Liquidity mode (Class 3 + Class 4 01:12:10)
    candidates: list[LiquidityTarget] = []
    enabled_types = set(cfg.tp_liquidity_types)

    if "trendline_liquidity" in enabled_types:
        tll = detect_trendline_liquidity(swings, direction, eval_bar_idx, entry_price)
        if tll is not None:
            candidates.append(tll)
    if "ranging_liquidity" in enabled_types:
        rng = detect_ranging_liquidity(swings, direction, eval_bar_idx, entry_price, atr)
        if rng is not None:
            candidates.append(rng)
    if "equal_highs_lows" in enabled_types:
        eq = detect_equal_extremes(swings, direction, eval_bar_idx, entry_price, atr)
        if eq is not None:
            candidates.append(eq)
    if "last_extreme_before_poi" in enabled_types:
        last_ext = detect_last_extreme_before_poi(df, direction, break_bar_idx, eval_bar_idx, entry_price)
        if last_ext is not None:
            candidates.append(last_ext)

    # Filter to targets achieving at least `min_rr_floor`
    viable: list[LiquidityTarget] = []
    for c in candidates:
        reward = (c.target_price - entry_price) if direction == Direction.LONG else (entry_price - c.target_price)
        if reward >= min_rr_floor * risk:
            # Cap intraday target at HTF cycle target if HTF target is nearer & still viable
            if htf_cycle_target is not None:
                htf_reward = (
                    (htf_cycle_target - entry_price)
                    if direction == Direction.LONG
                    else (entry_price - htf_cycle_target)
                )
                if min_rr_floor * risk <= htf_reward < reward:
                    viable.append(
                        LiquidityTarget(
                            liquidity_type=LiquidityType.HTF_CYCLE,
                            direction=direction,
                            target_price=htf_cycle_target,
                            anchor_bar_idx=eval_bar_idx,
                        )
                    )
                    continue
            viable.append(c)

    if viable:
        # Pick the NEAREST Draw on Liquidity (Class 3 rule)
        viable.sort(key=lambda t: abs(t.target_price - entry_price))
        return viable[0]

    # Fallback to HTF cycle target if no intraday DOL satisfied min_rr_floor
    if htf_cycle_target is not None:
        htf_reward = (
            (htf_cycle_target - entry_price)
            if direction == Direction.LONG
            else (entry_price - htf_cycle_target)
        )
        if htf_reward >= min_rr_floor * risk:
            return LiquidityTarget(
                liquidity_type=LiquidityType.HTF_CYCLE,
                direction=direction,
                target_price=htf_cycle_target,
                anchor_bar_idx=eval_bar_idx,
            )

    return None


def compute_approach_impulsiveness(
    df: pd.DataFrame,
    start_idx: int,
    end_idx: int,
    atr: float,
) -> float:
    """Quantify Class 3 (`q08`) impulsive-vs-trendline approach speed.

    Higher values indicate a violent impulsive leg straight into the POI (lower conviction);
    lower values indicate a multi-bar corrective staircase / trendline approach (higher conviction).
    """
    if end_idx <= start_idx or atr <= 1e-12:
        return 0.0
    n_bars = max(1, end_idx - start_idx)
    net_move = abs(float(df["close"].iloc[end_idx]) - float(df["close"].iloc[start_idx]))
    bar_ranges = (df["high"].iloc[start_idx : end_idx + 1] - df["low"].iloc[start_idx : end_idx + 1]).to_numpy(dtype=float)
    efficiency = net_move / max(float(np.sum(bar_ranges)), 1e-12)
    speed_in_atr = (net_move / atr) / n_bars
    return float(speed_in_atr * (0.5 + efficiency))
