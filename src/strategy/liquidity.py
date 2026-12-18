"""Class 3 Liquidity & Take-Profit (Draw on Liquidity) detectors + approach-quality metrics (O(log N) fast)."""

from __future__ import annotations

from bisect import bisect_right
from typing import Optional

import numpy as np
import pandas as pd

from src.config import StrategyConfig
from src.types import Direction, LiquidityTarget, LiquidityType, SwingPoint


def _fit_trendline_r2(xs: np.ndarray, ys: np.ndarray) -> tuple[float, float]:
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


def _slice_recent_swings(
    swings: list[SwingPoint],
    eval_bar_idx: int,
    min_bar: int,
    swing_conf_idxs: Optional[list[int]] = None,
    want_kind: Optional[str] = None,
) -> list[SwingPoint]:
    """O(log N + k) slice of non-news swings with confirmed_idx <= eval_bar_idx and bar_idx >= min_bar."""
    hi_pos = bisect_right(swing_conf_idxs, eval_bar_idx) if swing_conf_idxs is not None else len(swings)
    out: list[SwingPoint] = []
    for k in range(hi_pos - 1, -1, -1):
        s = swings[k]
        if s.confirmed_idx > eval_bar_idx:
            continue
        if s.confirmed_idx < min_bar:
            break
        if s.bar_idx < min_bar or s.is_news_spike:
            continue
        if want_kind is not None and s.kind != want_kind:
            continue
        out.append(s)
    out.reverse()
    return out


def detect_trendline_liquidity(
    swings: list[SwingPoint],
    direction: Direction,
    eval_bar_idx: int,
    entry_price: float,
    lookback_bars: int = 160,
    swing_conf_idxs: Optional[list[int]] = None,
) -> Optional[LiquidityTarget]:
    """Detect opposing Trendline Liquidity (TLL) and return its origin/base price."""
    min_bar = max(0, eval_bar_idx - lookback_bars)
    want_kind = "HIGH" if direction == Direction.LONG else "LOW"
    pts = _slice_recent_swings(swings, eval_bar_idx, min_bar, swing_conf_idxs, want_kind=want_kind)
    if len(pts) < 3:
        return None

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

    chain.reverse()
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
    swing_conf_idxs: Optional[list[int]] = None,
) -> Optional[LiquidityTarget]:
    """Detect bounded horizontal consolidation (BSL/SSL) per Class 3 NZDCAD 4H (`c3_06`)."""
    min_bar = max(0, eval_bar_idx - lookback_bars)
    recent = _slice_recent_swings(swings, eval_bar_idx, min_bar, swing_conf_idxs)
    highs = [s for s in recent if s.kind == "HIGH"][-4:]
    lows = [s for s in recent if s.kind == "LOW"][-4:]
    if len(highs) < 2 or len(lows) < 2:
        return None

    tol = 0.55 * max(atr, 1e-12)
    top_h = sorted((s.price for s in highs), reverse=True)[:2]
    bot_l = sorted(s.price for s in lows)[:2]
    if (top_h[0] - top_h[1]) > tol or (bot_l[1] - bot_l[0]) > tol:
        return None

    range_high = float(0.5 * (top_h[0] + top_h[1]))
    range_low = float(0.5 * (bot_l[0] + bot_l[1]))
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
    swing_conf_idxs: Optional[list[int]] = None,
) -> Optional[LiquidityTarget]:
    """Detect Equal Highs (EQH) or Equal Lows (EQL) within 0.25 * ATR (`c3_05`)."""
    min_bar = max(0, eval_bar_idx - lookback_bars)
    want_kind = "HIGH" if direction == Direction.LONG else "LOW"
    pts = _slice_recent_swings(swings, eval_bar_idx, min_bar, swing_conf_idxs, want_kind=want_kind)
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
    highs: Optional[np.ndarray] = None,
    lows: Optional[np.ndarray] = None,
) -> Optional[LiquidityTarget]:
    if eval_bar_idx <= break_bar_idx:
        return None
    if direction == Direction.LONG:
        h_arr = highs if highs is not None else df["high"].to_numpy(dtype=float)
        slice_h = h_arr[break_bar_idx : eval_bar_idx + 1]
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
        l_arr = lows if lows is not None else df["low"].to_numpy(dtype=float)
        slice_l = l_arr[break_bar_idx : eval_bar_idx + 1]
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
    highs: Optional[np.ndarray] = None,
    lows: Optional[np.ndarray] = None,
    swing_conf_idxs: Optional[list[int]] = None,
) -> Optional[LiquidityTarget]:
    """Select the Take Profit target following Tony Iyke's Class 3 & Class 4 rules."""
    risk = abs(entry_price - sl_price)
    if risk <= 1e-12:
        return None

    # Check if each candidate is genuinely UNSWEPT at eval_bar_idx (Class 3 rule:
    # never target a liquidity pool that current price already cleared!)
    h_arr = highs if highs is not None else df["high"].to_numpy(dtype=float)
    l_arr = lows if lows is not None else df["low"].to_numpy(dtype=float)
    curr_close = float(df["close"].iloc[eval_bar_idx])
    curr_high = float(h_arr[eval_bar_idx])
    curr_low = float(l_arr[eval_bar_idx])

    def _is_unswept(target_px: float, is_last_ext: bool = False) -> bool:
        if is_last_ext:
            # Last High/Low before POI is anchored at the running impulse extreme (always valid)
            return target_px > entry_price if direction == Direction.LONG else target_px < entry_price
        if direction == Direction.LONG:
            return target_px > curr_close and target_px > curr_high * 0.9999
        return target_px < curr_close and target_px < curr_low * 1.0001

    if cfg.tp_mode == "htf_cycle" and htf_cycle_target is not None and _is_unswept(htf_cycle_target):
        reward = (htf_cycle_target - entry_price) if direction == Direction.LONG else (entry_price - htf_cycle_target)
        if reward >= min_rr_floor * risk:
            return LiquidityTarget(
                liquidity_type=LiquidityType.HTF_CYCLE,
                direction=direction,
                target_price=htf_cycle_target,
                anchor_bar_idx=eval_bar_idx,
            )

    candidates: list[LiquidityTarget] = []
    enabled_types = set(cfg.tp_liquidity_types)

    if "trendline_liquidity" in enabled_types:
        tll = detect_trendline_liquidity(
            swings, direction, eval_bar_idx, entry_price, swing_conf_idxs=swing_conf_idxs
        )
        if tll is not None and _is_unswept(tll.target_price):
            candidates.append(tll)
    if "ranging_liquidity" in enabled_types:
        rng = detect_ranging_liquidity(
            swings, direction, eval_bar_idx, entry_price, atr, swing_conf_idxs=swing_conf_idxs
        )
        if rng is not None and _is_unswept(rng.target_price):
            candidates.append(rng)
    if "equal_highs_lows" in enabled_types:
        eq = detect_equal_extremes(
            swings, direction, eval_bar_idx, entry_price, atr, swing_conf_idxs=swing_conf_idxs
        )
        if eq is not None and _is_unswept(eq.target_price):
            candidates.append(eq)
    if "last_extreme_before_poi" in enabled_types:
        last_ext = detect_last_extreme_before_poi(
            df, direction, break_bar_idx, eval_bar_idx, entry_price, highs=highs, lows=lows
        )
        if last_ext is not None and _is_unswept(last_ext.target_price, is_last_ext=True):
            candidates.append(last_ext)

    viable: list[LiquidityTarget] = []
    htf_unswept = htf_cycle_target is not None and _is_unswept(htf_cycle_target)
    for c in candidates:
        reward = (c.target_price - entry_price) if direction == Direction.LONG else (entry_price - c.target_price)
        if reward >= min_rr_floor * risk:
            if htf_unswept and htf_cycle_target is not None:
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
        # Prefer external unswept pools (TLL/Range/EQH-EQL) over dynamic LAST_EXTREME when both exist
        external = [t for t in viable if t.liquidity_type != LiquidityType.LAST_EXTREME]
        pool = external if external else viable
        pool.sort(key=lambda t: abs(t.target_price - entry_price))
        return pool[0]

    if htf_unswept and htf_cycle_target is not None:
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
    highs: Optional[np.ndarray] = None,
    lows: Optional[np.ndarray] = None,
    closes: Optional[np.ndarray] = None,
) -> float:
    """Quantify Class 3 (`q08`) impulsive-vs-trendline approach speed."""
    if end_idx <= start_idx or atr <= 1e-12:
        return 0.0
    h_arr = highs if highs is not None else df["high"].to_numpy(dtype=float)
    l_arr = lows if lows is not None else df["low"].to_numpy(dtype=float)
    c_arr = closes if closes is not None else df["close"].to_numpy(dtype=float)
    n_bars = max(1, end_idx - start_idx)
    net_move = abs(float(c_arr[end_idx]) - float(c_arr[start_idx]))
    bar_ranges = h_arr[start_idx : end_idx + 1] - l_arr[start_idx : end_idx + 1]
    efficiency = net_move / max(float(np.sum(bar_ranges)), 1e-12)
    speed_in_atr = (net_move / atr) / n_bars
    return float(speed_in_atr * (0.5 + efficiency))
