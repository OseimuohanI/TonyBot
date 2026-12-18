"""Causal volatility indicators, news-wick outlier filter, and zero-lookahead swing detection."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import StrategyConfig
from src.types import SwingPoint


def compute_atr(df: pd.DataFrame, period: int = 14) -> np.ndarray:
    """Strictly causal Wilder ATR(period)."""
    high = df["high"].to_numpy(dtype=float)
    low = df["low"].to_numpy(dtype=float)
    close = df["close"].to_numpy(dtype=float)
    n = len(df)
    if n == 0:
        return np.array([], dtype=float)

    tr = np.empty(n, dtype=float)
    tr[0] = high[0] - low[0]
    if n > 1:
        prev_close = close[:-1]
        tr[1:] = np.maximum.reduce(
            [
                high[1:] - low[1:],
                np.abs(high[1:] - prev_close),
                np.abs(low[1:] - prev_close),
            ]
        )

    atr = np.empty(n, dtype=float)
    alpha = 1.0 / max(period, 1)
    atr[0] = tr[0]
    for i in range(1, n):
        atr[i] = (1.0 - alpha) * atr[i - 1] + alpha * tr[i]
    return atr


def compute_atr_percentile(atr: np.ndarray, window: int = 500) -> np.ndarray:
    """Strictly causal rolling percentile rank of ATR in [0.0, 1.0] (C-accelerated)."""
    n = len(atr)
    if n == 0:
        return np.array([], dtype=float)
    s = pd.Series(atr, dtype=float)
    pct = s.rolling(window=window, min_periods=1).rank(pct=True).to_numpy(dtype=float, copy=True)
    pct[0] = 0.5
    return pct


def select_adaptive_ltf(atr_percentile: float, cfg: StrategyConfig) -> str:
    """Volatility-adaptive LTF selector (Class 4 01:25:15):
    - High volatility -> 15m (or 30m)
    - Low volatility  -> 1H (or 45m)
    """
    allowed = cfg.ltf_execution
    if not allowed:
        return cfg.default_ltf
    if atr_percentile >= cfg.high_atr_percentile:
        return "15m" if "15m" in allowed else allowed[0]
    if atr_percentile <= cfg.low_atr_percentile:
        return "1H" if "1H" in allowed else allowed[-1]
    if "30m" in allowed:
        return "30m"
    return cfg.default_ltf


def detect_news_spike_masks(
    df: pd.DataFrame,
    atr: np.ndarray,
    cfg: StrategyConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized causal detector for anomalous single-candle news/manipulation wicks (c3_01, c4_07).

    Strictly causal: bar `i` only uses bars `<= i`.
    """
    n = len(df)
    upper_mask = np.zeros(n, dtype=bool)
    lower_mask = np.zeros(n, dtype=bool)
    if not cfg.exclude_news_manipulation_wicks or n < 5:
        return upper_mask, lower_mask

    opens = df["open"].to_numpy(dtype=float)
    highs = df["high"].to_numpy(dtype=float)
    lows = df["low"].to_numpy(dtype=float)
    closes = df["close"].to_numpy(dtype=float)
    thr = cfg.news_wick_atr_threshold

    body = np.abs(closes - opens)
    body_top = np.maximum(opens, closes)
    body_bot = np.minimum(opens, closes)
    upper_wick = highs - body_top
    lower_wick = body_bot - lows

    prev_atr = np.maximum(np.roll(atr, 1), 1e-12)
    recent_high = pd.Series(highs).shift(1).rolling(6, min_periods=1).max().to_numpy(dtype=float)
    recent_low = pd.Series(lows).shift(1).rolling(6, min_periods=1).min().to_numpy(dtype=float)

    valid = np.arange(n) >= 4
    body_safe = np.maximum(body, 1e-12)
    upper_mask = valid & (upper_wick > thr * prev_atr) & (upper_wick >= 2.2 * body_safe) & (closes <= recent_high)
    lower_mask = valid & (lower_wick > thr * prev_atr) & (lower_wick >= 2.2 * body_safe) & (closes >= recent_low)
    return upper_mask, lower_mask


def detect_causal_swings(
    df: pd.DataFrame,
    atr: np.ndarray,
    cfg: StrategyConfig,
    left_bars: int | None = None,
    right_bars: int | None = None,
) -> list[SwingPoint]:
    """Vectorized fractal swing highs & lows with strict zero-lookahead confirmation timestamps.

    A pivot at index `k` is ONLY confirmed at `confirmed_idx = k + R`.
    """
    L = cfg.swing_left_bars if left_bars is None else left_bars
    R = cfg.swing_right_bars if right_bars is None else right_bars
    n = len(df)
    if n < L + R + 1:
        return []

    highs = df["high"].to_numpy(dtype=float)
    lows = df["low"].to_numpy(dtype=float)
    opens = df["open"].to_numpy(dtype=float)
    closes = df["close"].to_numpy(dtype=float)
    timestamps = df["timestamp"].tolist()
    upper_spikes, lower_spikes = detect_news_spike_masks(df, atr, cfg)

    # Vectorized left/right neighbor comparisons (O(n*(L+R)) in C instead of Python loops)
    ks = np.arange(L, n - R)
    is_sh = np.ones(len(ks), dtype=bool)
    is_sl = np.ones(len(ks), dtype=bool)
    hk = highs[ks]
    lk = lows[ks]

    for off in range(1, L + 1):
        is_sh &= highs[ks - off] < hk
        is_sl &= lows[ks - off] > lk
    for off in range(1, R + 1):
        is_sh &= highs[ks + off] <= hk
        is_sl &= lows[ks + off] >= lk

    sh_indices = ks[is_sh]
    sl_indices = ks[is_sl]

    swings: list[SwingPoint] = []
    for k in sh_indices:
        ki = int(k)
        swings.append(
            SwingPoint(
                bar_idx=ki,
                confirmed_idx=ki + R,
                timestamp=timestamps[ki],
                price=float(highs[ki]),
                kind="HIGH",
                body_price=float(max(opens[ki], closes[ki])),
                is_news_spike=bool(upper_spikes[ki]),
            )
        )
    for k in sl_indices:
        ki = int(k)
        swings.append(
            SwingPoint(
                bar_idx=ki,
                confirmed_idx=ki + R,
                timestamp=timestamps[ki],
                price=float(lows[ki]),
                kind="LOW",
                body_price=float(min(opens[ki], closes[ki])),
                is_news_spike=bool(lower_spikes[ki]),
            )
        )

    swings.sort(key=lambda s: (s.confirmed_idx, s.bar_idx))
    return swings
