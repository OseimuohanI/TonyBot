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
    """Strictly causal rolling percentile rank of ATR in [0.0, 1.0]."""
    n = len(atr)
    pct = np.full(n, 0.5, dtype=float)
    for i in range(1, n):
        start = max(0, i - window + 1)
        hist = atr[start : i + 1]
        pct[i] = float(np.mean(hist <= atr[i]))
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
    """Causal detector for anomalous single-candle news/manipulation wicks (c3_01, c4_07).

    Returns (upper_spike_mask, lower_spike_mask) of booleans aligned to df.
    A wick is flagged as an anomalous spike only when:
      1. Wick length exceeds `news_wick_atr_threshold * ATR(14)`
      2. Wick is >= 2.2x candle body (sharp spike-and-reject shape)
      3. Candle fails to close beyond recent local structure (no real displacement).
    Strictly causal: only uses bars `<= i`.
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

    for i in range(4, n):
        a = max(atr[i - 1], 1e-12)
        body = abs(closes[i] - opens[i])
        body_top = max(opens[i], closes[i])
        body_bot = min(opens[i], closes[i])
        upper_wick = highs[i] - body_top
        lower_wick = body_bot - lows[i]

        recent_high = float(np.max(highs[max(0, i - 6) : i]))
        recent_low = float(np.min(lows[max(0, i - 6) : i]))

        if upper_wick > thr * a and upper_wick >= 2.2 * max(body, 1e-12) and closes[i] <= recent_high:
            upper_mask[i] = True
        if lower_wick > thr * a and lower_wick >= 2.2 * max(body, 1e-12) and closes[i] >= recent_low:
            lower_mask[i] = True

    return upper_mask, lower_mask


def detect_causal_swings(
    df: pd.DataFrame,
    atr: np.ndarray,
    cfg: StrategyConfig,
    left_bars: int | None = None,
    right_bars: int | None = None,
) -> list[SwingPoint]:
    """Detect fractal swing highs & lows with strict zero-lookahead confirmation timestamps.

    A pivot at index `k` is ONLY confirmed at `confirmed_idx = k + R`.
    Anchors on regular wick tips (visually verified c1_01..c4_07), while tagging
    anomalous news-manipulation wicks (`is_news_spike=True`) so downstream MSS &
    trendline detectors exclude them.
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

    swings: list[SwingPoint] = []
    for k in range(L, n - R):
        confirmed_idx = k + R
        win_highs = highs[k - L : k + R + 1]
        win_lows = lows[k - L : k + R + 1]

        # Strict tie-breaking: left side strictly < peak (or <= on right) prevents double peaks
        is_sh = highs[k] == np.max(win_highs) and np.all(highs[k - L : k] < highs[k])
        is_sl = lows[k] == np.min(win_lows) and np.all(lows[k - L : k] > lows[k])

        if is_sh:
            swings.append(
                SwingPoint(
                    bar_idx=k,
                    confirmed_idx=confirmed_idx,
                    timestamp=timestamps[k],
                    price=float(highs[k]),
                    kind="HIGH",
                    body_price=float(max(opens[k], closes[k])),
                    is_news_spike=bool(upper_spikes[k]),
                )
            )
        if is_sl:
            swings.append(
                SwingPoint(
                    bar_idx=k,
                    confirmed_idx=confirmed_idx,
                    timestamp=timestamps[k],
                    price=float(lows[k]),
                    kind="LOW",
                    body_price=float(min(opens[k], closes[k])),
                    is_news_spike=bool(lower_spikes[k]),
                )
            )

    swings.sort(key=lambda s: (s.confirmed_idx, s.bar_idx))
    return swings
