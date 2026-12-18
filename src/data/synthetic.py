"""Deterministic synthetic OHLCV fixtures for testing Tony Iyke rules & zero-lookahead."""

from __future__ import annotations

import numpy as np
import pandas as pd


def make_candle_df(
    ohlc_rows: list[tuple[float, float, float, float]],
    start: str = "2025-05-01 00:15:00+00:00",
    freq: str = "15min",
    spread: float = 0.25,
) -> pd.DataFrame:
    """Create a canonical UTC bar-close OHLCV DataFrame from explicit (O, H, L, C) tuples."""
    ts = pd.date_range(start=start, periods=len(ohlc_rows), freq=freq, tz="UTC")
    df = pd.DataFrame(ohlc_rows, columns=["open", "high", "low", "close"])
    df.insert(0, "timestamp", ts)
    df["volume"] = 100.0
    df["spread"] = spread
    return df


def make_bullish_mss_bb_fixture() -> pd.DataFrame:
    """Textbook bullish reversal at HTF zone:
    Downtrend (LH/LL) -> Bullish MSS (body close above last LH wick) ->
    Single-candle Inducement -> Continuation break -> Sweep IDM into BB body -> Rally to TP.
    """
    rows: list[tuple[float, float, float, float]] = [
        # 0-4: initial descent from 106 -> 102
        (106.0, 106.4, 105.2, 105.4),
        (105.4, 105.6, 104.2, 104.4),
        (104.4, 104.6, 103.0, 103.2),
        (103.2, 103.5, 102.0, 102.2),  # Swing low #1 at 102.0
        (102.2, 103.2, 102.1, 103.0),
        # 5-8: pullback LH at 104.0 (bar 6 = failed bearish OB / future Breaker Block!)
        (103.0, 103.9, 102.9, 103.7),  # bar 5: bullish candle before drop (body 103.0-103.7)
        (103.7, 104.1, 102.6, 102.7),  # bar 6: bearish engulfing -> LH wick=104.1, body 102.7-103.7
        (102.7, 102.9, 101.6, 101.8),
        (101.8, 102.0, 100.5, 100.8),  # bar 8: Swing low #2 (LL) at 100.5
        # 9-11: Origin Bullish OB (bar 9 bearish engulfed by bar 10 bullish) -> MSS break!
        (100.8, 101.1, 100.2, 100.4),  # bar 9: bearish origin OB candle (body 100.4-100.8)
        (100.4, 102.8, 100.3, 102.6),  # bar 10: strong bullish engulfing candle
        (102.6, 104.6, 102.5, 104.5),  # bar 11: MSS! Body closes 104.5 > LH wick 104.1
        # 12-14: Single-candle Inducement + continuation break!
        (104.5, 105.2, 104.4, 105.0),  # bar 12: post-MSS push high=105.2
        (105.0, 105.1, 104.2, 104.4),  # bar 13: single-candle pullback (IDM low = 104.2)
        (104.4, 105.8, 104.3, 105.6),  # bar 14: continuation break 105.8 > 105.2 confirms IDM!
        # 15-16: Sweep IDM (104.2) and tap BB body top (103.7) -> bounce!
        (105.6, 105.7, 104.5, 104.7),
        (104.7, 104.8, 103.5, 104.6),  # bar 16: sweeps 104.2 & taps BB top 103.7!
        # 17-22: Rally straight to TLL / prior high target (106.4+)
        (104.6, 105.5, 104.5, 105.4),
        (105.4, 106.2, 105.2, 106.0),
        (106.0, 107.0, 105.9, 106.8),
        (106.8, 107.6, 106.6, 107.4),
        (107.4, 108.0, 107.0, 107.8),
        (107.8, 108.4, 107.5, 108.1),
    ]
    return make_candle_df(rows, spread=0.05)


def make_synthetic_market_series(
    n_bars: int = 2500,
    seed: int = 42,
    start_price: float = 3300.0,
    spread: float = 0.25,
) -> pd.DataFrame:
    """Generate a realistic multi-week 15m Gold-like trending/pullback market series."""
    rng = np.random.default_rng(seed)
    ts = pd.date_range("2025-01-02 00:15:00+00:00", periods=n_bars, freq="15min", tz="UTC")

    # Structured multi-day wave (4H/1D swings) + intraday cycles + noise
    t = np.arange(n_bars, dtype=float)
    macro_wave = 65.0 * np.sin(2 * np.pi * t / 480.0) + 0.03 * t
    mid_wave = 18.0 * np.sin(2 * np.pi * t / 72.0 + 0.7)
    micro_wave = 5.5 * np.sin(2 * np.pi * t / 18.0 + 1.4)
    rw = np.cumsum(rng.normal(0.0, 1.1, size=n_bars))

    mid_close = start_price + macro_wave + mid_wave + micro_wave + rw
    opens = np.empty(n_bars)
    opens[0] = start_price
    opens[1:] = mid_close[:-1]

    bodies = np.abs(mid_close - opens)
    upper_wicks = np.abs(rng.normal(0.8, 0.7, size=n_bars)) + 0.2 * bodies
    lower_wicks = np.abs(rng.normal(0.8, 0.7, size=n_bars)) + 0.2 * bodies

    # Inject a few realistic anomalous news spikes
    for spike_idx in range(150, n_bars, 350):
        upper_wicks[spike_idx] += 18.0

    highs = np.maximum(opens, mid_close) + upper_wicks
    lows = np.minimum(opens, mid_close) - lower_wicks

    return pd.DataFrame(
        {
            "timestamp": ts,
            "open": opens,
            "high": highs,
            "low": lows,
            "close": mid_close,
            "volume": rng.integers(50, 500, size=n_bars).astype(float),
            "spread": np.full(n_bars, spread, dtype=float),
        }
    )
