"""Strictly causal multi-timeframe resampler and HTF-to-LTF alignment utilities."""

from __future__ import annotations

import pandas as pd

TIMEFRAME_TO_PANDAS: dict[str, str] = {
    "1m": "1min",
    "5m": "5min",
    "15m": "15min",
    "30m": "30min",
    "45m": "45min",
    "1H": "1h",
    "2H": "2h",
    "4H": "4h",
    "1D": "1D",
}

TIMEFRAME_TO_TIMEDELTA: dict[str, pd.Timedelta] = {
    tf: pd.Timedelta(rule) for tf, rule in TIMEFRAME_TO_PANDAS.items()
}


def resample_ohlcv(
    base_df: pd.DataFrame,
    target_tf: str,
    base_tf: str = "15m",
) -> pd.DataFrame:
    """Resample canonical bar-CLOSE OHLCV data to a higher timeframe without lookahead.

    How zero-lookahead works here:
    - Input `timestamp` is the BAR CLOSE time of each base bar.
    - Subtract `base_td` to recover each bar's open time, resample over `[open, close)`
      using `closed='left', label='right'`, so every output bar's timestamp is its EXACT
      HTF BAR CLOSE time.
    - Drop any final incomplete HTF bar whose close time exceeds the last available base bar.
    """
    if target_tf not in TIMEFRAME_TO_PANDAS:
        raise ValueError(f"Unsupported timeframe: {target_tf}")
    if base_tf not in TIMEFRAME_TO_TIMEDELTA:
        raise ValueError(f"Unsupported base timeframe: {base_tf}")

    if target_tf == base_tf:
        return base_df.copy().reset_index(drop=True)

    base_td = TIMEFRAME_TO_TIMEDELTA[base_tf]
    target_td = TIMEFRAME_TO_TIMEDELTA[target_tf]
    if target_td < base_td:
        raise ValueError(f"Cannot downsample from {base_tf} to finer {target_tf}")

    df = base_df.copy()
    last_known_close = df["timestamp"].max()
    # Recover bar-open timestamp so resampling bins [00:00, 04:00) -> labeled 04:00
    df["_open_ts"] = df["timestamp"] - base_td
    df = df.set_index("_open_ts")

    rule = TIMEFRAME_TO_PANDAS[target_tf]
    agg = (
        df.resample(rule, closed="left", label="right")
        .agg(
            open=("open", "first"),
            high=("high", "max"),
            low=("low", "min"),
            close=("close", "last"),
            volume=("volume", "sum"),
            spread=("spread", "median"),
            _bar_count=("close", "count"),
        )
        .dropna(subset=["open", "high", "low", "close"])
    )

    # Drop any trailing incomplete bar that hasn't actually closed by `last_known_close`
    agg = agg[agg.index <= last_known_close]
    agg = agg.drop(columns=["_bar_count"]).reset_index().rename(columns={"_open_ts": "timestamp"})
    return agg


def build_mtf_bundle(
    base_df: pd.DataFrame,
    timeframes: list[str] | tuple[str, ...] = ("15m", "30m", "45m", "1H", "4H", "1D"),
    base_tf: str = "15m",
) -> dict[str, pd.DataFrame]:
    """Build a synchronized dictionary of causally resampled timeframes."""
    return {tf: resample_ohlcv(base_df, tf, base_tf=base_tf) for tf in timeframes}


def map_htf_indices_to_ltf(
    ltf_df: pd.DataFrame,
    htf_df: pd.DataFrame,
) -> pd.Series:
    """For each LTF bar `i`, return the index of the latest CLOSED HTF bar (`htf_ts <= ltf_ts`).

    Returns -1 where no HTF bar has closed yet. Strictly zero-lookahead because
    both DataFrames are indexed by bar CLOSE timestamps and merged backward.
    """
    ltf_ts = ltf_df[["timestamp"]].copy()
    ltf_ts["_ltf_idx"] = range(len(ltf_df))

    htf_ts = htf_df[["timestamp"]].copy()
    htf_ts["_htf_idx"] = range(len(htf_df))

    merged = pd.merge_asof(
        ltf_ts.sort_values("timestamp"),
        htf_ts.sort_values("timestamp"),
        on="timestamp",
        direction="backward",
    ).sort_values("_ltf_idx")

    return merged["_htf_idx"].fillna(-1).astype(int).reset_index(drop=True)
