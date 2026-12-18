"""Multi-source OHLCV + spread loaders (MT5 History CSV, Dukascopy CSV, Parquet)."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from src.config import InstrumentConfig

REQUIRED_COLS = ("timestamp", "open", "high", "low", "close", "volume", "spread")


def _parse_timestamps_utc(series: pd.Series) -> pd.Series:
    ts = pd.to_datetime(series, utc=True, errors="raise")
    return ts


def normalize_ohlcv(
    df: pd.DataFrame,
    instrument: Optional[InstrumentConfig] = None,
    bar_duration: Optional[str] = None,
    timestamps_are_bar_open: bool = True,
) -> pd.DataFrame:
    """Normalize any OHLCV DataFrame into canonical UTC bar-CLOSE schema.

    Canonical columns:
        timestamp (UTC DatetimeIndex-ready column representing BAR CLOSE time),
        open, high, low, close, volume, spread (in price units, NOT points).

    Storing timestamps strictly at BAR CLOSE eliminates off-by-one HTF lookahead.
    """
    out = df.copy()
    out.columns = [str(c).strip().lower().strip("<>") for c in out.columns]

    # Handle MT5 History Center split <DATE> + <TIME> columns
    if "timestamp" not in out.columns:
        if "date" in out.columns and "time" in out.columns:
            out["timestamp"] = out["date"].astype(str) + " " + out["time"].astype(str)
        elif "datetime" in out.columns:
            out["timestamp"] = out["datetime"]
        elif "gmt time" in out.columns:
            out["timestamp"] = out["gmt time"]
        elif "date" in out.columns:
            out["timestamp"] = out["date"]
        else:
            raise ValueError(f"Cannot locate timestamp column in {list(out.columns)}")

    out["timestamp"] = _parse_timestamps_utc(out["timestamp"])

    if timestamps_are_bar_open and bar_duration is not None:
        out["timestamp"] = out["timestamp"] + pd.Timedelta(bar_duration)

    # Volume normalization
    if "volume" not in out.columns:
        if "tickvol" in out.columns:
            out["volume"] = out["tickvol"]
        elif "vol" in out.columns:
            out["volume"] = out["vol"]
        else:
            out["volume"] = 0.0

    # Spread normalization (converted strictly to price units)
    default_spread = instrument.typical_spread_price if instrument else 0.0
    if "spread" not in out.columns:
        out["spread"] = default_spread
    else:
        spread_vals = pd.to_numeric(out["spread"], errors="coerce").fillna(0.0)
        # MT5 exports spread in broker integer points (e.g., 25 points = 25 * tick_size)
        if instrument is not None and spread_vals.max() > 1.0 and instrument.tick_size < 0.1:
            spread_vals = spread_vals * instrument.tick_size
        out["spread"] = np.where(spread_vals > 0.0, spread_vals, default_spread)

    for col in ("open", "high", "low", "close", "volume", "spread"):
        out[col] = pd.to_numeric(out[col], errors="coerce")

    out = out.dropna(subset=["timestamp", "open", "high", "low", "close"])
    out = out.sort_values("timestamp").drop_duplicates(subset=["timestamp"], keep="last")
    out = out.reset_index(drop=True)

    # Enforce OHLC integrity
    out["high"] = out[["open", "high", "low", "close"]].max(axis=1)
    out["low"] = out[["open", "high", "low", "close"]].min(axis=1)
    return out[list(REQUIRED_COLS)]


def load_mt5_csv(
    path: str | Path,
    instrument: Optional[InstrumentConfig] = None,
    bar_duration: str = "15min",
) -> pd.DataFrame:
    """Load an MT5 History Center exported CSV (tab- or comma-delimited)."""
    p = Path(path)
    with p.open("r", encoding="utf-8", errors="replace") as fh:
        header = fh.readline()
    sep = "\t" if "\t" in header else ","
    raw = pd.read_csv(p, sep=sep)
    return normalize_ohlcv(
        raw,
        instrument=instrument,
        bar_duration=bar_duration,
        timestamps_are_bar_open=True,
    )


def load_ohlcv_file(
    path: str | Path,
    instrument: Optional[InstrumentConfig] = None,
    bar_duration: Optional[str] = "15min",
    timestamps_are_bar_open: bool = True,
) -> pd.DataFrame:
    """Load CSV or Parquet OHLCV file into canonical UTC bar-close schema."""
    p = Path(path)
    if p.suffix.lower() in {".parquet", ".pq"}:
        raw = pd.read_parquet(p)
    else:
        with p.open("r", encoding="utf-8", errors="replace") as fh:
            header = fh.readline()
        sep = "\t" if "\t" in header else ","
        raw = pd.read_csv(p, sep=sep)
    return normalize_ohlcv(
        raw,
        instrument=instrument,
        bar_duration=bar_duration,
        timestamps_are_bar_open=timestamps_are_bar_open,
    )
