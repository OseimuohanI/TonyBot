"""Resumable multi-year Dukascopy BID/ASK M15 historical data ingestor for Google Colab.

Downloads real institutional Forex & Gold (XAUUSD, GBPJPY, GBPUSD, NZDCAD, EURUSD)
15-minute BID and ASK candles in quarterly chunks with automatic Drive caching,
computes exact historical per-bar spread (`max(0, ask_close - bid_close)`), and
normalizes to our canonical UTC bar-CLOSE Parquet format.

Priority order in `load_or_fetch_symbol_m15(...)`:
  1. Cached canonical Parquet in `raw_dir/{SYMBOL}_15m.parquet`
  2. User-exported MT5 History CSV in `raw_dir/{SYMBOL}_M15.csv` (highest broker parity)
  3. Automatic resumable Dukascopy BID/ASK download (3-5+ years)
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from src.config import InstrumentConfig
from src.data.loader import load_mt5_csv, normalize_ohlcv

DUKASCOPY_SYMBOL_MAP: dict[str, tuple[str, str]] = {
    # Canonical symbol -> (v7 string format, legacy/slash format)
    "XAUUSD": ("XAU-USD", "XAU/USD"),
    "GBPJPY": ("GBP-JPY", "GBP/JPY"),
    "GBPUSD": ("GBP-USD", "GBP/USD"),
    "NZDCAD": ("NZD-CAD", "NZD/CAD"),
    "EURUSD": ("EUR-USD", "EUR/USD"),
}


def _fetch_duka_chunk(symbol: str, start_dt: datetime, end_dt: datetime, side: str) -> pd.DataFrame:
    """Version-resilient single-chunk fetch supporting dukascopy-python v7+ and legacy API."""
    import dukascopy_python as duka  # type: ignore

    v7_sym, slash_sym = DUKASCOPY_SYMBOL_MAP.get(symbol, (f"{symbol[:3]}-{symbol[3:]}", f"{symbol[:3]}/{symbol[3:]}"))

    # Path A: dukascopy-python v7+ (`fetch_candles`)
    if hasattr(duka, "fetch_candles"):
        offer = duka.OfferSide.BID if side == "BID" else duka.OfferSide.ASK
        try:
            candles = list(
                duka.fetch_candles(
                    instrument=v7_sym,
                    interval=15,
                    time_unit=duka.TimeUnit.MINUTE,
                    offer_side=offer,
                    start=start_dt,
                    end=end_dt,
                )
            )
        except Exception:
            candles = list(
                duka.fetch_candles(
                    instrument=slash_sym,
                    interval=15,
                    time_unit=duka.TimeUnit.MINUTE,
                    offer_side=offer,
                    start=start_dt,
                    end=end_dt,
                )
            )
        if not candles:
            return pd.DataFrame()
        rows = [vars(c) if hasattr(c, "__dict__") else dict(c) for c in candles]
        return pd.DataFrame(rows)

    # Path B: legacy `dukascopy_python.fetch(...)` or `compat.fetch(...)`
    fetcher = getattr(duka, "fetch", None)
    if fetcher is None:
        import dukascopy_python.compat as duka_compat  # type: ignore
        fetcher = duka_compat.fetch
        duka = duka_compat

    offer_const = duka.OFFER_SIDE_BID if side == "BID" else duka.OFFER_SIDE_ASK
    df = fetcher(
        instrument=slash_sym,
        interval=duka.INTERVAL_MIN_15,
        offer_side=offer_const,
        start=start_dt,
        end=end_dt,
    )
    if df is None or len(df) == 0:
        return pd.DataFrame()
    return df.reset_index()


def fetch_dukascopy_m15_with_spread(
    symbol: str,
    instrument: InstrumentConfig,
    start_date: str,
    end_date: str,
    cache_dir: str | Path,
    chunk_days: int = 90,
) -> pd.DataFrame:
    """Download multi-year 15m BID + ASK candles in checkpointed chunks to `cache_dir`."""
    cdir = Path(cache_dir) / "_chunks" / symbol
    cdir.mkdir(parents=True, exist_ok=True)

    start_dt = datetime.fromisoformat(start_date).replace(tzinfo=timezone.utc)
    end_dt = datetime.fromisoformat(end_date).replace(tzinfo=timezone.utc)

    parts: list[pd.DataFrame] = []
    cur = start_dt
    while cur < end_dt:
        nxt = min(cur + timedelta(days=chunk_days), end_dt)
        chunk_file = cdir / f"{symbol}_{cur.strftime('%Y%m%d')}_{nxt.strftime('%Y%m%d')}.parquet"
        if chunk_file.exists():
            part = pd.read_parquet(chunk_file)
            if len(part) > 0:
                parts.append(part)
        else:
            print(f"  [Dukascopy] {symbol} {cur.strftime('%Y-%m-%d')} -> {nxt.strftime('%Y-%m-%d')} ...", flush=True)
            bid_raw = _fetch_duka_chunk(symbol, cur, nxt, side="BID")
            if len(bid_raw) > 0:
                bid_norm = normalize_ohlcv(bid_raw, instrument=instrument, bar_duration="15min", timestamps_are_bar_open=True)
                try:
                    ask_raw = _fetch_duka_chunk(symbol, cur, nxt, side="ASK")
                    if len(ask_raw) > 0:
                        ask_norm = normalize_ohlcv(
                            ask_raw, instrument=instrument, bar_duration="15min", timestamps_are_bar_open=True
                        )[["timestamp", "close"]].rename(columns={"close": "ask_close"})
                        merged = bid_norm.merge(ask_norm, on="timestamp", how="left")
                        real_spread = (merged["ask_close"] - merged["close"]).clip(lower=0.0)
                        merged["spread"] = np.where(
                            real_spread.notna() & (real_spread > 0.0),
                            real_spread,
                            instrument.typical_spread_price,
                        )
                        bid_norm = merged.drop(columns=["ask_close"])
                except Exception as exc:
                    print(f"    (ASK fetch fallback to typical spread: {exc})")
                bid_norm.to_parquet(chunk_file, index=False)
                parts.append(bid_norm)
        cur = nxt

    if not parts:
        raise RuntimeError(f"No Dukascopy M15 data retrieved for {symbol} ({start_date}..{end_date}).")

    full = pd.concat(parts, ignore_index=True)
    full = full.sort_values("timestamp").drop_duplicates(subset=["timestamp"], keep="last").reset_index(drop=True)
    return full


def load_or_fetch_symbol_m15(
    symbol: str,
    instrument: InstrumentConfig,
    raw_dir: str | Path,
    start_date: str = "2023-01-01",
    end_date: str = "2025-12-31",
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Unified Phase 2/3 loader: Parquet cache -> MT5 CSV export -> Dukascopy download."""
    rdir = Path(raw_dir)
    rdir.mkdir(parents=True, exist_ok=True)
    canonical_pq = rdir / f"{symbol}_15m.parquet"

    if canonical_pq.exists() and not force_refresh:
        print(f"[CACHE] Loaded {symbol} from {canonical_pq}")
        return pd.read_parquet(canonical_pq)

    # Check if user dropped an MT5 History Center CSV into Drive
    for candidate_name in (f"{symbol}_M15.csv", f"{symbol}_15m.csv", f"{symbol}.csv"):
        mt5_csv = rdir / candidate_name
        if mt5_csv.exists():
            print(f"[MT5 CSV] Ingesting {symbol} from {mt5_csv}")
            df = load_mt5_csv(mt5_csv, instrument=instrument, bar_duration="15min")
            df.to_parquet(canonical_pq, index=False)
            return df

    # Otherwise download multi-year BID/ASK history from Dukascopy & cache to Drive
    print(f"[FETCH] Downloading {symbol} 15m BID/ASK ({start_date} -> {end_date}) ...")
    df = fetch_dukascopy_m15_with_spread(
        symbol=symbol,
        instrument=instrument,
        start_date=start_date,
        end_date=end_date,
        cache_dir=rdir,
    )
    df.to_parquet(canonical_pq, index=False)
    print(f"[SAVED] {symbol}: {len(df):,} bars -> {canonical_pq}")
    return df
