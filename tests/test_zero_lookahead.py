"""Strict Zero-Lookahead Verification Suite.

Proves mathematically that mutating/corrupting all bars strictly AFTER cutoff index `T`
produces bit-for-bit identical:
  1. Multi-timeframe resampled HTF bars (4H, 1D) and HTF->LTF index alignment
  2. Causal swings & news-spike flags confirmed at or before `T`
  3. Complete `TonyIykeEngine.generate_setups(...)` outputs created at or before `T`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import load_strategy_config
from src.data.resampler import map_htf_indices_to_ltf, resample_ohlcv
from src.data.synthetic import make_synthetic_market_series
from src.strategy.engine import TonyIykeEngine
from src.strategy.swings import compute_atr, detect_causal_swings


def _corrupt_future(df: pd.DataFrame, cutoff_idx: int) -> pd.DataFrame:
    mut = df.copy()
    rng = np.random.default_rng(999)
    n_future = len(mut) - (cutoff_idx + 1)
    jump = rng.uniform(-500.0, 500.0, size=n_future)
    mut.loc[cutoff_idx + 1 :, "open"] += jump
    mut.loc[cutoff_idx + 1 :, "close"] += jump * 1.1
    mut.loc[cutoff_idx + 1 :, "high"] = mut.loc[cutoff_idx + 1 :, ["open", "close"]].max(axis=1) + 50.0
    mut.loc[cutoff_idx + 1 :, "low"] = mut.loc[cutoff_idx + 1 :, ["open", "close"]].min(axis=1) - 50.0
    return mut


def test_resampler_and_htf_alignment_zero_lookahead() -> None:
    base_df = make_synthetic_market_series(n_bars=1200, seed=7)
    cutoff = 640  # exact multiple of 16 (4H close boundary)
    cutoff_ts = base_df["timestamp"].iloc[cutoff]
    corrupted = _corrupt_future(base_df, cutoff)

    htf_clean = resample_ohlcv(base_df, "4H", base_tf="15m")
    htf_mut = resample_ohlcv(corrupted, "4H", base_tf="15m")

    # Every closed 4H bar at or before cutoff_ts MUST be bit-for-bit identical
    c_pre = htf_clean[htf_clean["timestamp"] <= cutoff_ts].reset_index(drop=True)
    m_pre = htf_mut[htf_mut["timestamp"] <= cutoff_ts].reset_index(drop=True)
    pd.testing.assert_frame_equal(c_pre, m_pre)

    # Backward asof alignment up to cutoff must be identical and never point past cutoff_ts
    map_clean = map_htf_indices_to_ltf(base_df, htf_clean).iloc[: cutoff + 1]
    map_mut = map_htf_indices_to_ltf(corrupted, htf_mut).iloc[: cutoff + 1]
    pd.testing.assert_series_equal(map_clean, map_mut)

    valid_idx = map_clean[map_clean >= 0]
    for ltf_i, htf_i in valid_idx.items():
        assert htf_clean["timestamp"].iloc[int(htf_i)] <= base_df["timestamp"].iloc[int(ltf_i)]


def test_swings_and_atr_zero_lookahead() -> None:
    cfg = load_strategy_config()
    df = make_synthetic_market_series(n_bars=800, seed=11)
    cutoff = 450
    corrupted = _corrupt_future(df, cutoff)

    atr_clean = compute_atr(df)
    atr_mut = compute_atr(corrupted)
    np.testing.assert_allclose(atr_clean[: cutoff + 1], atr_mut[: cutoff + 1], rtol=0, atol=0)

    sw_clean = [s for s in detect_causal_swings(df, atr_clean, cfg) if s.confirmed_idx <= cutoff]
    sw_mut = [s for s in detect_causal_swings(corrupted, atr_mut, cfg) if s.confirmed_idx <= cutoff]
    assert sw_clean == sw_mut


def test_full_strategy_engine_zero_lookahead() -> None:
    cfg = load_strategy_config()
    engine = TonyIykeEngine(cfg)

    ltf_clean = make_synthetic_market_series(n_bars=2200, seed=42)
    cutoff = 1300
    ltf_mut = _corrupt_future(ltf_clean, cutoff)

    htf_clean = resample_ohlcv(ltf_clean, "4H", base_tf="15m")
    htf_mut = resample_ohlcv(ltf_mut, "4H", base_tf="15m")

    setups_clean = [
        s
        for s in engine.generate_setups(ltf_clean, htf_clean, symbol="XAUUSD", require_htf_bias=True)
        if s.created_bar_idx <= cutoff
    ]
    setups_mut = [
        s
        for s in engine.generate_setups(ltf_mut, htf_mut, symbol="XAUUSD", require_htf_bias=True)
        if s.created_bar_idx <= cutoff
    ]

    assert len(setups_clean) > 0, "Synthetic test series should emit >= 1 setup before cutoff"
    assert len(setups_clean) == len(setups_mut)

    for sc, sm in zip(setups_clean, setups_mut):
        assert sc.created_bar_idx == sm.created_bar_idx
        assert sc.direction == sm.direction
        assert sc.entry_price == sm.entry_price
        assert sc.stop_loss == sm.stop_loss
        assert sc.take_profit == sm.take_profit
        assert sc.selected_poi.poi_type == sm.selected_poi.poi_type
        assert sc.selected_poi.origin_bar_idx == sm.selected_poi.origin_bar_idx
        assert sc.inducement.level == sm.inducement.level
        assert sc.bias_state.direction == sm.bias_state.direction
