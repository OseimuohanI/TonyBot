"""Phase 3 Verification Suite: Zero-Lookahead Features, Strict Purging, & ML Pipeline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.config import load_instruments, load_risk_config, load_strategy_config
from src.data.resampler import resample_ohlcv
from src.data.synthetic import make_synthetic_market_series
from src.features.builder import (
    extract_candle_window_tensors,
    extract_setup_features,
    get_feature_columns,
)
from src.ml.evaluator import (
    load_model_bundle,
    run_monte_carlo_stress,
    save_model_bundle,
    score_setup_with_bundle,
)
from src.ml.labeling import build_multi_tf_training_dataset
from src.ml.walkforward import (
    fit_final_production_model,
    generate_purged_walkforward_splits,
    run_purged_walkforward_cv,
)
from src.strategy.engine import TonyIykeEngine


def _corrupt_future(df: pd.DataFrame, cutoff_idx: int) -> pd.DataFrame:
    mut = df.copy()
    rng = np.random.default_rng(1234)
    n_future = len(mut) - (cutoff_idx + 1)
    jump = rng.uniform(-400.0, 400.0, size=n_future)
    mut.loc[cutoff_idx + 1 :, "open"] += jump
    mut.loc[cutoff_idx + 1 :, "close"] += jump * 1.2
    mut.loc[cutoff_idx + 1 :, "high"] = mut.loc[cutoff_idx + 1 :, ["open", "close"]].max(axis=1) + 40.0
    mut.loc[cutoff_idx + 1 :, "low"] = mut.loc[cutoff_idx + 1 :, ["open", "close"]].min(axis=1) - 40.0
    return mut


def test_feature_builder_and_tensors_zero_lookahead() -> None:
    """Prove all ~65 quant/SMC features and 32-bar OHLC tensors have ZERO future leakage."""
    cfg = load_strategy_config()
    engine = TonyIykeEngine(cfg)

    ltf_clean = make_synthetic_market_series(n_bars=2200, seed=42)
    cutoff = 1300
    ltf_mut = _corrupt_future(ltf_clean, cutoff)

    h4_clean = resample_ohlcv(ltf_clean, "4H", base_tf="15m")
    d1_clean = resample_ohlcv(ltf_clean, "1D", base_tf="15m")
    h4_mut = resample_ohlcv(ltf_mut, "4H", base_tf="15m")
    d1_mut = resample_ohlcv(ltf_mut, "1D", base_tf="15m")

    setups_clean = [
        s
        for s in engine.generate_setups(ltf_clean, h4_clean, symbol="XAUUSD", require_htf_bias=True)
        if s.created_bar_idx <= cutoff
    ]
    setups_mut = [
        s
        for s in engine.generate_setups(ltf_mut, h4_mut, symbol="XAUUSD", require_htf_bias=True)
        if s.created_bar_idx <= cutoff
    ]
    assert len(setups_clean) > 0 and len(setups_clean) == len(setups_mut)

    f_clean = extract_setup_features(ltf_clean, h4_clean, d1_clean, setups_clean)
    f_mut = extract_setup_features(ltf_mut, h4_mut, d1_mut, setups_mut)
    pd.testing.assert_frame_equal(f_clean, f_mut)

    t_clean = extract_candle_window_tensors(ltf_clean, setups_clean, window_bars=32)
    t_mut = extract_candle_window_tensors(ltf_mut, setups_mut, window_bars=32)
    np.testing.assert_allclose(t_clean, t_mut, rtol=0, atol=0)


def test_purged_walkforward_splits_zero_trade_overlap() -> None:
    """Prove every training trade exited strictly BEFORE (test_start - embargo)."""
    n = 150
    entries = pd.date_range("2024-01-01", periods=n, freq="12h", tz="UTC")
    # Every trade stays open for 36 hours (overlapping across naïve boundaries!)
    exits = entries + pd.Timedelta(hours=36)
    df = pd.DataFrame(
        {
            "setup_id": [f"S{i}" for i in range(n)],
            "entry_time": entries,
            "exit_time": exits,
            "y_win": np.zeros(n, dtype=int),
            "pnl_r": np.zeros(n, dtype=float),
        }
    )

    embargo_h = 48
    folds = generate_purged_walkforward_splits(df, n_splits=4, min_train_frac=0.4, embargo_hours=embargo_h)
    assert len(folds) == 4
    for f in folds:
        assert f.n_purged > 0, "Overlapping trades near boundary must be purged"
        max_tr_exit = df["exit_time"].iloc[f.train_idx].max()
        min_te_entry = df["entry_time"].iloc[f.test_idx].min()
        assert max_tr_exit < min_te_entry - pd.Timedelta(hours=embargo_h)


def test_phase3_end_to_end_pipeline_and_bundle(tmp_path: Path) -> None:
    """Smoke-test multi-TF labeling -> Purged WF CV -> Monte Carlo -> bundle export/inference."""
    strat_cfg = load_strategy_config()
    risk_cfg = load_risk_config()
    instruments = load_instruments()

    # Build a synthetic multi-month 15m series big enough to produce >= 50 labeled setups across 15m/30m
    m15 = make_synthetic_market_series(n_bars=8000, seed=77)
    ds, tensors = build_multi_tf_training_dataset(
        m15_by_symbol={"XAUUSD": m15},
        instruments=instruments,
        strat_cfg=strat_cfg,
        risk_cfg=risk_cfg,
        ltf_timeframes=("15m", "30m"),
        include_sequence_tensors=True,
        window_bars=32,
    )
    assert len(ds) >= 40, f"Expected >= 40 filled labeled setups, got {len(ds)}"
    assert tensors is not None and tensors.shape == (len(ds), 5, 32)
    assert ds["entry_time"].is_monotonic_increasing

    feat_cols = get_feature_columns(ds)
    assert len(feat_cols) >= 55

    wf = run_purged_walkforward_cv(
        ds,
        feature_cols=feat_cols,
        model_type="logistic",
        n_splits=3,
        min_train_frac=0.4,
        embargo_hours=24,
        min_retention_frac=0.25,
    )
    assert len(wf.oof_df) > 0
    assert len(wf.fold_summaries) >= 2

    mc = run_monte_carlo_stress(wf.oof_df["pnl_r"].to_numpy(), n_simulations=200)
    assert mc["n_simulations"] == 200

    est, thr, meta = fit_final_production_model(ds, feat_cols, model_type="logistic", min_retention_frac=0.25)
    bdir = save_model_bundle(tmp_path / "model_v1", est, meta, {"mc": mc})
    loaded_est, loaded_meta = load_model_bundle(bdir)
    accepted, raw_p, score = score_setup_with_bundle(loaded_est, loaded_meta, ds.iloc[[0]])
    assert isinstance(accepted, bool) and np.isfinite(raw_p) and np.isfinite(score)
