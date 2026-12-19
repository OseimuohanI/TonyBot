"""Phase 3 Stress Testing, Monte Carlo Risk Analysis, and Versioned Model Bundle Export."""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.backtest.metrics import compute_metrics
from src.backtest.simulator import run_bid_ask_backtest
from src.config import InstrumentConfig, RiskConfig
from src.types import TradeSetup


def run_monte_carlo_stress(
    pnl_r: np.ndarray,
    risk_per_trade_pct: float = 0.75,
    dd_halt_pct: float = 9.0,
    n_simulations: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Run 1,000-path bootstrap Monte Carlo simulation on out-of-sample trade R-multiples."""
    r = np.asarray(pnl_r, dtype=float)
    n = len(r)
    if n < 5:
        return {
            "n_trades": int(n),
            "n_simulations": n_simulations,
            "median_return_pct": 0.0,
            "p05_return_pct": 0.0,
            "p95_return_pct": 0.0,
            "median_max_dd_pct": 0.0,
            "p95_max_dd_pct": 0.0,
            "prob_positive_return_pct": 0.0,
            "prob_hit_dd_halt_pct": 0.0,
        }

    rng = np.random.default_rng(seed)
    risk_frac = risk_per_trade_pct / 100.0
    final_rets = np.empty(n_simulations, dtype=float)
    max_dds = np.empty(n_simulations, dtype=float)

    for sim in range(n_simulations):
        sample = rng.choice(r, size=n, replace=True)
        # Multiplicative equity path with fixed fractional sizing
        factors = np.maximum(1.0 + risk_frac * sample, 0.01)
        eq = np.cumprod(factors)
        peaks = np.maximum.accumulate(np.concatenate(([1.0], eq)))[1:]
        dds = (peaks - eq) / peaks * 100.0
        final_rets[sim] = (eq[-1] - 1.0) * 100.0
        max_dds[sim] = float(np.max(dds))

    return {
        "n_trades": int(n),
        "n_simulations": n_simulations,
        "risk_per_trade_pct": risk_per_trade_pct,
        "median_return_pct": round(float(np.median(final_rets)), 2),
        "p05_return_pct": round(float(np.percentile(final_rets, 5)), 2),
        "p95_return_pct": round(float(np.percentile(final_rets, 95)), 2),
        "median_max_dd_pct": round(float(np.median(max_dds)), 2),
        "p95_max_dd_pct": round(float(np.percentile(max_dds, 95)), 2),
        "prob_positive_return_pct": round(float(np.mean(final_rets > 0.0) * 100.0), 2),
        "prob_hit_dd_halt_pct": round(float(np.mean(max_dds >= dd_halt_pct) * 100.0), 2),
    }


def run_spread_slippage_stress_suite(
    ltf_df: pd.DataFrame,
    setups: list[TradeSetup],
    accepted_setup_ids: set[str],
    instrument: InstrumentConfig,
    risk_cfg: RiskConfig,
    initial_equity: float = 10_000.0,
) -> dict[str, dict[str, Any]]:
    """Stress-test an OOS ML-filtered strategy across 1.0x, 1.5x, and 2.0x friction levels."""
    scenarios = [
        ("base_1.0x", 1.0, 0.3),
        ("stress_1.5x", 1.5, 0.5),
        ("stress_2.0x", 2.0, 0.8),
    ]
    filter_fn = lambda s: s.setup_id in accepted_setup_ids
    out: dict[str, dict[str, Any]] = {}
    for label, sp_mult, slip_pips in scenarios:
        bt_rules = run_bid_ask_backtest(
            ltf_df=ltf_df,
            setups=setups,
            instrument=instrument,
            risk_cfg=risk_cfg,
            initial_equity=initial_equity,
            spread_multiplier=sp_mult,
            slippage_pips=slip_pips,
            enforce_drawdown_halt=False,
        )
        bt_ml = run_bid_ask_backtest(
            ltf_df=ltf_df,
            setups=setups,
            instrument=instrument,
            risk_cfg=risk_cfg,
            initial_equity=initial_equity,
            spread_multiplier=sp_mult,
            slippage_pips=slip_pips,
            enforce_drawdown_halt=False,
            setup_filter_fn=filter_fn,
        )
        out[label] = {
            "spread_multiplier": sp_mult,
            "slippage_pips": slip_pips,
            "rules_only": compute_metrics(bt_rules, initial_equity=initial_equity),
            "rules_plus_ml": compute_metrics(bt_ml, initial_equity=initial_equity),
        }
    return out


def save_model_bundle(
    bundle_dir: str | Path,
    estimator: Any,
    meta: dict[str, Any],
    eval_report: dict[str, Any],
) -> Path:
    """Export a self-contained, versioned model bundle ready for Phase 4 MT5 Demo inference."""
    out = Path(bundle_dir)
    out.mkdir(parents=True, exist_ok=True)

    with (out / "model.pkl").open("wb") as fh:
        pickle.dump(estimator, fh)

    (out / "feature_schema.json").write_text(
        json.dumps({"feature_cols": meta["feature_cols"]}, indent=2)
    )
    (out / "model_meta.json").write_text(json.dumps(meta, indent=2, default=str))
    (out / "eval_report.json").write_text(json.dumps(eval_report, indent=2, default=str))
    return out


def load_model_bundle(bundle_dir: str | Path) -> tuple[Any, dict[str, Any]]:
    """Load an exported Phase 3 model bundle for backtesting or Phase 4 live/demo inference."""
    bdir = Path(bundle_dir)
    with (bdir / "model.pkl").open("rb") as fh:
        estimator = pickle.load(fh)
    meta = json.loads((bdir / "model_meta.json").read_text())
    return estimator, meta


def score_features_batch(
    estimator: Any,
    meta: dict[str, Any],
    feat_df: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized batch scoring of causal feature rows against an exported model bundle.

    Returns `(accepted_bool_arr, raw_pred_arr, expectancy_score_arr)`.
    """
    from src.ml.walkforward import compute_expectancy_score

    if len(feat_df) == 0:
        return np.array([], dtype=bool), np.array([], dtype=float), np.array([], dtype=float)

    cols = meta["feature_cols"]
    X = feat_df[cols].replace([np.inf, -np.inf], np.nan).to_numpy(dtype=float)
    is_reg = bool(meta.get("is_regressor", False))
    raw = (
        np.asarray(estimator.predict(X), dtype=float)
        if is_reg
        else np.asarray(estimator.predict_proba(X)[:, 1], dtype=float)
    )
    planned_rr = feat_df["planned_rr"].to_numpy(dtype=float)
    scores = (
        compute_expectancy_score(raw, planned_rr, is_regressor=is_reg)
        if meta.get("use_expectancy_ranking", True)
        else raw
    )
    accepted = scores >= float(meta["threshold"])
    return accepted, raw, scores


def score_setup_with_bundle(
    estimator: Any,
    meta: dict[str, Any],
    feature_row: pd.DataFrame,
) -> tuple[bool, float, float]:
    """Score a single causal feature row against an exported model bundle.

    Returns `(accepted, raw_pred, expectancy_score)`.
    """
    acc, raw, scores = score_features_batch(estimator, meta, feature_row)
    return bool(acc[0]), float(raw[0]), float(scores[0])
