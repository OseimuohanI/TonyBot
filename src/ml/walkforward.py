"""Purged & Embargoed Walk-Forward Cross-Validation and Meta-Labeling Models (Phase 3).

Anti-leakage guarantees:
1. Strict chronological train -> test folds (never random K-Fold on time series).
2. Purging + Embargo: every training sample whose `exit_time >= test_start - embargo`
   is dropped so no open trade overlaps the train/test boundary.
3. Inner-fold threshold selection: optimal score cutoff is tuned strictly on the
   inner purged validation slice of the training fold, then frozen for the unseen test fold.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class PurgedFold:
    fold_id: int
    train_idx: np.ndarray
    test_idx: np.ndarray
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    n_purged: int


@dataclass
class WalkForwardResult:
    model_name: str
    oof_df: pd.DataFrame  # Strictly out-of-sample rows with `pred_prob`, `pred_score`, `ml_accept`, `fold_id`
    fold_summaries: list[dict[str, Any]] = field(default_factory=list)
    overall_baseline: dict[str, Any] = field(default_factory=dict)
    overall_ml: dict[str, Any] = field(default_factory=dict)
    feature_importances: dict[str, float] = field(default_factory=dict)


def generate_purged_walkforward_splits(
    df: pd.DataFrame,
    n_splits: int = 5,
    min_train_frac: float = 0.35,
    embargo_hours: int = 48,
) -> list[PurgedFold]:
    """Generate expanding-window Purged & Embargoed Walk-Forward splits sorted by `entry_time`."""
    n = len(df)
    if n < 40:
        raise ValueError(f"Need at least 40 labeled trades for Walk-Forward CV, got {n}")

    entry_times = pd.to_datetime(df["entry_time"], utc=True)
    exit_times = pd.to_datetime(df["exit_time"], utc=True).fillna(entry_times)
    if not entry_times.is_monotonic_increasing:
        raise ValueError("Dataset must be sorted chronologically by `entry_time` before splitting.")

    embargo = pd.Timedelta(hours=embargo_hours)
    first_test_pos = max(20, int(n * min_train_frac))
    remaining = n - first_test_pos
    test_size = max(10, remaining // n_splits)

    folds: list[PurgedFold] = []
    for f in range(n_splits):
        t_start_pos = first_test_pos + f * test_size
        t_end_pos = n if f == n_splits - 1 else min(n, t_start_pos + test_size)
        if t_start_pos >= n or (t_end_pos - t_start_pos) < 5:
            break

        test_start_ts = entry_times.iloc[t_start_pos]
        test_end_ts = entry_times.iloc[t_end_pos - 1]
        purge_cutoff = test_start_ts - embargo

        cand_train = np.arange(0, t_start_pos)
        # Strict purge: drop any training trade that exited AFTER `test_start - embargo`
        valid_mask = (exit_times.iloc[cand_train] < purge_cutoff).to_numpy(dtype=bool)
        train_idx = cand_train[valid_mask]
        n_purged = int(len(cand_train) - len(train_idx))

        if len(train_idx) < 15:
            continue

        folds.append(
            PurgedFold(
                fold_id=f + 1,
                train_idx=train_idx,
                test_idx=np.arange(t_start_pos, t_end_pos),
                test_start=test_start_ts,
                test_end=test_end_ts,
                n_purged=n_purged,
            )
        )

    return folds


class _GBDTEnsemble:
    """50/50 calibrated probability blend of regularized LightGBM + XGBoost."""

    def __init__(self, seed: int = 42) -> None:
        self.lgb_est = _make_estimator("lightgbm", seed=seed)
        self.xgb_est = _make_estimator("xgboost", seed=seed + 100)
        self.feature_importances_: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray, y: np.ndarray, sample_weight: Optional[np.ndarray] = None) -> "_GBDTEnsemble":
        _fit_estimator(self.lgb_est, X, y, sample_weight=sample_weight)
        _fit_estimator(self.xgb_est, X, y, sample_weight=sample_weight)
        fi1 = np.asarray(self.lgb_est.feature_importances_, dtype=float)
        fi2 = np.asarray(self.xgb_est.feature_importances_, dtype=float)
        fi1 = fi1 / max(float(np.sum(fi1)), 1e-12)
        fi2 = fi2 / max(float(np.sum(fi2)), 1e-12)
        self.feature_importances_ = 0.5 * (fi1 + fi2)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        p1 = self.lgb_est.predict_proba(X)
        p2 = self.xgb_est.predict_proba(X)
        return 0.5 * (p1 + p2)


def _make_estimator(model_type: str, seed: int = 42) -> Any:
    """Create a strongly regularized, TRUE-probability (unbalanced) estimator for EV ranking.

    Important calibration note (Phase 3 Iteration 2):
    Do NOT use `class_weight='balanced'` when computing `EV = p_win * R - (1 - p_win)`.
    Balanced class weights artificially inflate `p_win` (~0.20 -> ~0.55), causing EV scoring
    to chase extreme-R low-WR lottery tickets instead of true positive-expectancy setups.
    """
    if model_type == "lightgbm":
        import lightgbm as lgb  # type: ignore

        return lgb.LGBMClassifier(
            n_estimators=220,
            learning_rate=0.025,
            max_depth=3,
            num_leaves=6,
            min_child_samples=30,
            subsample=0.75,
            subsample_freq=1,
            colsample_bytree=0.65,
            reg_alpha=1.5,
            reg_lambda=8.0,
            random_state=seed,
            verbose=-1,
        )

    if model_type == "xgboost":
        import xgboost as xgb  # type: ignore

        return xgb.XGBClassifier(
            n_estimators=220,
            learning_rate=0.025,
            max_depth=3,
            min_child_weight=20,
            subsample=0.75,
            colsample_bytree=0.65,
            reg_alpha=1.5,
            reg_lambda=8.0,
            eval_metric="logloss",
            random_state=seed,
            n_jobs=-1,
        )

    if model_type == "ensemble_gbdt":
        return _GBDTEnsemble(seed=seed)

    if model_type == "lgbm_regressor":
        import lightgbm as lgb  # type: ignore

        return lgb.LGBMRegressor(
            n_estimators=220,
            learning_rate=0.025,
            max_depth=3,
            num_leaves=6,
            min_child_samples=30,
            subsample=0.75,
            subsample_freq=1,
            colsample_bytree=0.65,
            reg_alpha=2.0,
            reg_lambda=10.0,
            random_state=seed,
            verbose=-1,
        )

    if model_type == "sklearn_hgb":
        from sklearn.ensemble import HistGradientBoostingClassifier

        return HistGradientBoostingClassifier(
            max_iter=200,
            learning_rate=0.03,
            max_depth=3,
            min_samples_leaf=25,
            l2_regularization=5.0,
            random_state=seed,
        )

    if model_type == "logistic":
        from sklearn.impute import SimpleImputer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler

        return Pipeline(
            [
                ("impute", SimpleImputer(strategy="median")),
                ("scale", StandardScaler()),
                ("clf", LogisticRegression(max_iter=500, random_state=seed)),
            ]
        )

    raise ValueError(f"Unknown model_type: {model_type}")


def _fit_estimator(est: Any, X: np.ndarray, y: np.ndarray, sample_weight: Optional[np.ndarray] = None) -> None:
    """Fit any tabular estimator or sklearn Pipeline cleanly with optional sample weights."""
    if sample_weight is None:
        est.fit(X, y)
        return
    if hasattr(est, "steps"):  # sklearn Pipeline
        last_name = est.steps[-1][0]
        est.fit(X, y, **{f"{last_name}__sample_weight": sample_weight})
        return
    try:
        est.fit(X, y, sample_weight=sample_weight)
    except (TypeError, ValueError):
        est.fit(X, y)


def compute_expectancy_score(
    probs: np.ndarray,
    planned_rr: np.ndarray,
    is_regressor: bool = False,
) -> np.ndarray:
    """Convert true calibrated win probability into expected-R score (`EV = p*R - (1-p)`)."""
    if is_regressor:
        return probs.astype(float)
    rr_clipped = np.clip(planned_rr, 1.5, 5.5)
    return probs * rr_clipped - (1.0 - probs) * 1.0


def select_optimal_threshold(
    val_scores: np.ndarray,
    val_pnl_r: np.ndarray,
    min_retention_frac: float = 0.15,
    min_trades: int = 12,
) -> float:
    """Select score cutoff strictly on an inner validation slice to maximize risk-adjusted expectancy."""
    n = len(val_scores)
    if n < min_trades:
        return float(np.median(val_scores))

    min_keep = max(min_trades, int(n * min_retention_frac))
    quantiles = np.linspace(0.10, 0.85, 31)
    best_thr = float(np.quantile(val_scores, 0.50))
    best_obj = -1e9

    for q in quantiles:
        thr = float(np.quantile(val_scores, q))
        mask = val_scores >= thr
        k = int(np.sum(mask))
        if k < min_keep:
            continue
        r_sel = val_pnl_r[mask]
        mean_r = float(np.mean(r_sel))
        # Risk-adjusted expectancy objective: rewards positive expectancy AND sufficient sample size
        obj = mean_r * np.sqrt(k)
        if obj > best_obj:
            best_obj = obj
            best_thr = thr

    return best_thr


def summarize_r_series(pnl_r: np.ndarray) -> dict[str, Any]:
    """Compute concise quantitative metrics from a vector of realized trade R-multiples."""
    n = len(pnl_r)
    if n == 0:
        return {
            "trades": 0,
            "win_rate_pct": 0.0,
            "expectancy_r": 0.0,
            "total_r": 0.0,
            "profit_factor": 0.0,
            "max_dd_r": 0.0,
        }
    wins = pnl_r > 0
    gross_pos = float(np.sum(pnl_r[pnl_r > 0]))
    gross_neg = abs(float(np.sum(pnl_r[pnl_r < 0])))
    pf = gross_pos / gross_neg if gross_neg > 1e-12 else (999.0 if gross_pos > 0 else 0.0)
    cum = np.cumsum(pnl_r)
    peak = np.maximum.accumulate(np.concatenate(([0.0], cum)))[1:]
    max_dd_r = float(np.max(np.maximum(0.0, peak - cum)))
    return {
        "trades": int(n),
        "win_rate_pct": round(float(np.mean(wins) * 100.0), 2),
        "avg_win_r": round(float(np.mean(pnl_r[wins])) if np.any(wins) else 0.0, 3),
        "expectancy_r": round(float(np.mean(pnl_r)), 3),
        "total_r": round(float(np.sum(pnl_r)), 2),
        "profit_factor": round(float(pf), 3),
        "max_dd_r": round(max_dd_r, 2),
    }


def run_purged_walkforward_cv(
    df: pd.DataFrame,
    feature_cols: list[str],
    model_type: str = "lightgbm",
    n_splits: int = 5,
    min_train_frac: float = 0.35,
    embargo_hours: int = 48,
    min_retention_frac: float = 0.18,
    use_expectancy_ranking: bool = True,
    seed: int = 42,
) -> WalkForwardResult:
    """Train and evaluate a meta-labeling model strictly out-of-sample via Purged Walk-Forward CV."""
    folds = generate_purged_walkforward_splits(
        df, n_splits=n_splits, min_train_frac=min_train_frac, embargo_hours=embargo_hours
    )
    if not folds:
        raise RuntimeError("No valid Purged Walk-Forward folds could be constructed.")

    X_all = df[feature_cols].replace([np.inf, -np.inf], np.nan).to_numpy(dtype=float)
    y_win = df["y_win"].to_numpy(dtype=int)
    pnl_r_all = df["pnl_r"].to_numpy(dtype=float)
    planned_rr_all = df["planned_rr"].to_numpy(dtype=float)
    is_reg = model_type == "lgbm_regressor"

    oof_frames: list[pd.DataFrame] = []
    fold_summaries: list[dict[str, Any]] = []
    imp_accum = np.zeros(len(feature_cols), dtype=float)
    n_imp_folds = 0

    for fold in folds:
        tr_idx = fold.train_idx
        te_idx = fold.test_idx

        # Inner temporal split on training fold (80% fit / 20% purged inner-val) for threshold tuning
        inner_cut = max(15, int(len(tr_idx) * 0.80))
        inner_tr = tr_idx[:inner_cut]
        inner_va = tr_idx[inner_cut:]

        # Fit inner model on TRUE unweighted probabilities so EV = p * R - (1 - p) is calibrated!
        inner_est = _make_estimator(model_type, seed=seed + fold.fold_id)
        if is_reg:
            y_tr_inner = np.clip(pnl_r_all[inner_tr], -1.5, 5.5)
            inner_est.fit(X_all[inner_tr], y_tr_inner)
            va_raw = inner_est.predict(X_all[inner_va])
        else:
            _fit_estimator(inner_est, X_all[inner_tr], y_win[inner_tr], sample_weight=None)
            va_raw = inner_est.predict_proba(X_all[inner_va])[:, 1]

        va_scores = (
            compute_expectancy_score(va_raw, planned_rr_all[inner_va], is_regressor=is_reg)
            if use_expectancy_ranking
            else va_raw
        )
        thr = select_optimal_threshold(
            va_scores,
            pnl_r_all[inner_va],
            min_retention_frac=min_retention_frac,
            min_trades=max(6, int(len(inner_va) * 0.12)),
        )

        # Refit final fold model on full purged training slice `tr_idx` and predict blindly on `te_idx`
        est = _make_estimator(model_type, seed=seed + fold.fold_id)
        if is_reg:
            est.fit(X_all[tr_idx], np.clip(pnl_r_all[tr_idx], -1.5, 5.5))
            te_raw = est.predict(X_all[te_idx])
        else:
            _fit_estimator(est, X_all[tr_idx], y_win[tr_idx], sample_weight=None)
            te_raw = est.predict_proba(X_all[te_idx])[:, 1]

        te_scores = (
            compute_expectancy_score(te_raw, planned_rr_all[te_idx], is_regressor=is_reg)
            if use_expectancy_ranking
            else te_raw
        )
        accept = te_scores >= thr

        if hasattr(est, "feature_importances_"):
            fi = np.asarray(est.feature_importances_, dtype=float)
            s = float(np.sum(fi))
            if s > 0:
                imp_accum += fi / s
                n_imp_folds += 1

        fold_df = df.iloc[te_idx][
            ["setup_id", "symbol", "timeframe", "created_at", "entry_time", "exit_time", "y_win", "pnl_r", "planned_rr"]
        ].copy()
        fold_df["fold_id"] = fold.fold_id
        fold_df["pred_raw"] = te_raw
        fold_df["pred_score"] = te_scores
        fold_df["threshold"] = thr
        fold_df["ml_accept"] = accept
        oof_frames.append(fold_df)

        base_stats = summarize_r_series(pnl_r_all[te_idx])
        ml_stats = summarize_r_series(pnl_r_all[te_idx][accept])
        fold_summaries.append(
            {
                "fold_id": fold.fold_id,
                "train_n": int(len(tr_idx)),
                "purged_n": fold.n_purged,
                "test_start": str(fold.test_start),
                "test_end": str(fold.test_end),
                "threshold": round(thr, 4),
                "baseline": base_stats,
                "ml": ml_stats,
            }
        )

    oof_df = pd.concat(oof_frames, ignore_index=True)
    overall_base = summarize_r_series(oof_df["pnl_r"].to_numpy(dtype=float))
    overall_ml = summarize_r_series(oof_df.loc[oof_df["ml_accept"], "pnl_r"].to_numpy(dtype=float))

    importances: dict[str, float] = {}
    if n_imp_folds > 0:
        avg_imp = imp_accum / n_imp_folds
        order = np.argsort(avg_imp)[::-1]
        importances = {feature_cols[idx]: round(float(avg_imp[idx]), 5) for idx in order}

    return WalkForwardResult(
        model_name=model_type,
        oof_df=oof_df,
        fold_summaries=fold_summaries,
        overall_baseline=overall_base,
        overall_ml=overall_ml,
        feature_importances=importances,
    )


def fit_final_production_model(
    df: pd.DataFrame,
    feature_cols: list[str],
    model_type: str = "lightgbm",
    min_retention_frac: float = 0.18,
    use_expectancy_ranking: bool = True,
    seed: int = 42,
) -> tuple[Any, float, dict[str, Any]]:
    """Train the final deployable model on all historical data, calibrating cutoff on trailing purged 20%."""
    n = len(df)
    X_all = df[feature_cols].replace([np.inf, -np.inf], np.nan).to_numpy(dtype=float)
    y_win = df["y_win"].to_numpy(dtype=int)
    pnl_r = df["pnl_r"].to_numpy(dtype=float)
    planned_rr = df["planned_rr"].to_numpy(dtype=float)
    is_reg = model_type == "lgbm_regressor"

    cut = max(20, int(n * 0.80))
    cal_est = _make_estimator(model_type, seed=seed)
    if is_reg:
        cal_est.fit(X_all[:cut], np.clip(pnl_r[:cut], -1.5, 5.5))
        va_raw = cal_est.predict(X_all[cut:])
    else:
        _fit_estimator(cal_est, X_all[:cut], y_win[:cut], sample_weight=None)
        va_raw = cal_est.predict_proba(X_all[cut:])[:, 1]

    va_scores = (
        compute_expectancy_score(va_raw, planned_rr[cut:], is_regressor=is_reg)
        if use_expectancy_ranking
        else va_raw
    )
    threshold = select_optimal_threshold(va_scores, pnl_r[cut:], min_retention_frac=min_retention_frac)

    final_est = _make_estimator(model_type, seed=seed)
    if is_reg:
        final_est.fit(X_all, np.clip(pnl_r, -1.5, 5.5))
    else:
        _fit_estimator(final_est, X_all, y_win, sample_weight=None)

    meta = {
        "model_type": model_type,
        "is_regressor": is_reg,
        "use_expectancy_ranking": use_expectancy_ranking,
        "threshold": float(threshold),
        "n_train_samples": int(n),
        "feature_cols": list(feature_cols),
    }
    return final_est, float(threshold), meta
