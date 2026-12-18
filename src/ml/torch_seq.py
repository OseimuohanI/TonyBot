"""Optional PyTorch Hybrid 1D-CNN + Tabular Fusion Model for Google Colab GPU Benchmarking.

Kept ONLY if it strictly outperforms LightGBM/XGBoost out-of-sample on identical
Purged Walk-Forward folds. Imported lazily so local CPU test runs don't require PyTorch.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.ml.walkforward import (
    WalkForwardResult,
    compute_expectancy_score,
    generate_purged_walkforward_splits,
    select_optimal_threshold,
    summarize_r_series,
)


def run_pytorch_walkforward_benchmark(
    df: pd.DataFrame,
    seq_tensors: np.ndarray,
    feature_cols: list[str],
    n_splits: int = 5,
    min_train_frac: float = 0.35,
    embargo_hours: int = 48,
    min_retention_frac: float = 0.18,
    epochs: int = 35,
    batch_size: int = 64,
    lr: float = 1e-3,
    seed: int = 42,
) -> WalkForwardResult:
    """Train & benchmark a heavily regularized 1D-CNN + Tabular MLP on Colab GPU."""
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    class HybridCandleTabNet(nn.Module):
        def __init__(self, n_tab: int, in_ch: int = 5) -> None:
            super().__init__()
            self.cnn = nn.Sequential(
                nn.Conv1d(in_ch, 24, kernel_size=3, padding=1),
                nn.BatchNorm1d(24),
                nn.GELU(),
                nn.Dropout(0.25),
                nn.Conv1d(24, 32, kernel_size=3, padding=1),
                nn.BatchNorm1d(32),
                nn.GELU(),
                nn.AdaptiveAvgPool1d(1),
                nn.Flatten(),
            )
            self.tab = nn.Sequential(
                nn.Linear(n_tab, 48),
                nn.LayerNorm(48),
                nn.GELU(),
                nn.Dropout(0.35),
                nn.Linear(48, 32),
                nn.LayerNorm(32),
                nn.GELU(),
            )
            self.head = nn.Sequential(
                nn.Dropout(0.35),
                nn.Linear(64, 1),
            )

        def forward(self, x_seq: torch.Tensor, x_tab: torch.Tensor) -> torch.Tensor:
            h_seq = self.cnn(x_seq)
            h_tab = self.tab(x_tab)
            return self.head(torch.cat([h_seq, h_tab], dim=1)).squeeze(-1)

    folds = generate_purged_walkforward_splits(
        df, n_splits=n_splits, min_train_frac=min_train_frac, embargo_hours=embargo_hours
    )

    X_raw = df[feature_cols].replace([np.inf, -np.inf], np.nan).to_numpy(dtype=np.float32)
    y_win = df["y_win"].to_numpy(dtype=np.float32)
    pnl_r_all = df["pnl_r"].to_numpy(dtype=float)
    planned_rr_all = df["planned_rr"].to_numpy(dtype=float)

    oof_frames: list[pd.DataFrame] = []
    fold_summaries: list[dict[str, Any]] = []

    for fold in folds:
        tr_idx = fold.train_idx
        te_idx = fold.test_idx
        inner_cut = max(15, int(len(tr_idx) * 0.80))
        fit_idx = tr_idx[:inner_cut]
        val_idx = tr_idx[inner_cut:]

        # Fit median imputation + z-score scaler STRICTLY on `fit_idx` (zero leakage!)
        med = np.nanmedian(X_raw[fit_idx], axis=0)
        med = np.where(np.isnan(med), 0.0, med)
        X_imp = np.where(np.isnan(X_raw), med, X_raw)
        mu = np.mean(X_imp[fit_idx], axis=0)
        sd = np.maximum(np.std(X_imp[fit_idx], axis=0), 1e-6)
        X_std = np.clip((X_imp - mu) / sd, -6.0, 6.0).astype(np.float32)

        # Unweighted BCEWithLogitsLoss outputs TRUE calibrated empirical win probabilities
        # so EV = p_win * R - (1 - p_win) is mathematically calibrated (no lottery-ticket bias!)
        model = HybridCandleTabNet(n_tab=len(feature_cols), in_ch=seq_tensors.shape[1]).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        loss_fn = nn.BCEWithLogitsLoss()

        ds_fit = TensorDataset(
            torch.from_numpy(seq_tensors[fit_idx]),
            torch.from_numpy(X_std[fit_idx]),
            torch.from_numpy(y_win[fit_idx]),
        )
        dl_fit = DataLoader(ds_fit, batch_size=batch_size, shuffle=True)

        best_val_loss = float("inf")
        best_state = None
        x_seq_val = torch.from_numpy(seq_tensors[val_idx]).to(device)
        x_tab_val = torch.from_numpy(X_std[val_idx]).to(device)
        y_val_t = torch.from_numpy(y_win[val_idx]).to(device)

        for _ in range(epochs):
            model.train()
            for bs, bt, by in dl_fit:
                bs, bt, by = bs.to(device), bt.to(device), by.to(device)
                opt.zero_grad()
                logits = model(bs, bt)
                loss = loss_fn(logits, by)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()

            model.eval()
            with torch.no_grad():
                v_logits = model(x_seq_val, x_tab_val)
                v_loss = float(loss_fn(v_logits, y_val_t).item())
            if v_loss < best_val_loss:
                best_val_loss = v_loss
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if best_state is not None:
            model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            va_probs = torch.sigmoid(model(x_seq_val, x_tab_val)).cpu().numpy()
            te_probs = torch.sigmoid(
                model(
                    torch.from_numpy(seq_tensors[te_idx]).to(device),
                    torch.from_numpy(X_std[te_idx]).to(device),
                )
            ).cpu().numpy()

        va_scores = compute_expectancy_score(va_probs, planned_rr_all[val_idx])
        thr = select_optimal_threshold(va_scores, pnl_r_all[val_idx], min_retention_frac=min_retention_frac)
        te_scores = compute_expectancy_score(te_probs, planned_rr_all[te_idx])
        accept = te_scores >= thr

        fold_df = df.iloc[te_idx][
            ["setup_id", "symbol", "timeframe", "created_at", "entry_time", "exit_time", "y_win", "pnl_r", "planned_rr"]
        ].copy()
        fold_df["fold_id"] = fold.fold_id
        fold_df["pred_raw"] = te_probs
        fold_df["pred_score"] = te_scores
        fold_df["threshold"] = thr
        fold_df["ml_accept"] = accept
        oof_frames.append(fold_df)

        fold_summaries.append(
            {
                "fold_id": fold.fold_id,
                "train_n": int(len(tr_idx)),
                "purged_n": fold.n_purged,
                "test_start": str(fold.test_start),
                "test_end": str(fold.test_end),
                "threshold": round(thr, 4),
                "baseline": summarize_r_series(pnl_r_all[te_idx]),
                "ml": summarize_r_series(pnl_r_all[te_idx][accept]),
            }
        )

    oof_df = pd.concat(oof_frames, ignore_index=True)
    return WalkForwardResult(
        model_name="pytorch_1dcnn_tab",
        oof_df=oof_df,
        fold_summaries=fold_summaries,
        overall_baseline=summarize_r_series(oof_df["pnl_r"].to_numpy(dtype=float)),
        overall_ml=summarize_r_series(oof_df.loc[oof_df["ml_accept"], "pnl_r"].to_numpy(dtype=float)),
    )
