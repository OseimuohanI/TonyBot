"""Quantitative backtest metrics and diagnostic breakdown utilities."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.backtest.simulator import BacktestOutput
from src.types import TradeResult


def trades_to_dataframe(trades: list[TradeResult]) -> pd.DataFrame:
    if not trades:
        return pd.DataFrame()
    return pd.DataFrame(
        [
            {
                "setup_id": t.setup_id,
                "symbol": t.symbol,
                "timeframe": t.timeframe,
                "direction": t.direction.value,
                "setup_type": t.setup_type,
                "poi_type": t.poi_type,
                "liquidity_type": t.liquidity_type,
                "created_at": t.created_at,
                "entry_time": t.entry_time,
                "exit_time": t.exit_time,
                "entry_price": t.entry_price,
                "stop_loss": t.stop_loss,
                "take_profit": t.take_profit,
                "exit_price": t.exit_price,
                "exit_reason": t.exit_reason,
                "lot_size": t.lot_size,
                "pnl_currency": t.pnl_currency,
                "pnl_r": t.pnl_r,
                "planned_rr": t.planned_rr,
                "spread_cost_pips": t.spread_cost_pips,
                "bars_held": t.bars_held,
                "equity_after": t.equity_after,
            }
            for t in trades
        ]
    )


def compute_metrics(output: BacktestOutput, initial_equity: float = 10_000.0) -> dict[str, Any]:
    """Compute core quant metrics & segmented diagnostics for a backtest run."""
    trades = output.trades
    if not trades:
        return {
            "total_candidates": output.total_candidate_setups,
            "total_trades": 0,
            "win_rate_pct": 0.0,
            "expectancy_r": 0.0,
            "profit_factor": 0.0,
            "total_return_pct": 0.0,
            "max_drawdown_pct": 0.0,
            "sharpe_trade": 0.0,
            "max_losing_streak": 0,
            "rejected_setups": output.rejected_setups,
        }

    pnl_r = np.array([t.pnl_r for t in trades], dtype=float)
    pnl_c = np.array([t.pnl_currency for t in trades], dtype=float)
    wins = pnl_r > 0
    losses = pnl_r < 0

    gross_profit = float(np.sum(pnl_c[pnl_c > 0]))
    gross_loss = abs(float(np.sum(pnl_c[pnl_c < 0])))
    profit_factor = gross_profit / gross_loss if gross_loss > 1e-12 else float("inf")

    final_equity = float(trades[-1].equity_after)
    total_return_pct = (final_equity - initial_equity) / initial_equity * 100.0
    max_dd = (
        float(output.equity_curve["drawdown_pct"].max())
        if len(output.equity_curve) > 0
        else 0.0
    )

    std_r = float(np.std(pnl_r, ddof=1)) if len(pnl_r) > 1 else 0.0
    sharpe_trade = float(np.mean(pnl_r) / std_r * np.sqrt(len(pnl_r))) if std_r > 1e-12 else 0.0

    # Longest consecutive losing streak
    streak = 0
    max_streak = 0
    for r in pnl_r:
        if r < 0:
            streak += 1
            max_streak = max(max_streak, streak)
        else:
            streak = 0

    df = trades_to_dataframe(trades)

    def _group_stats(col: str) -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {}
        for k, grp in df.groupby(col):
            out[str(k)] = {
                "trades": int(len(grp)),
                "win_rate_pct": round(float((grp["pnl_r"] > 0).mean() * 100.0), 2),
                "expectancy_r": round(float(grp["pnl_r"].mean()), 3),
                "total_r": round(float(grp["pnl_r"].sum()), 2),
            }
        return out

    return {
        "total_candidates": output.total_candidate_setups,
        "total_trades": len(trades),
        "win_rate_pct": round(float(np.mean(wins) * 100.0), 2),
        "avg_win_r": round(float(np.mean(pnl_r[wins])) if np.any(wins) else 0.0, 3),
        "avg_loss_r": round(float(np.mean(pnl_r[losses])) if np.any(losses) else 0.0, 3),
        "expectancy_r": round(float(np.mean(pnl_r)), 3),
        "total_r": round(float(np.sum(pnl_r)), 2),
        "profit_factor": round(profit_factor, 3) if np.isfinite(profit_factor) else 999.0,
        "total_return_pct": round(total_return_pct, 2),
        "max_drawdown_pct": round(max_dd, 2),
        "sharpe_trade": round(sharpe_trade, 3),
        "max_losing_streak": max_streak,
        "avg_bars_held": round(float(df["bars_held"].mean()), 1),
        "by_setup_type": _group_stats("setup_type"),
        "by_poi_type": _group_stats("poi_type"),
        "by_liquidity_type": _group_stats("liquidity_type"),
        "rejected_setups": output.rejected_setups,
    }
