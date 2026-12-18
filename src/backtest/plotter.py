"""TradingView-style Visual Parity Chart Plotter (Phase 2 verification tool).

Renders high-resolution PNG charts mirroring Tony Iyke's exact TradingView styling:
- Blue bullish / Black bearish candlesticks on a clean light canvas
- Horizontal MSS / Double BOS lines & Inducement line
- Shaded pale-blue selected OB / BB zone + dashed disqualified POIs
- TradingView-style Red SL / Blue TP Risk-Reward projection tool
- Entry & Exit markers + header summary for rapid human & automated parity audit.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import pandas as pd

from src.types import Direction, TradeResult, TradeSetup


def plot_setup_parity_chart(
    ltf_df: pd.DataFrame,
    setup: TradeSetup,
    trade: Optional[TradeResult] = None,
    out_path: Optional[str | Path] = None,
    bars_before: int = 45,
    bars_after: int = 55,
) -> Path | None:
    """Plot a single detected Tony Iyke setup with all structural annotations."""
    anchor_bar = setup.structure_break.origin_bar_idx
    end_ref = trade.exit_bar_idx if trade is not None else setup.created_bar_idx
    start = max(0, anchor_bar - bars_before)
    end = min(len(ltf_df) - 1, max(setup.created_bar_idx, end_ref) + bars_after)

    win = ltf_df.iloc[start : end + 1].reset_index(drop=True)
    if len(win) < 5:
        return None

    def to_x(bar_idx: int) -> float:
        return float(bar_idx - start)

    fig, ax = plt.subplots(figsize=(14, 7.5), dpi=150)
    fig.patch.set_facecolor("#F6F6FB")
    ax.set_facecolor("#F6F6FB")

    # 1. Draw candlesticks (Tony Iyke color theme: royal blue bullish, near-black bearish)
    for idx, row in win.iterrows():
        o, h, l, c = float(row["open"]), float(row["high"]), float(row["low"]), float(row["close"])
        is_bull = c >= o
        color = "#1F4ED8" if is_bull else "#1B1E28"
        ax.plot([idx, idx], [l, h], color=color, linewidth=0.9, zorder=2)
        body_bot = min(o, c)
        body_h = max(abs(c - o), (h - l) * 0.03)
        rect = Rectangle(
            (idx - 0.34, body_bot),
            0.68,
            body_h,
            facecolor=color,
            edgecolor=color,
            linewidth=0.5,
            zorder=3,
        )
        ax.add_patch(rect)

    x_max = len(win) - 1

    # 2. Draw MSS / Double BOS structural break lines
    brk = setup.structure_break
    brk_x = to_x(brk.break_bar_idx)
    for lvl_idx, lvl in enumerate(brk.broken_levels):
        src_x = (
            to_x(brk.swing_indices_broken[lvl_idx])
            if lvl_idx < len(brk.swing_indices_broken)
            else max(0.0, brk_x - 15)
        )
        ax.plot([max(0.0, src_x), brk_x], [lvl, lvl], color="#111827", linewidth=1.1, zorder=4)
    ax.text(
        brk_x,
        brk.broken_levels[-1],
        f" {brk.break_type.value}",
        fontsize=8.5,
        fontweight="bold",
        color="#111827",
        va="bottom" if setup.direction == Direction.LONG else "top",
    )

    # 3. Draw Inducement horizontal line
    idm = setup.inducement
    idm_x0 = max(0.0, to_x(idm.pullback_bar_idx))
    idm_x1 = min(x_max, to_x(trade.entry_bar_idx) if trade else to_x(idm.confirmed_bar_idx) + 12)
    ax.plot([idm_x0, idm_x1], [idm.level, idm.level], color="#4B5563", linestyle="--", linewidth=1.0, zorder=4)
    ax.text(
        idm_x0,
        idm.level,
        " IDM" + (" (1c)" if idm.is_single_candle else ""),
        fontsize=8,
        color="#374151",
        va="top" if setup.direction == Direction.LONG else "bottom",
    )

    # 4. Draw Disqualified POIs (light dashed gray outlines)
    for dpoi in setup.disqualified_pois:
        px = max(0.0, to_x(dpoi.origin_bar_idx))
        rect = Rectangle(
            (px, dpoi.zone_low),
            max(6.0, to_x(setup.created_bar_idx) - px),
            max(dpoi.zone_high - dpoi.zone_low, 1e-6),
            facecolor="#9CA3AF",
            edgecolor="#6B7280",
            alpha=0.12,
            linestyle=":",
            linewidth=0.8,
            zorder=1,
        )
        ax.add_patch(rect)

    # 5. Draw Selected OB / BB POI (Tony Iyke pale-blue shaded rectangle)
    poi = setup.selected_poi
    poi_x0 = max(0.0, to_x(poi.origin_bar_idx))
    poi_x1 = min(x_max, to_x(trade.entry_bar_idx) + 4 if trade else x_max - 2)
    poi_rect = Rectangle(
        (poi_x0, poi.zone_low),
        max(4.0, poi_x1 - poi_x0),
        max(poi.zone_high - poi.zone_low, 1e-6),
        facecolor="#6366F1",
        edgecolor="#4338CA",
        alpha=0.22,
        linewidth=1.0,
        zorder=2,
    )
    ax.add_patch(poi_rect)
    ax.text(
        poi_x0 + 0.5,
        poi.zone_high,
        f" Selected {poi.poi_type.value}",
        fontsize=8,
        fontweight="bold",
        color="#312E81",
        va="bottom",
    )

    # 6. Draw TradingView-style Risk-Reward Box (Pink SL / Blue TP)
    box_x0 = to_x(trade.entry_bar_idx) if trade else to_x(setup.created_bar_idx) + 1
    box_x1 = to_x(trade.exit_bar_idx) if trade else min(x_max, box_x0 + 20)
    box_w = max(3.0, box_x1 - box_x0)

    sl_bot = min(setup.entry_price, setup.stop_loss)
    sl_h = abs(setup.entry_price - setup.stop_loss)
    tp_bot = min(setup.entry_price, setup.take_profit)
    tp_h = abs(setup.take_profit - setup.entry_price)

    ax.add_patch(
        Rectangle((box_x0, sl_bot), box_w, sl_h, facecolor="#EF4444", alpha=0.22, edgecolor="#DC2626", linewidth=0.8, zorder=1)
    )
    ax.add_patch(
        Rectangle((box_x0, tp_bot), box_w, tp_h, facecolor="#2563EB", alpha=0.20, edgecolor="#1D4ED8", linewidth=0.8, zorder=1)
    )

    # 7. Mark actual fill & exit if trade executed
    if trade is not None:
        ax.scatter(
            [to_x(trade.entry_bar_idx)],
            [trade.entry_price],
            marker="^" if setup.direction == Direction.LONG else "v",
            s=70,
            color="#059669",
            zorder=6,
            label="Entry",
        )
        ax.scatter(
            [to_x(trade.exit_bar_idx)],
            [trade.exit_price],
            marker="x",
            s=75,
            color="#DC2626" if trade.pnl_r < 0 else "#059669",
            linewidths=2.0,
            zorder=6,
            label=f"Exit ({trade.exit_reason}: {trade.pnl_r:+.2f}R)",
        )

    outcome_str = (
        f" | Result: {trade.exit_reason} ({trade.pnl_r:+.2f}R)"
        if trade is not None
        else f" | Status: {setup.status}"
    )
    ax.set_title(
        f"{setup.symbol} {setup.timeframe} | {setup.direction.value} {brk.break_type.value} -> "
        f"{poi.poi_type.value} | TP: {setup.liquidity_target.liquidity_type.value} | "
        f"HTF Bias: {setup.bias_state.method.value} | Planned R:R 1:{setup.planned_rr:.1f}{outcome_str}",
        fontsize=10,
        fontweight="bold",
        color="#111827",
        pad=10,
    )

    # Format sparse UTC time ticks
    tick_step = max(1, len(win) // 8)
    ticks = list(range(0, len(win), tick_step))
    ax.set_xticks(ticks)
    ax.set_xticklabels(
        [win["timestamp"].iloc[t].strftime("%m-%d %H:%M") for t in ticks],
        fontsize=8,
        rotation=15,
    )
    ax.yaxis.tick_right()
    ax.grid(True, linestyle=":", alpha=0.35, color="#9CA3AF")
    if trade is not None:
        ax.legend(loc="upper left", fontsize=8.5, framealpha=0.85)

    plt.tight_layout()
    saved: Path | None = None
    if out_path is not None:
        saved = Path(out_path)
        saved.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(saved, dpi=150)
    plt.close(fig)
    return saved
