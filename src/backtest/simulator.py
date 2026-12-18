"""Realistic event-driven Bid/Ask backtest simulator with zero lookahead.

Key realism guarantees:
- Bid/Ask spread asymmetry:
  * LONG limit fills when Ask_low (low + spread) <= entry; SL/TP exit on Bid.
  * SHORT limit fills when Bid_high (high) >= entry; SL/TP exit on Ask (price + spread).
- Configurable slippage & spread stress multiplier (for Phase 3 1.5x–2.0x stress tests).
- Strict Inducement Sweep prerequisite before POI fill (supports both same-bar sweep+tap
  as in c2_03 and multi-leg sweep-then-tap as in c1_06).
- Conservative same-bar tie-breaker: if both SL and TP sit inside the same bar, SL hits first.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

import pandas as pd

from src.config import InstrumentConfig, RiskConfig
from src.risk.manager import OpenPosition, RiskManager
from src.types import Direction, LiquidityType, TradeResult, TradeSetup


@dataclass
class BacktestOutput:
    trades: list[TradeResult]
    equity_curve: pd.DataFrame
    rejected_setups: dict[str, int] = field(default_factory=dict)
    total_candidate_setups: int = 0


def run_bid_ask_backtest(
    ltf_df: pd.DataFrame,
    setups: list[TradeSetup],
    instrument: InstrumentConfig,
    risk_cfg: RiskConfig,
    initial_equity: float = 10_000.0,
    spread_multiplier: float = 1.0,
    slippage_pips: float = 0.3,
    max_pending_bars: int = 96,
    max_hold_bars: int = 240,
    enforce_drawdown_halt: bool = True,
    setup_filter_fn: Optional[Callable[[TradeSetup], bool]] = None,
) -> BacktestOutput:
    """Simulate candidate `TradeSetup`s bar-by-bar over `ltf_df` with exact Bid/Ask rules."""
    from dataclasses import replace

    sim_risk_cfg = risk_cfg
    if not enforce_drawdown_halt:
        sim_risk_cfg = replace(
            risk_cfg,
            max_daily_loss_pct=100.0,
            max_weekly_loss_pct=100.0,
            max_total_drawdown_pct=100.0,
        )
    risk_mgr = RiskManager(risk_cfg=sim_risk_cfg, initial_equity=initial_equity)
    slippage_price = slippage_pips * instrument.pip_size

    # Group candidate setups by exact creation bar (clone dynamic fields so repeated runs stay pure)
    arriving: dict[int, list[TradeSetup]] = {}
    orig_tp_map: dict[str, tuple[float, float]] = {}
    for s in setups:
        orig_tp_map[s.setup_id] = (s.take_profit, s.planned_rr)
        s.idm_swept = False
        s.idm_swept_bar_idx = None
        s.status = "PENDING"
        arriving.setdefault(s.created_bar_idx, []).append(s)

    pending: list[TradeSetup] = []
    open_positions: list[OpenPosition] = []
    completed: list[TradeResult] = []
    rejected_counts: dict[str, int] = {}
    equity_points: list[dict] = []

    highs = ltf_df["high"].to_numpy(dtype=float)
    lows = ltf_df["low"].to_numpy(dtype=float)
    closes = ltf_df["close"].to_numpy(dtype=float)
    spreads = ltf_df["spread"].to_numpy(dtype=float) * spread_multiplier
    timestamps = ltf_df["timestamp"].tolist()
    n = len(ltf_df)

    def _reject(reason: str) -> None:
        rejected_counts[reason] = rejected_counts.get(reason, 0) + 1

    for i in range(n):
        ts = timestamps[i]
        bid_hi = float(highs[i])
        bid_lo = float(lows[i])
        bid_cl = float(closes[i])
        spr = max(float(spreads[i]), 0.0)
        ask_hi = bid_hi + spr
        ask_lo = bid_lo + spr
        ask_cl = bid_cl + spr

        # ------------------------------------------------------------------
        # 1. Manage OPEN positions first (conservative: SL checked before TP)
        # ------------------------------------------------------------------
        still_open: list[OpenPosition] = []
        for pos in open_positions:
            setup = pos.setup
            exit_price: Optional[float] = None
            exit_reason: Optional[str] = None

            if setup.direction == Direction.LONG:
                sl_hit = bid_lo <= pos.stop_loss
                tp_hit = bid_hi >= pos.take_profit
                if sl_hit:
                    exit_price = pos.stop_loss - slippage_price
                    exit_reason = "BREAKEVEN" if pos.moved_to_breakeven and pos.stop_loss >= pos.fill_price else "SL"
                elif tp_hit:
                    exit_price = pos.take_profit
                    exit_reason = "TP"
                elif (i - pos.entry_bar_idx) >= max_hold_bars or i == n - 1:
                    exit_price = bid_cl
                    exit_reason = "EOD"
                elif risk_cfg.breakeven.enabled and not pos.moved_to_breakeven:
                    if (bid_hi - pos.fill_price) >= risk_cfg.breakeven.trigger_r_multiple * pos.initial_risk_dist:
                        pos.stop_loss = pos.fill_price + risk_cfg.breakeven.lock_in_r * pos.initial_risk_dist
                        pos.moved_to_breakeven = True
            else:
                sl_hit = ask_hi >= pos.stop_loss
                tp_hit = ask_lo <= pos.take_profit
                if sl_hit:
                    exit_price = pos.stop_loss + slippage_price
                    exit_reason = "BREAKEVEN" if pos.moved_to_breakeven and pos.stop_loss <= pos.fill_price else "SL"
                elif tp_hit:
                    exit_price = pos.take_profit
                    exit_reason = "TP"
                elif (i - pos.entry_bar_idx) >= max_hold_bars or i == n - 1:
                    exit_price = ask_cl
                    exit_reason = "EOD"
                elif risk_cfg.breakeven.enabled and not pos.moved_to_breakeven:
                    if (pos.fill_price - ask_lo) >= risk_cfg.breakeven.trigger_r_multiple * pos.initial_risk_dist:
                        pos.stop_loss = pos.fill_price - risk_cfg.breakeven.lock_in_r * pos.initial_risk_dist
                        pos.moved_to_breakeven = True

            if exit_price is not None and exit_reason is not None:
                pnl_price = (
                    (exit_price - pos.fill_price)
                    if setup.direction == Direction.LONG
                    else (pos.fill_price - exit_price)
                )
                pnl_r = pnl_price / max(pos.initial_risk_dist, 1e-12)
                pnl_currency = pnl_r * pos.risk_amount
                eq_before = risk_mgr.equity
                risk_mgr.record_trade_pnl(pnl_currency, ts)
                completed.append(
                    TradeResult(
                        setup_id=setup.setup_id,
                        symbol=setup.symbol,
                        timeframe=setup.timeframe,
                        direction=setup.direction,
                        setup_type=setup.structure_break.break_type.value,
                        poi_type=setup.selected_poi.poi_type.value,
                        liquidity_type=setup.liquidity_target.liquidity_type.value,
                        created_at=setup.created_at,
                        entry_time=pos.entry_time,
                        exit_time=ts,
                        entry_bar_idx=pos.entry_bar_idx,
                        exit_bar_idx=i,
                        entry_price=pos.fill_price,
                        stop_loss=pos.stop_loss,
                        take_profit=pos.take_profit,
                        exit_price=exit_price,
                        exit_reason=exit_reason,
                        lot_size=pos.lot_size,
                        risk_amount=pos.risk_amount,
                        pnl_currency=pnl_currency,
                        pnl_r=pnl_r,
                        spread_cost_pips=pos.spread_cost_pips,
                        slippage_pips=pos.slippage_pips,
                        equity_before=eq_before,
                        equity_after=risk_mgr.equity,
                        planned_rr=setup.planned_rr,
                        bars_held=i - pos.entry_bar_idx,
                        metadata=dict(setup.metadata),
                    )
                )
            else:
                still_open.append(pos)
        open_positions = still_open

        # ------------------------------------------------------------------
        # 2. Evaluate PENDING setups on bar `i` (strictly for setups created < i)
        # ------------------------------------------------------------------
        still_pending: list[TradeSetup] = []
        for s in pending:
            if (i - s.created_bar_idx) > max_pending_bars:
                s.status = "EXPIRED"
                _reject("expired_before_fill")
                continue

            # Phase 2 visual audit fix:
            # For LAST_EXTREME ("Last High/Low before POI trigger", Class 3 00:37:27),
            # the impulse leg naturally pushes further BEFORE retracing to sweep IDM —
            # dynamically track the new pre-pullback extreme instead of falsely expiring!
            # Only expire on `tp_hit_before_entry` for FIXED external liquidity pools.
            is_dynamic_last_ext = s.liquidity_target.liquidity_type == LiquidityType.LAST_EXTREME
            if not s.idm_swept:
                if is_dynamic_last_ext:
                    if s.direction == Direction.LONG and bid_hi > s.take_profit:
                        s.take_profit = bid_hi
                        s.planned_rr = (s.take_profit - s.entry_price) / max(abs(s.entry_price - s.stop_loss), 1e-12)
                    elif s.direction == Direction.SHORT and ask_lo < s.take_profit:
                        s.take_profit = ask_lo
                        s.planned_rr = (s.entry_price - s.take_profit) / max(abs(s.entry_price - s.stop_loss), 1e-12)
                else:
                    if s.direction == Direction.LONG and bid_hi >= s.take_profit:
                        s.status = "EXPIRED"
                        _reject("tp_hit_before_entry")
                        continue
                    if s.direction == Direction.SHORT and ask_lo <= s.take_profit:
                        s.status = "EXPIRED"
                        _reject("tp_hit_before_entry")
                        continue

            # Check Inducement Sweep prerequisite (supports same-bar sweep + POI tap!)
            if not s.idm_swept:
                if s.direction == Direction.LONG and bid_lo <= s.inducement.level:
                    s.idm_swept = True
                    s.idm_swept_bar_idx = i
                elif s.direction == Direction.SHORT and bid_hi >= s.inducement.level:
                    s.idm_swept = True
                    s.idm_swept_bar_idx = i

            if not s.idm_swept:
                still_pending.append(s)
                continue

            # Check limit tap into selected POI (Bid/Ask aware)
            tapped = (
                (s.direction == Direction.LONG and ask_lo <= s.entry_price)
                or (s.direction == Direction.SHORT and bid_hi >= s.entry_price)
            )
            if not tapped:
                # If price never tapped entry yet, keep pending unless SL violated
                still_pending.append(s)
                continue

            # Optional ML meta-model filter hook (Phase 3)
            if setup_filter_fn is not None and not setup_filter_fn(s):
                s.status = "REJECTED"
                _reject("ml_filter_rejected")
                continue

            # Hard RiskManager gate (ML cannot override)
            decision = risk_mgr.evaluate_entry(s, ts, spr, instrument, open_positions)
            if not decision.approved:
                s.status = "REJECTED"
                _reject(decision.reason)
                continue

            fill_price = (
                s.entry_price + slippage_price
                if s.direction == Direction.LONG
                else s.entry_price - slippage_price
            )
            init_risk = abs(fill_price - s.stop_loss)
            if init_risk <= 1e-12:
                s.status = "REJECTED"
                _reject("invalid_fill_sl")
                continue

            s.status = "FILLED"
            pos = OpenPosition(
                setup=s,
                entry_bar_idx=i,
                entry_time=ts,
                fill_price=fill_price,
                stop_loss=s.stop_loss,
                take_profit=s.take_profit,
                initial_risk_dist=init_risk,
                lot_size=decision.lot_size,
                risk_amount=decision.risk_amount,
                risk_pct=decision.risk_pct,
                spread_cost_pips=spr / max(instrument.pip_size, 1e-12),
                slippage_pips=slippage_pips,
            )

            # Conservative same-bar SL check on fill bar: if bar blew straight through SL, stop out immediately
            stopped_on_fill = (
                (s.direction == Direction.LONG and bid_lo <= pos.stop_loss)
                or (s.direction == Direction.SHORT and ask_hi >= pos.stop_loss)
            )
            if stopped_on_fill:
                exit_px = pos.stop_loss - slippage_price if s.direction == Direction.LONG else pos.stop_loss + slippage_price
                pnl_price = (exit_px - pos.fill_price) if s.direction == Direction.LONG else (pos.fill_price - exit_px)
                pnl_r = pnl_price / init_risk
                pnl_currency = pnl_r * pos.risk_amount
                eq_before = risk_mgr.equity
                risk_mgr.record_trade_pnl(pnl_currency, ts)
                completed.append(
                    TradeResult(
                        setup_id=s.setup_id,
                        symbol=s.symbol,
                        timeframe=s.timeframe,
                        direction=s.direction,
                        setup_type=s.structure_break.break_type.value,
                        poi_type=s.selected_poi.poi_type.value,
                        liquidity_type=s.liquidity_target.liquidity_type.value,
                        created_at=s.created_at,
                        entry_time=ts,
                        exit_time=ts,
                        entry_bar_idx=i,
                        exit_bar_idx=i,
                        entry_price=pos.fill_price,
                        stop_loss=pos.stop_loss,
                        take_profit=pos.take_profit,
                        exit_price=exit_px,
                        exit_reason="SL_SAME_BAR",
                        lot_size=pos.lot_size,
                        risk_amount=pos.risk_amount,
                        pnl_currency=pnl_currency,
                        pnl_r=pnl_r,
                        spread_cost_pips=pos.spread_cost_pips,
                        slippage_pips=slippage_pips,
                        equity_before=eq_before,
                        equity_after=risk_mgr.equity,
                        planned_rr=s.planned_rr,
                        bars_held=0,
                        metadata=dict(s.metadata),
                    )
                )
            else:
                open_positions.append(pos)
        pending = still_pending

        # ------------------------------------------------------------------
        # 3. Enqueue newly created setups AFTER bar `i` closes (usable from i+1!)
        # ------------------------------------------------------------------
        if i in arriving:
            pending.extend(arriving[i])

        equity_points.append(
            {
                "timestamp": ts,
                "equity": risk_mgr.equity,
                "drawdown_pct": risk_mgr.current_drawdown_pct,
                "open_positions": len(open_positions),
            }
        )

    # Restore original setup TPs so repeated simulator calls remain side-effect-free
    for s in setups:
        if s.setup_id in orig_tp_map:
            s.take_profit, s.planned_rr = orig_tp_map[s.setup_id]

    eq_df = pd.DataFrame(equity_points)
    return BacktestOutput(
        trades=completed,
        equity_curve=eq_df,
        rejected_setups=rejected_counts,
        total_candidate_setups=len(setups),
    )
