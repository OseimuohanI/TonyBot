"""Deterministic hard risk management guardrails (configs/risk.yaml).

Independent of any ML model: no signal can bypass daily/weekly/total drawdown
kill-switches, rollover/spread-hour blocks, spread-to-SL limits, or exposure caps.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import pandas as pd

from src.config import InstrumentConfig, RiskConfig
from src.types import Direction, TradeSetup


@dataclass
class OpenPosition:
    setup: TradeSetup
    entry_bar_idx: int
    entry_time: pd.Timestamp
    fill_price: float
    stop_loss: float
    take_profit: float
    initial_risk_dist: float
    lot_size: float
    risk_amount: float
    risk_pct: float
    spread_cost_pips: float
    slippage_pips: float
    moved_to_breakeven: bool = False

    @property
    def is_risk_free(self) -> bool:
        if self.setup.direction == Direction.LONG:
            return self.stop_loss >= self.fill_price
        return self.stop_loss <= self.fill_price


@dataclass
class RiskDecision:
    approved: bool
    reason: str
    lot_size: float = 0.0
    risk_amount: float = 0.0
    risk_pct: float = 0.0


def _parse_hhmm(hhmm: str) -> int:
    h, m = hhmm.split(":")
    return int(h) * 60 + int(m)


def is_in_rollover_blackout(ts: pd.Timestamp, risk_cfg: RiskConfig) -> tuple[bool, str]:
    """Check Tony Iyke's 'no spread hour' / rollover and Sunday market-open guardrails."""
    rb = risk_cfg.rollover_blackout
    if not rb.enabled:
        return False, ""

    utc_ts = ts.tz_convert("UTC") if ts.tzinfo is not None else ts.tz_localize("UTC")
    mins = utc_ts.hour * 60 + utc_ts.minute
    start_m = _parse_hhmm(rb.start_hhmm)
    end_m = _parse_hhmm(rb.end_hhmm)

    if start_m <= end_m:
        in_window = start_m <= mins < end_m
    else:
        in_window = mins >= start_m or mins < end_m

    if in_window:
        return True, "rollover_spread_hour_blackout"

    # Sunday FX/Gold open typically 21:00–22:00 UTC -> block first N minutes post-open
    if utc_ts.day_of_week == 6:  # Sunday
        open_m = 22 * 60
        if open_m <= mins < open_m + rb.block_weekend_gap_minutes:
            return True, "sunday_market_open_blackout"

    return False, ""


class RiskManager:
    """Stateful hard risk controller shared between backtester and live/demo execution."""

    def __init__(self, risk_cfg: RiskConfig, initial_equity: float = 10_000.0) -> None:
        self.cfg = risk_cfg
        self.initial_equity = float(initial_equity)
        self.equity = float(initial_equity)
        self.high_water_mark = float(initial_equity)

        self._current_day: Optional[pd.Timestamp] = None
        self._day_start_equity = float(initial_equity)
        self._current_week: Optional[tuple[int, int]] = None
        self._week_start_equity = float(initial_equity)

    def sync_period_anchors(self, ts: pd.Timestamp) -> None:
        utc_ts = ts.tz_convert("UTC") if ts.tzinfo is not None else ts.tz_localize("UTC")
        day_key = utc_ts.normalize()
        iso = utc_ts.isocalendar()
        week_key = (int(iso.year), int(iso.week))

        if self._current_day != day_key:
            self._current_day = day_key
            self._day_start_equity = self.equity
        if self._current_week != week_key:
            self._current_week = week_key
            self._week_start_equity = self.equity

    def record_trade_pnl(self, pnl_currency: float, ts: pd.Timestamp) -> None:
        self.sync_period_anchors(ts)
        self.equity += float(pnl_currency)
        if self.equity > self.high_water_mark:
            self.high_water_mark = self.equity

    @property
    def current_drawdown_pct(self) -> float:
        if self.high_water_mark <= 0:
            return 100.0
        return max(0.0, (self.high_water_mark - self.equity) / self.high_water_mark * 100.0)

    @property
    def daily_loss_pct(self) -> float:
        if self._day_start_equity <= 0:
            return 100.0
        return max(0.0, (self._day_start_equity - self.equity) / self._day_start_equity * 100.0)

    @property
    def weekly_loss_pct(self) -> float:
        if self._week_start_equity <= 0:
            return 100.0
        return max(0.0, (self._week_start_equity - self.equity) / self._week_start_equity * 100.0)

    def evaluate_entry(
        self,
        setup: TradeSetup,
        ts: pd.Timestamp,
        live_spread_price: float,
        instrument: InstrumentConfig,
        open_positions: list[OpenPosition],
    ) -> RiskDecision:
        """Deterministically approve or reject a candidate entry and compute position size."""
        self.sync_period_anchors(ts)

        # 1. Hard drawdown kill-switches
        if self.current_drawdown_pct >= self.cfg.max_total_drawdown_pct:
            return RiskDecision(False, "max_total_drawdown_halt")
        if self.daily_loss_pct >= self.cfg.max_daily_loss_pct:
            return RiskDecision(False, "max_daily_loss_halt")
        if self.weekly_loss_pct >= self.cfg.max_weekly_loss_pct:
            return RiskDecision(False, "max_weekly_loss_halt")

        # 2. Rollover / spread-hour blackout
        blocked, rb_reason = is_in_rollover_blackout(ts, self.cfg)
        if blocked:
            return RiskDecision(False, rb_reason)

        # 3. Spread & net Risk-to-Reward hygiene
        sl_dist = abs(setup.entry_price - setup.stop_loss)
        if sl_dist <= 1e-12:
            return RiskDecision(False, "invalid_zero_sl_distance")

        if live_spread_price > instrument.max_allowed_spread_price:
            return RiskDecision(False, "spread_exceeds_instrument_cap")

        if (live_spread_price / sl_dist) > self.cfg.max_spread_to_sl_ratio:
            return RiskDecision(False, "spread_to_sl_ratio_exceeded")

        # Net R:R accounting for spread friction
        reward_dist = (
            (setup.take_profit - setup.entry_price)
            if setup.direction == Direction.LONG
            else (setup.entry_price - setup.take_profit)
        )
        net_rr = (reward_dist - live_spread_price) / sl_dist
        if net_rr < self.cfg.min_risk_reward_ratio:
            return RiskDecision(False, "below_min_risk_reward_ratio")

        # 4. Concurrent exposure & risk-free stacking checks
        if len(open_positions) >= self.cfg.max_open_trades_total:
            return RiskDecision(False, "max_open_trades_total_reached")

        same_sym = [p for p in open_positions if p.setup.symbol == setup.symbol]
        if len(same_sym) >= self.cfg.max_open_trades_per_symbol:
            # Tony Iyke stacking permitted ONLY when all existing positions on symbol are risk-free
            if not (self.cfg.allow_risk_free_stacking and all(p.is_risk_free for p in same_sym)):
                return RiskDecision(False, "max_open_trades_per_symbol_reached")

        if "USD" in setup.symbol:
            usd_open = sum(1 for p in open_positions if "USD" in p.setup.symbol)
            if usd_open >= self.cfg.max_correlated_usd_trades:
                return RiskDecision(False, "max_correlated_usd_trades_reached")

        active_risk_pct = sum(0.0 if p.is_risk_free else p.risk_pct for p in open_positions)
        if active_risk_pct + self.cfg.risk_per_trade_pct > self.cfg.max_total_open_risk_pct + 1e-9:
            return RiskDecision(False, "max_total_open_risk_pct_exceeded")

        # 5. Fixed fractional lot sizing
        risk_pct = self.cfg.risk_per_trade_pct
        risk_amount = self.equity * (risk_pct / 100.0)
        # Approximate quote-to-USD conversion for non-USD quote pairs (e.g. GBPJPY)
        quote_to_usd = 1.0
        if setup.symbol.endswith("JPY") and setup.entry_price > 10.0:
            quote_to_usd = 1.0 / 150.0
        elif setup.symbol.endswith("CAD"):
            quote_to_usd = 1.0 / 1.38

        loss_per_standard_lot = sl_dist * instrument.contract_size * quote_to_usd
        if loss_per_standard_lot <= 1e-12:
            return RiskDecision(False, "invalid_lot_calculation")

        lot_size = max(0.01, round(risk_amount / loss_per_standard_lot, 2))
        return RiskDecision(
            approved=True,
            reason="approved",
            lot_size=lot_size,
            risk_amount=risk_amount,
            risk_pct=risk_pct,
        )
