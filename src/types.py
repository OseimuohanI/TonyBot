"""Typed domain models for the Tony Iyke deterministic SMC engine and backtester."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional

import pandas as pd


class Direction(str, Enum):
    LONG = "LONG"
    SHORT = "SHORT"
    NEUTRAL = "NEUTRAL"


class BiasMethod(str, Enum):
    UPTREND_TL = "uptrend_trendline"
    DOWNTREND_TL = "downtrend_trendline"
    RANGE_SR = "range_sr"
    HTF_DIRECT_SMC = "htf_direct_smc"
    NONE = "none"


class BreakType(str, Enum):
    MSS = "MSS"
    DOUBLE_BOS = "DOUBLE_BOS"


class POIType(str, Enum):
    ORDER_BLOCK = "OB"
    BREAKER_BLOCK = "BB"


class LiquidityType(str, Enum):
    TRENDLINE = "trendline_liquidity"
    RANGING = "ranging_liquidity"
    EQUAL_EXTREMES = "equal_highs_lows"
    LAST_EXTREME = "last_extreme_before_poi"
    HTF_CYCLE = "htf_cycle_target"


@dataclass(frozen=True)
class SwingPoint:
    """Causal swing high or swing low confirmed strictly at `confirmed_idx`."""

    bar_idx: int
    confirmed_idx: int
    timestamp: pd.Timestamp
    price: float
    kind: str  # "HIGH" | "LOW"
    body_price: float
    is_news_spike: bool = False


@dataclass
class BiasState:
    """HTF (4H/1D) directional bias state at a given bar."""

    direction: Direction = Direction.NEUTRAL
    method: BiasMethod = BiasMethod.NONE
    htf_timeframe: str = "4H"
    cycle_target: Optional[float] = None
    htf_zone_low: Optional[float] = None
    htf_zone_high: Optional[float] = None
    htf_zone_tapped: bool = False
    ltf_mss_confirmed: bool = False
    confirmed_at: Optional[pd.Timestamp] = None
    invalidation_level: Optional[float] = None
    cycle_progress_pct: float = 0.0
    trendline_slope: float = 0.0


@dataclass(frozen=True)
class StructureBreak:
    """Validated MSS or Double BOS confirmed on candle body close."""

    break_type: BreakType
    direction: Direction
    break_bar_idx: int
    timestamp: pd.Timestamp
    broken_levels: tuple[float, ...]
    origin_bar_idx: int
    origin_price: float
    swing_indices_broken: tuple[int, ...] = ()


@dataclass(frozen=True)
class Inducement:
    """First pullback after MSS/DBOS, optionally validated by continuation break."""

    direction: Direction
    level: float
    pullback_bar_idx: int
    confirmed_bar_idx: int
    timestamp: pd.Timestamp
    is_single_candle: bool
    broke_prior_extreme: bool
    push_ratio: float
    pre_pullback_extreme: float


@dataclass
class POI:
    """Candidate Order Block (OB) or Breaker Block (BB)."""

    poi_type: POIType
    direction: Direction
    origin_bar_idx: int
    timestamp: pd.Timestamp
    zone_low: float
    zone_high: float
    entry_price: float
    distal_price: float
    body_low: float
    body_high: float
    timeframe: str
    is_doji: bool = False
    is_three_candle_ob: bool = False
    entry_wick_to_body_ratio: float = 0.0
    mitigated_after_break: bool = False
    mitigated_bar_idx: Optional[int] = None
    disqualified_reason: Optional[str] = None
    sl_anchor_candles: int = 1


@dataclass(frozen=True)
class LiquidityTarget:
    """Identified Draw on Liquidity (DOL) take-profit target."""

    liquidity_type: LiquidityType
    direction: Direction
    target_price: float
    anchor_bar_idx: int
    touch_count: int = 1
    fit_r2: float = 0.0
    range_low: Optional[float] = None
    range_high: Optional[float] = None


@dataclass
class TradeSetup:
    """Complete deterministic Tony Iyke candidate setup ready for backtest or ML scoring."""

    setup_id: str
    symbol: str
    timeframe: str
    direction: Direction
    created_bar_idx: int
    created_at: pd.Timestamp
    structure_break: StructureBreak
    inducement: Inducement
    selected_poi: POI
    disqualified_pois: list[POI]
    liquidity_target: LiquidityTarget
    bias_state: BiasState
    entry_price: float
    stop_loss: float
    take_profit: float
    planned_rr: float
    atr_at_creation: float
    # Discretionary / ML diagnostic metrics captured causally at creation time
    approach_impulsiveness: float = 0.0
    tll_touch_count: int = 0
    tll_r2: float = 0.0
    atr_percentile: float = 0.5
    metadata: dict[str, Any] = field(default_factory=dict)

    # Lifecycle state updated causally during simulation
    idm_swept: bool = False
    idm_swept_bar_idx: Optional[int] = None
    status: str = "PENDING"  # PENDING | FILLED | EXPIRED | INVALIDATED | REJECTED


@dataclass
class TradeResult:
    """Executed trade record from bid/ask simulation."""

    setup_id: str
    symbol: str
    timeframe: str
    direction: Direction
    setup_type: str  # MSS | DOUBLE_BOS
    poi_type: str  # OB | BB
    liquidity_type: str
    created_at: pd.Timestamp
    entry_time: pd.Timestamp
    exit_time: pd.Timestamp
    entry_bar_idx: int
    exit_bar_idx: int
    entry_price: float
    stop_loss: float
    take_profit: float
    exit_price: float
    exit_reason: str  # TP | SL | EOD | BREAKEVEN
    lot_size: float
    risk_amount: float
    pnl_currency: float
    pnl_r: float
    spread_cost_pips: float
    slippage_pips: float
    equity_before: float
    equity_after: float
    planned_rr: float
    bars_held: int
    metadata: dict[str, Any] = field(default_factory=dict)
