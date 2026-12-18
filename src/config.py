"""Configuration loaders for configs/strategy.yaml, configs/risk.yaml, and configs/instruments.yaml."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIGS_DIR = REPO_ROOT / "configs"


@dataclass
class InstrumentConfig:
    symbol: str
    enabled: bool
    broker_symbol: str
    asset_class: str
    pip_size: float
    tick_size: float
    contract_size: float
    typical_spread_pips: float
    max_allowed_spread_pips: float
    notes: str = ""

    @property
    def typical_spread_price(self) -> float:
        return self.typical_spread_pips * self.pip_size

    @property
    def max_allowed_spread_price(self) -> float:
        return self.max_allowed_spread_pips * self.pip_size


@dataclass
class RolloverBlackoutConfig:
    enabled: bool = True
    timezone: str = "UTC"
    start_hhmm: str = "21:45"
    end_hhmm: str = "23:15"
    block_weekend_gap_minutes: int = 60


@dataclass
class BreakevenConfig:
    enabled: bool = False
    trigger_r_multiple: float = 2.0
    lock_in_r: float = 0.1


@dataclass
class RiskConfig:
    risk_per_trade_pct: float = 0.75
    max_daily_loss_pct: float = 3.0
    max_weekly_loss_pct: float = 6.0
    max_total_drawdown_pct: float = 9.0
    max_open_trades_total: int = 3
    max_open_trades_per_symbol: int = 1
    allow_risk_free_stacking: bool = True
    max_total_open_risk_pct: float = 2.0
    max_correlated_usd_trades: int = 2
    min_risk_reward_ratio: float = 2.0
    max_spread_to_sl_ratio: float = 0.15
    rollover_blackout: RolloverBlackoutConfig = field(default_factory=RolloverBlackoutConfig)
    breakeven: BreakevenConfig = field(default_factory=BreakevenConfig)


@dataclass
class StrategyConfig:
    htf_bias: list[str] = field(default_factory=lambda: ["4H", "1D"])
    ltf_execution: list[str] = field(default_factory=lambda: ["15m", "30m", "45m", "1H"])
    default_ltf: str = "15m"
    high_atr_percentile: float = 0.70
    low_atr_percentile: float = 0.30

    level_anchor: str = "wick_tip"
    swing_left_bars: int = 2
    swing_right_bars: int = 2
    allow_internal_reversal_mss: bool = True
    require_body_close_for_mss: bool = True
    require_body_close_for_dbos: bool = True
    allow_equal_extreme_mss: bool = True
    exclude_news_manipulation_wicks: bool = True
    news_wick_atr_threshold: float = 2.5

    inducement_level_anchor: str = "wick_tip"
    must_form_after_break_close: bool = True
    allow_single_candle_inducement: bool = True
    require_continuation_break: bool = True
    allow_multi_leg_sweep_before_tap: bool = True

    ob_require_engulfing: bool = True
    ob_allow_three_candle_engulfing: bool = True
    ob_allow_doji_at_extreme: bool = True
    ob_doji_body_to_range_max: float = 0.12
    ob_doji_entry_mode: str = "body_midpoint"
    ob_entry_rule: str = "wick_if_short_else_body"
    ob_long_wick_ratio_threshold: float = 1.0
    bb_marking_mode: str = "body_only"
    bb_mitigation_mode: str = "body_only"
    native_tf_mitigation_only: bool = True
    merge_same_level_pois_atr_tol: float = 0.25
    disqualify_pois_before_inducement: bool = True
    disqualify_mitigated_during_idm: bool = True
    selection_rule: str = "closest_unmitigated_to_idm"
    exclude_fvgs: bool = True
    exclude_candlestick_confirmations: bool = True

    sl_anchor: str = "poi_distal_edge"
    sl_ob_lookback_candles: int = 1
    sl_bb_lookback_candles: int = 2
    sl_buffer_atr_mult: float = 0.15
    tp_mode: str = "nearest_dol"
    tp_liquidity_types: list[str] = field(
        default_factory=lambda: [
            "trendline_liquidity",
            "ranging_liquidity",
            "equal_highs_lows",
            "last_extreme_before_poi",
        ]
    )
    forbid_countertrend_inside_liquidity: bool = True

    ml_enabled: bool = False
    ml_model_path: str = ""
    ml_min_probability_threshold: float = 0.55


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def load_instruments(path: Path | None = None) -> dict[str, InstrumentConfig]:
    raw = _load_yaml(path or CONFIGS_DIR / "instruments.yaml").get("instruments", {})
    out: dict[str, InstrumentConfig] = {}
    for sym, cfg in raw.items():
        out[sym] = InstrumentConfig(
            symbol=sym,
            enabled=bool(cfg.get("enabled", False)),
            broker_symbol=str(cfg.get("broker_symbol", sym)),
            asset_class=str(cfg.get("asset_class", "forex")),
            pip_size=float(cfg["pip_size"]),
            tick_size=float(cfg["tick_size"]),
            contract_size=float(cfg["contract_size"]),
            typical_spread_pips=float(cfg["typical_spread_pips"]),
            max_allowed_spread_pips=float(cfg["max_allowed_spread_pips"]),
            notes=str(cfg.get("notes", "")),
        )
    return out


def load_risk_config(path: Path | None = None) -> RiskConfig:
    raw = _load_yaml(path or CONFIGS_DIR / "risk.yaml").get("risk", {})
    rb_raw = raw.get("rollover_blackout", {})
    be_raw = raw.get("breakeven", {})
    return RiskConfig(
        risk_per_trade_pct=float(raw.get("risk_per_trade_pct", 0.75)),
        max_daily_loss_pct=float(raw.get("max_daily_loss_pct", 3.0)),
        max_weekly_loss_pct=float(raw.get("max_weekly_loss_pct", 6.0)),
        max_total_drawdown_pct=float(raw.get("max_total_drawdown_pct", 9.0)),
        max_open_trades_total=int(raw.get("max_open_trades_total", 3)),
        max_open_trades_per_symbol=int(raw.get("max_open_trades_per_symbol", 1)),
        allow_risk_free_stacking=bool(raw.get("allow_risk_free_stacking", True)),
        max_total_open_risk_pct=float(raw.get("max_total_open_risk_pct", 2.0)),
        max_correlated_usd_trades=int(raw.get("max_correlated_usd_trades", 2)),
        min_risk_reward_ratio=float(raw.get("min_risk_reward_ratio", 2.0)),
        max_spread_to_sl_ratio=float(raw.get("max_spread_to_sl_ratio", 0.15)),
        rollover_blackout=RolloverBlackoutConfig(
            enabled=bool(rb_raw.get("enabled", True)),
            timezone=str(rb_raw.get("timezone", "UTC")),
            start_hhmm=str(rb_raw.get("start_hhmm", "21:45")),
            end_hhmm=str(rb_raw.get("end_hhmm", "23:15")),
            block_weekend_gap_minutes=int(rb_raw.get("block_weekend_gap_minutes", 60)),
        ),
        breakeven=BreakevenConfig(
            enabled=bool(be_raw.get("enabled", False)),
            trigger_r_multiple=float(be_raw.get("trigger_r_multiple", 2.0)),
            lock_in_r=float(be_raw.get("lock_in_r", 0.1)),
        ),
    )


def load_strategy_config(path: Path | None = None) -> StrategyConfig:
    raw = _load_yaml(path or CONFIGS_DIR / "strategy.yaml")
    tf = raw.get("timeframes", {})
    vmap = tf.get("volatility_ltf_map", {})
    st = raw.get("structure", {})
    idm = raw.get("inducement", {})
    poi = raw.get("poi", {})
    ex = raw.get("exits", {})
    ml = raw.get("ml_filter", {})
    return StrategyConfig(
        htf_bias=list(tf.get("htf_bias", ["4H", "1D"])),
        ltf_execution=list(tf.get("ltf_execution", ["15m", "30m", "45m", "1H"])),
        default_ltf=str(tf.get("default_ltf", "15m")),
        high_atr_percentile=float(vmap.get("high_atr_percentile", 0.70)),
        low_atr_percentile=float(vmap.get("low_atr_percentile", 0.30)),
        level_anchor=str(st.get("level_anchor", "wick_tip")),
        swing_left_bars=int(st.get("swing_left_bars", 2)),
        swing_right_bars=int(st.get("swing_right_bars", 2)),
        allow_internal_reversal_mss=bool(st.get("allow_internal_reversal_mss", True)),
        require_body_close_for_mss=bool(st.get("require_body_close_for_mss", True)),
        require_body_close_for_dbos=bool(st.get("require_body_close_for_dbos", True)),
        allow_equal_extreme_mss=bool(st.get("allow_equal_extreme_mss", True)),
        exclude_news_manipulation_wicks=bool(st.get("exclude_news_manipulation_wicks", True)),
        news_wick_atr_threshold=float(st.get("news_wick_atr_threshold", 2.5)),
        inducement_level_anchor=str(idm.get("level_anchor", "wick_tip")),
        must_form_after_break_close=bool(idm.get("must_form_after_break_close", True)),
        allow_single_candle_inducement=bool(idm.get("allow_single_candle_inducement", True)),
        require_continuation_break=bool(idm.get("require_continuation_break", True)),
        allow_multi_leg_sweep_before_tap=bool(idm.get("allow_multi_leg_sweep_before_tap", True)),
        ob_require_engulfing=bool(poi.get("ob_require_engulfing", True)),
        ob_allow_three_candle_engulfing=bool(poi.get("ob_allow_three_candle_engulfing", True)),
        ob_allow_doji_at_extreme=bool(poi.get("ob_allow_doji_at_extreme", True)),
        ob_doji_body_to_range_max=float(poi.get("ob_doji_body_to_range_max", 0.12)),
        ob_doji_entry_mode=str(poi.get("ob_doji_entry_mode", "body_midpoint")),
        ob_entry_rule=str(poi.get("ob_entry_rule", "wick_if_short_else_body")),
        ob_long_wick_ratio_threshold=float(poi.get("ob_long_wick_ratio_threshold", 1.0)),
        bb_marking_mode=str(poi.get("bb_marking_mode", "body_only")),
        bb_mitigation_mode=str(poi.get("bb_mitigation_mode", "body_only")),
        native_tf_mitigation_only=bool(poi.get("native_tf_mitigation_only", True)),
        merge_same_level_pois_atr_tol=float(poi.get("merge_same_level_pois_atr_tol", 0.25)),
        disqualify_pois_before_inducement=bool(poi.get("disqualify_pois_before_inducement", True)),
        disqualify_mitigated_during_idm=bool(poi.get("disqualify_mitigated_during_idm", True)),
        selection_rule=str(poi.get("selection_rule", "closest_unmitigated_to_idm")),
        exclude_fvgs=bool(poi.get("exclude_fvgs", True)),
        exclude_candlestick_confirmations=bool(poi.get("exclude_candlestick_confirmations", True)),
        sl_anchor=str(ex.get("sl_anchor", "poi_distal_edge")),
        sl_ob_lookback_candles=int(ex.get("sl_ob_lookback_candles", 1)),
        sl_bb_lookback_candles=int(ex.get("sl_bb_lookback_candles", 2)),
        sl_buffer_atr_mult=float(ex.get("sl_buffer_atr_mult", 0.15)),
        tp_mode=str(ex.get("tp_mode", "nearest_dol")),
        tp_liquidity_types=list(
            ex.get(
                "tp_liquidity_types",
                [
                    "trendline_liquidity",
                    "ranging_liquidity",
                    "equal_highs_lows",
                    "last_extreme_before_poi",
                ],
            )
        ),
        forbid_countertrend_inside_liquidity=bool(
            ex.get("forbid_countertrend_inside_liquidity", True)
        ),
        ml_enabled=bool(ml.get("enabled", False)),
        ml_model_path=str(ml.get("model_path", "")),
        ml_min_probability_threshold=float(ml.get("min_probability_threshold", 0.55)),
    )
