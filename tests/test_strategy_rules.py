"""Unit tests covering frozen Tony Iyke strategy rules, risk guardrails, and bid/ask simulator."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.backtest.metrics import compute_metrics
from src.backtest.plotter import plot_setup_parity_chart
from src.backtest.simulator import run_bid_ask_backtest
from src.config import load_instruments, load_risk_config, load_strategy_config
from src.data.resampler import resample_ohlcv
from src.data.synthetic import (
    make_bullish_mss_bb_fixture,
    make_candle_df,
    make_synthetic_market_series,
)
from src.risk.manager import OpenPosition, RiskManager, is_in_rollover_blackout
from src.strategy.engine import TonyIykeEngine
from src.strategy.poi import (
    _is_bullish_ob_at,
    apply_four_rules_poi_selection,
    build_breaker_block,
    build_order_block,
)
from src.strategy.swings import compute_atr, detect_causal_swings
from src.types import (
    BiasState,
    BreakType,
    Direction,
    Inducement,
    LiquidityTarget,
    LiquidityType,
    POI,
    POIType,
    StructureBreak,
    TradeSetup,
)


def test_configs_load_cleanly() -> None:
    instruments = load_instruments()
    risk = load_risk_config()
    strat = load_strategy_config()

    assert instruments["XAUUSD"].enabled is True
    assert instruments["GBPJPY"].enabled is True
    assert instruments["GBPUSD"].enabled is True
    assert risk.risk_per_trade_pct == 0.75
    assert risk.max_daily_loss_pct == 3.0
    assert strat.bb_marking_mode == "body_only"
    assert strat.ob_allow_three_candle_engulfing is True
    assert strat.ob_doji_entry_mode == "body_midpoint"
    assert strat.native_tf_mitigation_only is True


def test_ob_wick_vs_body_doji_and_three_candle_engulfing() -> None:
    cfg = load_strategy_config()

    # 1. Small upper wick (0.2 <= body 1.0) -> enter at WICK TIP (101.2)
    df_small = make_candle_df([(101.0, 101.2, 99.5, 100.0)])
    ob_small = build_order_block(df_small, 0, Direction.LONG, "15m", cfg)
    assert ob_small.entry_price == 101.2
    assert ob_small.distal_price == 99.5

    # 2. Long upper wick (2.5 > body 1.0) -> enter at BODY TOP (101.0), ignoring lower wick
    df_long = make_candle_df([(101.0, 103.5, 98.0, 100.0)])
    ob_long = build_order_block(df_long, 0, Direction.LONG, "15m", cfg)
    assert ob_long.entry_price == 101.0
    assert ob_long.distal_price == 98.0

    # 3. Doji OB (q02) -> enter at BODY MIDPOINT (100.05), SL beyond opposite wick (99.0)
    df_doji = make_candle_df([(100.0, 101.0, 99.0, 100.1)])
    ob_doji = build_order_block(df_doji, 0, Direction.LONG, "15m", cfg, is_doji=True)
    assert abs(ob_doji.entry_price - 100.05) < 1e-9
    assert ob_doji.distal_price == 99.0

    # 4. 3-Candle Engulfing OB (q10): bar 0 bearish, bar 1 small pause, bar 2 engulfs both!
    df_3c = make_candle_df(
        [
            (101.0, 101.2, 99.8, 100.0),  # bar 0: bearish origin
            (100.0, 100.8, 99.9, 100.5),  # bar 1: fails to engulf 101.0
            (100.5, 102.0, 100.4, 101.8),  # bar 2: engulfs BOTH 0 and 1!
        ]
    )
    ok, is_3c, _ = _is_bullish_ob_at(
        df_3c["open"].to_numpy(),
        df_3c["high"].to_numpy(),
        df_3c["low"].to_numpy(),
        df_3c["close"].to_numpy(),
        idx=0,
        max_idx=2,
        cfg=cfg,
    )
    assert ok is True and is_3c is True


def test_breaker_block_body_only_and_four_rules_fallback() -> None:
    cfg = load_strategy_config()
    # Bar 2 has tall wicks (99.0..104.0) but body strictly [100.0, 101.5]
    rows = [
        (100.0, 100.5, 99.5, 100.2),
        (100.2, 100.6, 99.8, 100.1),
        (101.5, 104.0, 99.0, 100.0),  # bar 2: BB candle -> body [100.0, 101.5]
        (100.0, 105.0, 99.9, 104.8),  # bar 3: break candle
        (104.8, 105.5, 103.5, 104.0),  # bar 4: pullback touches 103.5 (inside wick, NOT body!)
        (104.0, 106.0, 103.8, 105.8),  # bar 5: continuation break confirms IDM at 103.5
    ]
    df = make_candle_df(rows)
    bb = build_breaker_block(df, 2, Direction.LONG, "15m", cfg)
    assert bb.body_low == 100.0 and bb.body_high == 101.5
    assert bb.entry_price == 101.5  # strictly body top, NOT upper wick 104.0!
    assert bb.distal_price == 99.0  # SL anchor covers full candle wick extreme (c2_04, cb_03)!

    brk = StructureBreak(BreakType.MSS, Direction.LONG, 3, df["timestamp"].iloc[3], (104.0,), 0, 99.5)
    idm = Inducement(Direction.LONG, 103.5, 4, 5, df["timestamp"].iloc[4], True, True, 1.2, 105.5)

    # Candidate A sits ABOVE inducement (wrong side -> Rule 2 disqualified!)
    poi_wrong_side = POI(
        POIType.BREAKER_BLOCK, Direction.LONG, 2, df["timestamp"].iloc[2],
        103.6, 104.0, 104.0, 103.6, 103.6, 104.0, "15m"
    )
    # Candidate B is BB [100.0, 101.5] -> unmitigated because bar 4 low=103.5 > 101.5!
    # Candidate C is deeper OB [99.0, 99.8] -> further from IDM
    poi_ob_deep = POI(
        POIType.ORDER_BLOCK, Direction.LONG, 0, df["timestamp"].iloc[0],
        99.0, 99.8, 99.8, 99.0, 99.2, 99.8, "15m"
    )

    selected, disq = apply_four_rules_poi_selection(df, [poi_wrong_side, bb, poi_ob_deep], brk, idm, cfg)
    assert selected is bb
    reasons = {p.disqualified_reason for p in disq}
    assert "above_or_at_inducement" in reasons
    assert "further_from_inducement" in reasons

    # Now simulate bar 4 dipping into BB body (low=101.2 <= 101.5) -> BB mitigated -> falls back to deeper OB!
    df_mit = df.copy()
    df_mit.loc[4, "low"] = 101.2
    idm_mit = Inducement(Direction.LONG, 101.2, 4, 5, df_mit["timestamp"].iloc[4], True, True, 1.2, 105.5)
    bb2 = build_breaker_block(df_mit, 2, Direction.LONG, "15m", cfg)
    selected2, _ = apply_four_rules_poi_selection(df_mit, [bb2, poi_ob_deep], brk, idm_mit, cfg)
    assert selected2 is poi_ob_deep


def test_news_spike_wick_excluded_from_swings() -> None:
    cfg = load_strategy_config()
    rows = [(100.0, 100.5, 99.5, 100.1)] * 12
    # Inject a huge anomalous upper news spike on bar 6 (wick = +8.0 vs ATR ~1.0, closes back inside)
    rows[6] = (100.1, 108.5, 99.8, 100.2)
    df = make_candle_df(rows)
    atr = compute_atr(df)
    swings = detect_causal_swings(df, atr, cfg)
    spike_swings = [s for s in swings if s.bar_idx == 6 and s.kind == "HIGH"]
    assert len(spike_swings) == 1
    assert spike_swings[0].is_news_spike is True


def test_bullish_mss_single_candle_idm_end_to_end(tmp_path: Path) -> None:
    cfg = load_strategy_config()
    risk = load_risk_config()
    inst = load_instruments()["XAUUSD"]
    df = make_bullish_mss_bb_fixture()

    engine = TonyIykeEngine(cfg)
    setups = engine.generate_setups(
        df, htf_df=None, symbol="XAUUSD", ltf_timeframe="15m", require_htf_bias=False, min_rr_floor=1.2
    )
    assert len(setups) >= 1
    s0 = setups[0]
    assert s0.direction == Direction.LONG
    assert s0.structure_break.break_type == BreakType.MSS
    assert s0.inducement.is_single_candle is True
    assert s0.selected_poi.poi_type == POIType.BREAKER_BLOCK

    # Run bid/ask backtest (temporarily relax min RR to 1.2 for this compact 23-bar fixture)
    risk.min_risk_reward_ratio = 1.2
    bt = run_bid_ask_backtest(df, setups, inst, risk, initial_equity=10_000.0, slippage_pips=0.0)
    assert len(bt.trades) == 1
    assert bt.trades[0].exit_reason == "TP"
    assert bt.trades[0].pnl_r > 1.0

    # Verify visual parity plotter writes a valid PNG
    out_png = tmp_path / "parity_test.png"
    saved = plot_setup_parity_chart(df, s0, bt.trades[0], out_path=out_png)
    assert saved is not None and saved.exists() and saved.stat().st_size > 10_000


def test_risk_manager_guardrails_and_rollover_blackout() -> None:
    risk = load_risk_config()
    inst = load_instruments()["XAUUSD"]
    rm = RiskManager(risk, initial_equity=10_000.0)

    # Rollover blackout blocks 22:00 UTC, allows 14:00 UTC
    assert is_in_rollover_blackout(pd.Timestamp("2025-05-05 22:00:00+00:00"), risk)[0] is True
    assert is_in_rollover_blackout(pd.Timestamp("2025-05-05 14:00:00+00:00"), risk)[0] is False

    ts_ok = pd.Timestamp("2025-05-05 14:00:00+00:00")
    dummy_poi = POI(POIType.BREAKER_BLOCK, Direction.LONG, 1, ts_ok, 3300.0, 3304.0, 3304.0, 3300.0, 3300.0, 3304.0, "15m")
    dummy_setup = TradeSetup(
        setup_id="T1",
        symbol="XAUUSD",
        timeframe="15m",
        direction=Direction.LONG,
        created_bar_idx=5,
        created_at=ts_ok,
        structure_break=StructureBreak(BreakType.MSS, Direction.LONG, 3, ts_ok, (3305.0,), 1, 3299.0),
        inducement=Inducement(Direction.LONG, 3306.0, 4, 5, ts_ok, True, True, 1.1, 3308.0),
        selected_poi=dummy_poi,
        disqualified_pois=[],
        liquidity_target=LiquidityTarget(LiquidityType.TRENDLINE, Direction.LONG, 3330.0, 1),
        bias_state=BiasState(direction=Direction.LONG),
        entry_price=3304.0,
        stop_loss=3299.0,  # 5.0 risk
        take_profit=3330.0,  # 26.0 reward -> 5.2 R:R
        planned_rr=5.2,
        atr_at_creation=2.0,
    )

    # Approved under normal spread
    dec = rm.evaluate_entry(dummy_setup, ts_ok, live_spread_price=0.25, instrument=inst, open_positions=[])
    assert dec.approved is True and dec.lot_size >= 0.01

    # Rejected if spread exceeds max_spread_to_sl_ratio (15% of 5.0 = 0.75)
    dec_wide = rm.evaluate_entry(dummy_setup, ts_ok, live_spread_price=0.90, instrument=inst, open_positions=[])
    assert dec_wide.approved is False

    # Same-symbol stacking blocked while trade #1 is NOT risk-free, ALLOWED once SL >= fill!
    pos1 = OpenPosition(dummy_setup, 6, ts_ok, 3304.0, 3299.0, 3330.0, 5.0, 0.15, 75.0, 0.75, 2.5, 0.3)
    assert rm.evaluate_entry(dummy_setup, ts_ok, 0.25, inst, [pos1]).approved is False
    pos1.stop_loss = 3304.5  # moved to breakeven+ -> risk-free!
    assert rm.evaluate_entry(dummy_setup, ts_ok, 0.25, inst, [pos1]).approved is True

    # Daily loss kill-switch halts after -3.0% loss
    rm.record_trade_pnl(-310.0, ts_ok)
    dec_halt = rm.evaluate_entry(dummy_setup, ts_ok, 0.25, inst, [])
    assert dec_halt.approved is False and dec_halt.reason == "max_daily_loss_halt"


def test_full_pipeline_backtest_and_metrics_smoke() -> None:
    cfg = load_strategy_config()
    risk = load_risk_config()
    inst = load_instruments()["XAUUSD"]

    ltf = make_synthetic_market_series(n_bars=2000, seed=42)
    htf = resample_ohlcv(ltf, "4H", base_tf="15m")

    engine = TonyIykeEngine(cfg)
    setups = engine.generate_setups(ltf, htf, symbol="XAUUSD", ltf_timeframe="15m", htf_timeframe="4H")
    bt = run_bid_ask_backtest(ltf, setups, inst, risk, initial_equity=10_000.0)
    metrics = compute_metrics(bt, initial_equity=10_000.0)

    assert metrics["total_candidates"] == len(setups)
    assert len(bt.equity_curve) == len(ltf)
