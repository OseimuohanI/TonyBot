"""Phase 4 Verification Suite: PaperAdapter, Live Runner, State Persistence, Journal & Safety Gates."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.config import load_instruments, load_risk_config, load_strategy_config
from src.data.synthetic import make_synthetic_market_series
from src.execution.metaapi_adapter import MetaApiAdapter
from src.execution.paper_adapter import PaperBrokerAdapter
from src.execution.runner import PendingWatchItem, TonyIykeBotRunner
from src.types import Direction


def test_paper_broker_and_runner_state_persistence(tmp_path: Path) -> None:
    instruments = load_instruments()
    risk_cfg = load_risk_config()
    strat_cfg = load_strategy_config()
    strat_cfg.ml_enabled = False  # Test deterministic runner independently of local model presence

    m15 = {
        "XAUUSD": make_synthetic_market_series(n_bars=2500, seed=42),
        "GBPJPY": make_synthetic_market_series(n_bars=2500, seed=43, start_price=195.0, spread=0.02),
        "GBPUSD": make_synthetic_market_series(n_bars=2500, seed=44, start_price=1.28, spread=0.00012),
        "EURUSD": make_synthetic_market_series(n_bars=2500, seed=45, start_price=1.09, spread=0.00008),
    }
    broker = PaperBrokerAdapter(m15, initial_balance=10_000.0)
    broker.connect()

    run_dir = tmp_path / "live_run"
    runner = TonyIykeBotRunner(
        broker=broker,
        strat_cfg=strat_cfg,
        risk_cfg=risk_cfg,
        instruments=instruments,
        run_dir=run_dir,
        save_snapshots=False,
    )

    # Inject a watchlist item waiting for Inducement sweep -> verify sweep + POI tap fills cleanly!
    q = broker.get_live_quote("XAUUSD")
    item = PendingWatchItem(
        setup_key="TEST_WATCH_001",
        symbol="XAUUSD",
        timeframe="1H",
        direction="LONG",
        setup_type="DOUBLE_BOS",
        poi_type="BB",
        liquidity_type="trendline_liquidity",
        created_at=(q.timestamp - pd.Timedelta(hours=1)).isoformat(),
        entry_price=q.ask + 0.50,          # Ask is already <= entry -> immediate POI tap once IDM swept
        stop_loss=q.ask - 10.0,            # 10.50 SL (spread 0.25 -> 2.4% spread/SL, passes risk!)
        take_profit=q.ask + 45.0,          # > 4R reward
        inducement_level=q.bid + 2.0,      # Bid is already <= IDM -> sweeps IDM!
        planned_rr=4.2,
        ml_raw_prob=0.31,
        ml_score=0.72,
    )
    runner.watchlist[item.setup_key] = item
    runner._save_state()

    # Reload runner from disk to prove state persistence across restarts!
    runner2 = TonyIykeBotRunner(
        broker=broker,
        strat_cfg=strat_cfg,
        risk_cfg=risk_cfg,
        instruments=instruments,
        run_dir=run_dir,
        save_snapshots=False,
    )
    assert "TEST_WATCH_001" in runner2.watchlist

    # Ensure timestamp is outside rollover blackout (force midday UTC bar)
    midday_idx = int(
        m15["XAUUSD"].index[m15["XAUUSD"]["timestamp"].dt.hour == 14][-1]
    )
    broker.set_cursor("XAUUSD", midday_idx)
    q2 = broker.get_live_quote("XAUUSD")
    runner2.watchlist["TEST_WATCH_001"].created_at = (q2.timestamp - pd.Timedelta(hours=1)).isoformat()
    runner2.watchlist["TEST_WATCH_001"].entry_price = q2.ask + 0.50
    runner2.watchlist["TEST_WATCH_001"].stop_loss = q2.ask - 10.0
    runner2.watchlist["TEST_WATCH_001"].take_profit = q2.ask + 45.0
    runner2.watchlist["TEST_WATCH_001"].inducement_level = q2.bid + 2.0

    summary = runner2.step_once()
    assert len(summary["execution_actions"]) == 1
    assert summary["execution_actions"][0]["event"] == "ORDER_FILLED"
    assert len(broker.get_open_positions("XAUUSD")) == 1
    assert (run_dir / "trade_journal.csv").exists()
    assert (run_dir / "bot_state.json").exists()
    broker.disconnect()


def test_live_breakeven_triggers_at_2r_and_locks_profit(tmp_path: Path) -> None:
    instruments = load_instruments()
    risk_cfg = load_risk_config()
    strat_cfg = load_strategy_config()
    strat_cfg.ml_enabled = False
    assert risk_cfg.breakeven.enabled is True
    assert risk_cfg.breakeven.trigger_r_multiple == 2.0

    # Construct deterministic EURUSD & GBPUSD series where final bar reaches +1.8R then +2.2R
    eu = make_synthetic_market_series(n_bars=300, seed=71, start_price=1.1000, spread=0.00008)
    gu = make_synthetic_market_series(n_bars=300, seed=72, start_price=1.2800, spread=0.00012)
    xa = make_synthetic_market_series(n_bars=300, seed=73, start_price=2400.0, spread=0.25)
    gj = make_synthetic_market_series(n_bars=300, seed=74, start_price=195.0, spread=0.02)

    # Bar -2: EURUSD close = 1.1018 (+1.8R above 1.1000 with 0.0010 SL); Bar -1: close = 1.1022 (+2.2R)
    eu.loc[eu.index[-2], "close"] = 1.10180
    eu.loc[eu.index[-1], "close"] = 1.10220
    # Bar -2: GBPUSD close = 1.2782 (+1.7R below 1.2800 after 0.00012 spread); Bar -1: close = 1.2775 (+2.38R)
    gu.loc[gu.index[-2], "close"] = 1.27820
    gu.loc[gu.index[-1], "close"] = 1.27750

    broker = PaperBrokerAdapter({"XAUUSD": xa, "GBPJPY": gj, "GBPUSD": gu, "EURUSD": eu})
    broker.connect()
    broker.set_cursor("EURUSD", len(eu) - 2)
    broker.set_cursor("GBPUSD", len(gu) - 2)

    # Open 1 LONG on EURUSD (open=1.1000, SL=1.0990 -> risk_dist=0.0010) and 1 SHORT on GBPUSD (open=1.2800, SL=1.2810)
    from src.execution.base import BrokerPosition

    broker._positions.append(
        BrokerPosition(
            position_id="POS_LONG_EU",
            symbol="EURUSD",
            direction=Direction.LONG,
            lot_size=0.5,
            open_price=1.10000,
            stop_loss=1.09900,
            take_profit=1.10500,
            open_time=eu["timestamp"].iloc[-5],
        )
    )
    broker._positions.append(
        BrokerPosition(
            position_id="POS_SHORT_GU",
            symbol="GBPUSD",
            direction=Direction.SHORT,
            lot_size=0.5,
            open_price=1.28000,
            stop_loss=1.28100,
            take_profit=1.27500,
            open_time=gu["timestamp"].iloc[-5],
        )
    )

    runner = TonyIykeBotRunner(
        broker=broker,
        strat_cfg=strat_cfg,
        risk_cfg=risk_cfg,
        instruments=instruments,
        run_dir=tmp_path / "be_run",
        save_snapshots=False,
    )

    # At +1.8R / +1.7R -> neither position should move to breakeven yet
    be_early = runner._manage_open_positions_breakeven()
    assert be_early == []
    assert not broker.get_open_positions("EURUSD")[0].is_risk_free
    assert not broker.get_open_positions("GBPUSD")[0].is_risk_free

    # Advance to +2.2R / +2.38R -> both positions lock +0.1R
    broker.set_cursor("EURUSD", len(eu) - 1)
    broker.set_cursor("GBPUSD", len(gu) - 1)
    be_hit = runner._manage_open_positions_breakeven()
    assert len(be_hit) == 2
    eu_pos = broker.get_open_positions("EURUSD")[0]
    gu_pos = broker.get_open_positions("GBPUSD")[0]
    assert eu_pos.is_risk_free and abs(eu_pos.stop_loss - 1.10010) < 1e-6
    assert gu_pos.is_risk_free and abs(gu_pos.stop_loss - 1.27990) < 1e-6

    # Second call should be a no-op since both are already risk-free
    assert runner._manage_open_positions_breakeven() == []
    broker.disconnect()


def test_metaapi_requires_credentials_and_demo_safety(monkeypatch: pytest.MonkeyPatch) -> None:
    instruments = load_instruments()
    monkeypatch.delenv("METAAPI_TOKEN", raising=False)
    monkeypatch.delenv("METAAPI_ACCOUNT_ID", raising=False)
    adapter = MetaApiAdapter(instruments, allow_live_account=False)
    with pytest.raises(RuntimeError, match="Missing METAAPI_TOKEN"):
        adapter.connect()
