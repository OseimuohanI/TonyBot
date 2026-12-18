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


def test_metaapi_requires_credentials_and_demo_safety(monkeypatch: pytest.MonkeyPatch) -> None:
    instruments = load_instruments()
    monkeypatch.delenv("METAAPI_TOKEN", raising=False)
    monkeypatch.delenv("METAAPI_ACCOUNT_ID", raising=False)
    adapter = MetaApiAdapter(instruments, allow_live_account=False)
    with pytest.raises(RuntimeError, match="Missing METAAPI_TOKEN"):
        adapter.connect()
