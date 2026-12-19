"""Live / Demo Event-Driven Bot Orchestrator (Phase 4).

Preserves 100% signal parity with Phase 2/3 backtesting:
- Scans strictly CLOSED broker bars (`4H`, `1D`, and configured LTFs like `1H`).
- Runs identical `TonyIykeEngine` + `extract_setup_features` + exported Colab ML bundle.
- Tracks ML-approved setups in persistent JSON (`runs/live/bot_state.json`), waiting for
  live price to SWEEP Inducement before passing through `RiskManager` and placing the
  limit/market order at the selected OB/BB.
- Journals every evaluated setup & execution decision to `runs/live/trade_journal.csv`
  and saves TradingView-style visual parity snapshots to `runs/live/snapshots/`.
"""

from __future__ import annotations

import csv
import json
import logging
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

import pandas as pd

from src.backtest.plotter import plot_setup_parity_chart
from src.config import InstrumentConfig, RiskConfig, StrategyConfig
from src.execution.alerts import TelegramNotifier
from src.execution.base import BrokerAdapter, BrokerPosition
from src.features.builder import extract_setup_features
from src.ml.evaluator import load_model_bundle, score_setup_with_bundle
from src.risk.manager import OpenPosition, RiskManager
from src.strategy.engine import TonyIykeEngine
from src.types import Direction, LiquidityType, TradeSetup

log = logging.getLogger(__name__)

JOURNAL_COLUMNS = [
    "logged_at_utc",
    "event",
    "setup_key",
    "symbol",
    "timeframe",
    "direction",
    "setup_type",
    "poi_type",
    "liquidity_type",
    "entry_price",
    "stop_loss",
    "take_profit",
    "inducement_level",
    "planned_rr",
    "ml_raw_prob",
    "ml_score",
    "ml_accepted",
    "risk_decision",
    "lot_size",
    "order_id",
    "snapshot_path",
]


@dataclass
class PendingWatchItem:
    setup_key: str
    symbol: str
    timeframe: str
    direction: str
    setup_type: str
    poi_type: str
    liquidity_type: str
    created_at: str
    entry_price: float
    stop_loss: float
    take_profit: float
    inducement_level: float
    planned_rr: float
    ml_raw_prob: float
    ml_score: float
    idm_swept: bool = False
    order_placed: bool = False
    order_id: str = ""
    snapshot_path: str = ""


class TonyIykeBotRunner:
    """Stateful live/demo execution engine enforcing hard risk limits and ML meta-filtering."""

    def __init__(
        self,
        broker: BrokerAdapter,
        strat_cfg: StrategyConfig,
        risk_cfg: RiskConfig,
        instruments: dict[str, InstrumentConfig],
        run_dir: str | Path = "runs/live",
        model_bundle_dir: Optional[str | Path] = None,
        notifier: Optional[TelegramNotifier] = None,
        save_snapshots: bool = True,
        max_watch_hours: int = 72,
    ) -> None:
        self.broker = broker
        self.strat_cfg = strat_cfg
        self.risk_cfg = risk_cfg
        self.instruments = instruments
        self.engine = TonyIykeEngine(strat_cfg)
        self.notifier = notifier or TelegramNotifier()
        self.save_snapshots = save_snapshots
        self.max_watch_hours = max_watch_hours

        self.run_dir = Path(run_dir)
        self.snapshots_dir = self.run_dir / "snapshots"
        self.state_path = self.run_dir / "bot_state.json"
        self.journal_path = self.run_dir / "trade_journal.csv"
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.snapshots_dir.mkdir(parents=True, exist_ok=True)

        # Load exported Phase 3 ML bundle if enabled
        self.ml_estimator: Any = None
        self.ml_meta: Optional[dict[str, Any]] = None
        bundle_path = Path(model_bundle_dir) if model_bundle_dir else (Path(strat_cfg.ml_model_path) if strat_cfg.ml_model_path else None)
        if strat_cfg.ml_enabled and bundle_path is not None and bundle_path.exists():
            self.ml_estimator, self.ml_meta = load_model_bundle(bundle_path)
            log.info(
                "Loaded ML bundle %s (type=%s, threshold=%.4f)",
                bundle_path,
                self.ml_meta.get("model_type"),
                self.ml_meta.get("threshold", 0.0),
            )
        elif strat_cfg.ml_enabled:
            raise FileNotFoundError(
                f"ml_filter.enabled=true in configs/strategy.yaml, but model bundle not found at {bundle_path}. "
                "Download /MyDrive/tony_iyke_bot/models/v1/ into tony-iyke-bot/models/v1/ first."
            )

        self.risk_mgr: Optional[RiskManager] = None
        self.seen_setup_keys: set[str] = set()
        self.watchlist: dict[str, PendingWatchItem] = {}
        self.last_bar_seen: dict[str, str] = {}
        self._load_state()
        self._ensure_journal_header()

    def _ensure_journal_header(self) -> None:
        if not self.journal_path.exists():
            with self.journal_path.open("w", newline="", encoding="utf-8") as fh:
                csv.writer(fh).writerow(JOURNAL_COLUMNS)

    def _append_journal(self, row: dict[str, Any]) -> None:
        with self.journal_path.open("a", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=JOURNAL_COLUMNS)
            w.writerow({col: row.get(col, "") for col in JOURNAL_COLUMNS})

    def _load_state(self) -> None:
        if not self.state_path.exists():
            return
        try:
            raw = json.loads(self.state_path.read_text(encoding="utf-8"))
            self.seen_setup_keys = set(raw.get("seen_setup_keys", []))
            self.last_bar_seen = dict(raw.get("last_bar_seen", {}))
            for k, item in raw.get("watchlist", {}).items():
                self.watchlist[k] = PendingWatchItem(**item)
            log.info("Restored state: %d watchlist items, %d seen keys", len(self.watchlist), len(self.seen_setup_keys))
        except Exception as exc:
            log.warning("Could not load %s (starting fresh): %s", self.state_path, exc)

    def _save_state(self) -> None:
        payload = {
            "seen_setup_keys": sorted(self.seen_setup_keys)[-2000:],
            "last_bar_seen": self.last_bar_seen,
            "watchlist": {k: asdict(v) for k, v in self.watchlist.items()},
        }
        self.state_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def _sync_risk_manager(self) -> None:
        acct = self.broker.get_account_info()
        if self.risk_mgr is None:
            self.risk_mgr = RiskManager(self.risk_cfg, initial_equity=acct.equity)
        else:
            self.risk_mgr.equity = acct.equity
            if acct.equity > self.risk_mgr.high_water_mark:
                self.risk_mgr.high_water_mark = acct.equity

    @staticmethod
    def _broker_positions_to_risk_positions(positions: list[BrokerPosition], risk_pct: float) -> list[OpenPosition]:
        """Adapt broker open positions into RiskManager's OpenPosition view."""
        from src.types import BiasState, BreakType, Inducement, LiquidityTarget, POI, POIType, StructureBreak

        out: list[OpenPosition] = []
        for p in positions:
            dummy_poi = POI(POIType.BREAKER_BLOCK, p.direction, 0, p.open_time, p.open_price, p.open_price, p.open_price, p.stop_loss, p.open_price, p.open_price, "1H")
            dummy_setup = TradeSetup(
                setup_id=p.position_id,
                symbol=p.symbol,
                timeframe="1H",
                direction=p.direction,
                created_bar_idx=0,
                created_at=p.open_time,
                structure_break=StructureBreak(BreakType.MSS, p.direction, 0, p.open_time, (p.open_price,), 0, p.open_price),
                inducement=Inducement(p.direction, p.open_price, 0, 0, p.open_time, True, True, 1.0, p.open_price),
                selected_poi=dummy_poi,
                disqualified_pois=[],
                liquidity_target=LiquidityTarget(LiquidityType.TRENDLINE, p.direction, p.take_profit, 0),
                bias_state=BiasState(direction=p.direction),
                entry_price=p.open_price,
                stop_loss=p.stop_loss,
                take_profit=p.take_profit,
                planned_rr=2.0,
                atr_at_creation=1.0,
            )
            out.append(
                OpenPosition(
                    setup=dummy_setup,
                    entry_bar_idx=0,
                    entry_time=p.open_time,
                    fill_price=p.open_price,
                    stop_loss=p.stop_loss,
                    take_profit=p.take_profit,
                    initial_risk_dist=max(abs(p.open_price - p.stop_loss), 1e-12),
                    lot_size=p.lot_size,
                    risk_amount=0.0,
                    risk_pct=risk_pct,
                    spread_cost_pips=0.0,
                    slippage_pips=0.0,
                    moved_to_breakeven=p.is_risk_free,
                )
            )
        return out

    def _scan_closed_bars_for_symbol(self, symbol: str, timeframe: str) -> list[PendingWatchItem]:
        """Run deterministic engine + ML filter on latest closed bars for `(symbol, timeframe)`."""
        ltf_df = self.broker.get_closed_bars(symbol, timeframe, count=350)
        if len(ltf_df) < 60:
            return []

        last_ts_str = str(ltf_df["timestamp"].iloc[-1])
        tf_key = f"{symbol}_{timeframe}"
        if self.last_bar_seen.get(tf_key) == last_ts_str:
            return []  # No new closed candle since last check
        self.last_bar_seen[tf_key] = last_ts_str

        htf_4h = self.broker.get_closed_bars(symbol, "4H", count=250)
        htf_1d = self.broker.get_closed_bars(symbol, "1D", count=150)
        use_d1 = timeframe in {"2H", "3H"}
        htf_bias_df = htf_1d if use_d1 else htf_4h
        htf_name = "1D" if use_d1 else "4H"

        setups = self.engine.generate_setups(
            ltf_df=ltf_df,
            htf_df=htf_bias_df,
            symbol=symbol,
            ltf_timeframe=timeframe,
            htf_timeframe=htf_name,
            require_htf_bias=True,
        )
        if not setups:
            return []

        # Only consider freshly confirmed setups within the last 3 closed bars (avoids acting on ancient setups)
        recent_cutoff = len(ltf_df) - 3
        fresh_setups = [s for s in setups if s.created_bar_idx >= recent_cutoff]
        if not fresh_setups:
            return []

        feat_df = extract_setup_features(ltf_df, htf_4h, htf_1d, fresh_setups)
        added: list[PendingWatchItem] = []

        for idx, s in enumerate(fresh_setups):
            setup_key = f"{symbol}_{timeframe}_{s.direction.value}_{s.created_at.isoformat()}_{s.entry_price:.5f}"
            if setup_key in self.seen_setup_keys:
                continue
            self.seen_setup_keys.add(setup_key)

            # ML Meta-Model Scoring
            if self.ml_estimator is not None and self.ml_meta is not None:
                ml_acc, ml_prob, ml_score = score_setup_with_bundle(
                    self.ml_estimator, self.ml_meta, feat_df.iloc[[idx]]
                )
            else:
                ml_acc, ml_prob, ml_score = True, 1.0, s.planned_rr

            snap_file = ""
            if ml_acc and self.save_snapshots:
                safe_ts = s.created_at.strftime("%Y%m%d_%H%M")
                out_png = self.snapshots_dir / f"{symbol}_{timeframe}_{safe_ts}_{s.direction.value}.png"
                saved = plot_setup_parity_chart(ltf_df, s, None, out_path=out_png)
                snap_file = str(saved) if saved else ""

            self._append_journal(
                {
                    "logged_at_utc": pd.Timestamp.now(tz="UTC").isoformat(),
                    "event": "SETUP_SCORED",
                    "setup_key": setup_key,
                    "symbol": symbol,
                    "timeframe": timeframe,
                    "direction": s.direction.value,
                    "setup_type": s.structure_break.break_type.value,
                    "poi_type": s.selected_poi.poi_type.value,
                    "liquidity_type": s.liquidity_target.liquidity_type.value,
                    "entry_price": round(s.entry_price, 6),
                    "stop_loss": round(s.stop_loss, 6),
                    "take_profit": round(s.take_profit, 6),
                    "inducement_level": round(s.inducement.level, 6),
                    "planned_rr": round(s.planned_rr, 2),
                    "ml_raw_prob": round(ml_prob, 4),
                    "ml_score": round(ml_score, 4),
                    "ml_accepted": ml_acc,
                    "risk_decision": "WATCHING_FOR_IDM_SWEEP" if ml_acc else "ML_REJECTED",
                    "snapshot_path": snap_file,
                }
            )

            if not ml_acc:
                continue

            item = PendingWatchItem(
                setup_key=setup_key,
                symbol=symbol,
                timeframe=timeframe,
                direction=s.direction.value,
                setup_type=s.structure_break.break_type.value,
                poi_type=s.selected_poi.poi_type.value,
                liquidity_type=s.liquidity_target.liquidity_type.value,
                created_at=s.created_at.isoformat(),
                entry_price=float(s.entry_price),
                stop_loss=float(s.stop_loss),
                take_profit=float(s.take_profit),
                inducement_level=float(s.inducement.level),
                planned_rr=float(s.planned_rr),
                ml_raw_prob=float(ml_prob),
                ml_score=float(ml_score),
                snapshot_path=snap_file,
            )
            self.watchlist[setup_key] = item
            added.append(item)
            self.notifier.send(
                f"*TonyBot Setup Approved* (`{symbol} {timeframe}`)\n"
                f"{item.direction} {item.setup_type} -> {item.poi_type}\n"
                f"Entry: `{item.entry_price:.5f}` | SL: `{item.stop_loss:.5f}` | TP: `{item.take_profit:.5f}` (1:{item.planned_rr:.1f})\n"
                f"Waiting for IDM sweep @ `{item.inducement_level:.5f}` (ML score `{item.ml_score:+.2f}`)"
            )

        return added

    def _process_watchlist_quotes(self) -> list[dict[str, Any]]:
        """Check live Bid/Ask quotes for Inducement sweeps & execute approved POI entries."""
        assert self.risk_mgr is not None
        actions: list[dict[str, Any]] = []
        open_broker_pos = self.broker.get_open_positions()
        risk_open_pos = self._broker_positions_to_risk_positions(
            open_broker_pos, self.risk_cfg.risk_per_trade_pct
        )

        to_remove: list[str] = []
        for key, item in list(self.watchlist.items()):
            inst = self.instruments[item.symbol]
            quote = self.broker.get_live_quote(item.symbol)
            now_ts = quote.timestamp
            created_ts = pd.to_datetime(item.created_at, utc=True)

            # Expire stale watch items
            if (now_ts - created_ts) > pd.Timedelta(hours=self.max_watch_hours):
                to_remove.append(key)
                self._append_journal(
                    {
                        "logged_at_utc": now_ts.isoformat(),
                        "event": "WATCH_EXPIRED",
                        "setup_key": key,
                        "symbol": item.symbol,
                        "timeframe": item.timeframe,
                        "direction": item.direction,
                        "risk_decision": "expired_max_watch_hours",
                    }
                )
                continue

            direction = Direction(item.direction)
            is_dyn_last = item.liquidity_type == LiquidityType.LAST_EXTREME.value

            # Dynamic LAST_EXTREME TP trailing before IDM sweep (matches backtester!)
            if not item.idm_swept:
                if is_dyn_last:
                    if direction == Direction.LONG and quote.bid > item.take_profit:
                        item.take_profit = quote.bid
                    elif direction == Direction.SHORT and quote.ask < item.take_profit:
                        item.take_profit = quote.ask
                else:
                    if (direction == Direction.LONG and quote.bid >= item.take_profit) or (
                        direction == Direction.SHORT and quote.ask <= item.take_profit
                    ):
                        to_remove.append(key)
                        self._append_journal(
                            {
                                "logged_at_utc": now_ts.isoformat(),
                                "event": "WATCH_EXPIRED",
                                "setup_key": key,
                                "symbol": item.symbol,
                                "timeframe": item.timeframe,
                                "direction": item.direction,
                                "risk_decision": "tp_hit_before_entry",
                            }
                        )
                        continue

                # Detect Inducement sweep
                if (direction == Direction.LONG and quote.bid <= item.inducement_level) or (
                    direction == Direction.SHORT and quote.bid >= item.inducement_level
                ):
                    item.idm_swept = True
                    log.info("IDM SWEPT on %s %s @ %.5f", item.symbol, item.timeframe, quote.bid)

            if not item.idm_swept or item.order_placed:
                continue

            # Check if live price tapped POI (or is ready for limit order placement)
            tapped_now = (direction == Direction.LONG and quote.ask <= item.entry_price) or (
                direction == Direction.SHORT and quote.bid >= item.entry_price
            )
            if not tapped_now:
                continue

            # Reconstruct minimal TradeSetup for deterministic RiskManager evaluation
            from src.types import BiasState, BreakType, Inducement, LiquidityTarget, POI, POIType, StructureBreak

            eval_setup = TradeSetup(
                setup_id=key,
                symbol=item.symbol,
                timeframe=item.timeframe,
                direction=direction,
                created_bar_idx=0,
                created_at=created_ts,
                structure_break=StructureBreak(BreakType(item.setup_type), direction, 0, created_ts, (item.entry_price,), 0, item.entry_price),
                inducement=Inducement(direction, item.inducement_level, 0, 0, created_ts, True, True, 1.0, item.inducement_level),
                selected_poi=POI(POIType(item.poi_type), direction, 0, created_ts, item.entry_price, item.entry_price, item.entry_price, item.stop_loss, item.entry_price, item.entry_price, item.timeframe),
                disqualified_pois=[],
                liquidity_target=LiquidityTarget(LiquidityType(item.liquidity_type), direction, item.take_profit, 0),
                bias_state=BiasState(direction=direction),
                entry_price=item.entry_price,
                stop_loss=item.stop_loss,
                take_profit=item.take_profit,
                planned_rr=item.planned_rr,
                atr_at_creation=1.0,
            )

            decision = self.risk_mgr.evaluate_entry(
                eval_setup, now_ts, quote.spread, inst, risk_open_pos
            )
            if not decision.approved:
                to_remove.append(key)
                self._append_journal(
                    {
                        "logged_at_utc": now_ts.isoformat(),
                        "event": "RISK_REJECTED",
                        "setup_key": key,
                        "symbol": item.symbol,
                        "timeframe": item.timeframe,
                        "direction": item.direction,
                        "entry_price": item.entry_price,
                        "stop_loss": item.stop_loss,
                        "take_profit": item.take_profit,
                        "ml_raw_prob": round(item.ml_raw_prob, 4),
                        "ml_score": round(item.ml_score, 4),
                        "ml_accepted": True,
                        "risk_decision": decision.reason,
                    }
                )
                continue

            res = self.broker.place_market_order(
                symbol=item.symbol,
                direction=direction,
                lot_size=decision.lot_size,
                stop_loss=item.stop_loss,
                take_profit=item.take_profit,
                comment=f"TB_{item.timeframe}_{item.poi_type}",
            )
            item.order_placed = res.success
            item.order_id = res.order_id
            to_remove.append(key)

            event_name = "ORDER_FILLED" if res.success else "ORDER_FAILED"
            self._append_journal(
                {
                    "logged_at_utc": now_ts.isoformat(),
                    "event": event_name,
                    "setup_key": key,
                    "symbol": item.symbol,
                    "timeframe": item.timeframe,
                    "direction": item.direction,
                    "setup_type": item.setup_type,
                    "poi_type": item.poi_type,
                    "liquidity_type": item.liquidity_type,
                    "entry_price": res.fill_price or item.entry_price,
                    "stop_loss": item.stop_loss,
                    "take_profit": item.take_profit,
                    "inducement_level": item.inducement_level,
                    "planned_rr": round(item.planned_rr, 2),
                    "ml_raw_prob": round(item.ml_raw_prob, 4),
                    "ml_score": round(item.ml_score, 4),
                    "ml_accepted": True,
                    "risk_decision": "approved" if res.success else res.message,
                    "lot_size": decision.lot_size,
                    "order_id": res.order_id,
                    "snapshot_path": item.snapshot_path,
                }
            )
            actions.append({"event": event_name, "symbol": item.symbol, "order_id": res.order_id, "lot_size": decision.lot_size})
            if res.success:
                self.notifier.send(
                    f"*TonyBot Order Filled* (`{item.symbol} {item.timeframe}`)\n"
                    f"{item.direction} `{decision.lot_size}` lots @ `{res.fill_price or item.entry_price:.5f}`\n"
                    f"SL: `{item.stop_loss:.5f}` | TP: `{item.take_profit:.5f}` | ID: `{res.order_id}`"
                )

        for k in to_remove:
            self.watchlist.pop(k, None)

        return actions

    def _manage_open_positions_breakeven(self) -> list[dict[str, Any]]:
        """Move stop-loss to entry + lock_in_r once an open trade hits trigger_r_multiple."""
        be_cfg = self.risk_cfg.breakeven
        if not be_cfg.enabled:
            return []

        actions: list[dict[str, Any]] = []
        quotes_cache: dict[str, Any] = {}
        for pos in self.broker.get_open_positions():
            if pos.stop_loss <= 0.0 or pos.is_risk_free:
                continue
            inst = self.instruments.get(pos.symbol)
            if inst is None:
                continue

            risk_dist = abs(pos.open_price - pos.stop_loss)
            if risk_dist <= 1e-12:
                continue

            quote = quotes_cache.get(pos.symbol)
            if quote is None:
                quote = self.broker.get_live_quote(pos.symbol)
                quotes_cache[pos.symbol] = quote

            if pos.direction == Direction.LONG:
                favorable = quote.bid - pos.open_price
                raw_sl = pos.open_price + be_cfg.lock_in_r * risk_dist
                valid_side = raw_sl < quote.bid
            else:
                favorable = pos.open_price - quote.ask
                raw_sl = pos.open_price - be_cfg.lock_in_r * risk_dist
                valid_side = raw_sl > quote.ask

            if favorable < be_cfg.trigger_r_multiple * risk_dist or not valid_side:
                continue

            tick = max(inst.tick_size, 1e-8)
            new_sl = round(round(raw_sl / tick) * tick, 6)
            if self.broker.modify_position_sl(pos.position_id, new_sl):
                log.info(
                    "BREAKEVEN MOVED on %s (%s) | SL %.5f -> %.5f (trigger >= %.1fR)",
                    pos.symbol,
                    pos.position_id,
                    pos.stop_loss,
                    new_sl,
                    be_cfg.trigger_r_multiple,
                )
                self._append_journal(
                    {
                        "logged_at_utc": quote.timestamp.isoformat(),
                        "event": "BREAKEVEN_MOVED",
                        "setup_key": pos.position_id,
                        "symbol": pos.symbol,
                        "direction": pos.direction.value,
                        "entry_price": round(pos.open_price, 6),
                        "stop_loss": new_sl,
                        "take_profit": round(pos.take_profit, 6),
                        "risk_decision": f"be_trigger_{be_cfg.trigger_r_multiple:.1f}R_lock_{be_cfg.lock_in_r:.2f}R",
                        "lot_size": pos.lot_size,
                        "order_id": pos.position_id,
                    }
                )
                actions.append(
                    {
                        "event": "BREAKEVEN_MOVED",
                        "symbol": pos.symbol,
                        "order_id": pos.position_id,
                        "new_sl": new_sl,
                    }
                )
                self.notifier.send(
                    f"*TonyBot Breakeven Locked* (`{pos.symbol}`)\n"
                    f"{pos.direction.value} position `{pos.position_id}` reached `+{be_cfg.trigger_r_multiple:.1f}R`\n"
                    f"SL moved to `{new_sl:.5f}` (`+{be_cfg.lock_in_r:.1f}R` locked)"
                )
        return actions

    def step_once(self) -> dict[str, Any]:
        """Run one full scan + breakeven + live-quote watchlist cycle and persist state."""
        self._sync_risk_manager()
        enabled_symbols = [sym for sym, cfg in self.instruments.items() if cfg.enabled]
        new_watch: list[PendingWatchItem] = []
        for sym in enabled_symbols:
            for tf in self.strat_cfg.ltf_execution:
                new_watch.extend(self._scan_closed_bars_for_symbol(sym, tf))

        be_actions = self._manage_open_positions_breakeven()
        exec_actions = be_actions + self._process_watchlist_quotes()
        self._save_state()
        return {
            "new_watchlist_items": len(new_watch),
            "active_watchlist": len(self.watchlist),
            "execution_actions": exec_actions,
            "equity": self.risk_mgr.equity if self.risk_mgr else 0.0,
            "drawdown_pct": self.risk_mgr.current_drawdown_pct if self.risk_mgr else 0.0,
        }

    def run_forever(self, poll_seconds: int = 30) -> None:
        """Continuous 24/5 trading loop with graceful Ctrl+C shutdown."""
        log.info(
            "Starting TonyIykeBotRunner | Symbols=%s | Timeframes=%s | Poll=%ds",
            [s for s, c in self.instruments.items() if c.enabled],
            self.strat_cfg.ltf_execution,
            poll_seconds,
        )
        self.broker.connect()
        acct = self.broker.get_account_info()
        log.info(
            "Connected to %s (%s) | Equity=%.2f %s | Demo=%s",
            acct.server,
            acct.login,
            acct.equity,
            acct.currency,
            acct.is_demo,
        )
        try:
            while True:
                try:
                    summary = self.step_once()
                    log.info(
                        "Cycle OK | Equity=%.2f | DD=%.2f%% | Watchlist=%d | Actions=%d",
                        summary["equity"],
                        summary["drawdown_pct"],
                        summary["active_watchlist"],
                        len(summary["execution_actions"]),
                    )
                except Exception as exc:
                    log.exception("Cycle error (will retry next poll): %s", exc)
                time.sleep(poll_seconds)
        except KeyboardInterrupt:
            log.info("Shutting down cleanly on KeyboardInterrupt...")
        finally:
            self._save_state()
            self.broker.disconnect()
