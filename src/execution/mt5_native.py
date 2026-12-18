"""Native MetaTrader 5 Python adapter (for Windows VPS running the MT5 desktop terminal).

Credentials are read strictly from environment variables (local `.env`, NEVER committed):
  MT5_LOGIN, MT5_PASSWORD, MT5_SERVER, MT5_TERMINAL_PATH (optional).
"""

from __future__ import annotations

import os
from typing import Optional

import pandas as pd

from src.config import InstrumentConfig
from src.data.loader import normalize_ohlcv
from src.data.resampler import TIMEFRAME_TO_PANDAS
from src.execution.base import (
    AccountSnapshot,
    BrokerAdapter,
    BrokerOrderResult,
    BrokerPosition,
    LiveQuote,
)
from src.types import Direction


class MT5NativeAdapter(BrokerAdapter):
    """Official MetaTrader5 IPC adapter (Windows / Windows VPS only)."""

    def __init__(
        self,
        instruments: dict[str, InstrumentConfig],
        magic_number: int = 20250727,
        allow_live_account: bool = False,
    ) -> None:
        self.instruments = instruments
        self.magic_number = magic_number
        self.allow_live_account = allow_live_account
        self._mt5 = None

    def _broker_sym(self, symbol: str) -> str:
        return self.instruments[symbol].broker_symbol if symbol in self.instruments else symbol

    def connect(self) -> None:
        try:
            import MetaTrader5 as mt5  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "MetaTrader5 package is Windows-only. On macOS/Linux, set EXECUTION_ADAPTER=metaapi "
                "(or EXECUTION_ADAPTER=paper for dry-run), or deploy on a Windows VPS."
            ) from exc

        login = int(os.environ["MT5_LOGIN"])
        password = os.environ["MT5_PASSWORD"]
        server = os.environ["MT5_SERVER"]
        term_path = os.environ.get("MT5_TERMINAL_PATH", "").strip()

        ok = mt5.initialize(path=term_path, login=login, password=password, server=server) if term_path else mt5.initialize(login=login, password=password, server=server)
        if not ok:
            raise RuntimeError(f"MT5 initialize failed: {mt5.last_error()}")

        info = mt5.account_info()
        if info is None:
            mt5.shutdown()
            raise RuntimeError(f"MT5 account_info() failed: {mt5.last_error()}")

        is_demo = info.trade_mode == mt5.ACCOUNT_TRADE_MODE_DEMO
        if not is_demo and not self.allow_live_account:
            mt5.shutdown()
            raise RuntimeError(
                "SAFETY HALT: Connected MT5 account is NOT a Demo account! "
                "Complete the 2-week Demo forward-test gate before enabling live trading."
            )

        for sym, cfg in self.instruments.items():
            if cfg.enabled:
                mt5.symbol_select(cfg.broker_symbol, True)

        self._mt5 = mt5

    def disconnect(self) -> None:
        if self._mt5 is not None:
            self._mt5.shutdown()
            self._mt5 = None

    def get_account_info(self) -> AccountSnapshot:
        assert self._mt5 is not None, "Call connect() first."
        info = self._mt5.account_info()
        return AccountSnapshot(
            balance=float(info.balance),
            equity=float(info.equity),
            free_margin=float(info.margin_free),
            currency=str(info.currency),
            is_demo=bool(info.trade_mode == self._mt5.ACCOUNT_TRADE_MODE_DEMO),
            server=str(info.server),
            login=str(info.login),
        )

    def get_closed_bars(self, symbol: str, timeframe: str, count: int = 300) -> pd.DataFrame:
        assert self._mt5 is not None, "Call connect() first."
        mt5 = self._mt5
        tf_map = {
            "15m": mt5.TIMEFRAME_M15,
            "30m": mt5.TIMEFRAME_M30,
            "1H": mt5.TIMEFRAME_H1,
            "2H": mt5.TIMEFRAME_H2,
            "4H": mt5.TIMEFRAME_H4,
            "1D": mt5.TIMEFRAME_D1,
        }
        if timeframe == "45m":
            # Resample cleanly from closed 15m bars for 45m
            from src.data.resampler import resample_ohlcv

            m15 = self.get_closed_bars(symbol, "15m", count=count * 3 + 12)
            return resample_ohlcv(m15, "45m", base_tf="15m").tail(count).reset_index(drop=True)

        bsym = self._broker_sym(symbol)
        # start_pos=1 skips bar 0 (currently forming live candle) -> strictly CLOSED bars only!
        rates = mt5.copy_rates_from_pos(bsym, tf_map[timeframe], 1, count)
        if rates is None or len(rates) == 0:
            raise RuntimeError(f"MT5 copy_rates_from_pos failed for {bsym} {timeframe}: {mt5.last_error()}")

        df = pd.DataFrame(rates)
        df["timestamp"] = pd.to_datetime(df["time"], unit="s", utc=True)
        df = df.rename(columns={"tick_volume": "volume"})
        inst = self.instruments.get(symbol)
        return normalize_ohlcv(
            df[["timestamp", "open", "high", "low", "close", "volume", "spread"]],
            instrument=inst,
            bar_duration=TIMEFRAME_TO_PANDAS[timeframe],
            timestamps_are_bar_open=True,
        )

    def get_live_quote(self, symbol: str) -> LiveQuote:
        assert self._mt5 is not None, "Call connect() first."
        tick = self._mt5.symbol_info_tick(self._broker_sym(symbol))
        if tick is None:
            raise RuntimeError(f"MT5 tick unavailable for {symbol}")
        return LiveQuote(
            symbol=symbol,
            bid=float(tick.bid),
            ask=float(tick.ask),
            timestamp=pd.to_datetime(tick.time, unit="s", utc=True),
        )

    def get_open_positions(self, symbol: Optional[str] = None) -> list[BrokerPosition]:
        assert self._mt5 is not None, "Call connect() first."
        raw = (
            self._mt5.positions_get(symbol=self._broker_sym(symbol))
            if symbol is not None
            else self._mt5.positions_get()
        )
        if not raw:
            return []
        inv_map = {cfg.broker_symbol: sym for sym, cfg in self.instruments.items()}
        out: list[BrokerPosition] = []
        for p in raw:
            if p.magic != self.magic_number:
                continue
            out.append(
                BrokerPosition(
                    position_id=str(p.ticket),
                    symbol=inv_map.get(p.symbol, p.symbol),
                    direction=Direction.LONG if p.type == 0 else Direction.SHORT,
                    lot_size=float(p.volume),
                    open_price=float(p.price_open),
                    stop_loss=float(p.sl),
                    take_profit=float(p.tp),
                    open_time=pd.to_datetime(p.time, unit="s", utc=True),
                    comment=str(p.comment),
                    profit=float(p.profit),
                )
            )
        return out

    def place_limit_order(
        self,
        symbol: str,
        direction: Direction,
        lot_size: float,
        entry_price: float,
        stop_loss: float,
        take_profit: float,
        comment: str = "",
    ) -> BrokerOrderResult:
        assert self._mt5 is not None, "Call connect() first."
        mt5 = self._mt5
        bsym = self._broker_sym(symbol)
        req = {
            "action": mt5.TRADE_ACTION_PENDING,
            "symbol": bsym,
            "volume": float(lot_size),
            "type": mt5.ORDER_TYPE_BUY_LIMIT if direction == Direction.LONG else mt5.ORDER_TYPE_SELL_LIMIT,
            "price": float(entry_price),
            "sl": float(stop_loss),
            "tp": float(take_profit),
            "magic": self.magic_number,
            "comment": comment[:31],
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_RETURN,
        }
        res = mt5.order_send(req)
        if res is None or res.retcode != mt5.TRADE_RETCODE_DONE:
            return BrokerOrderResult(False, message=f"mt5_limit_failed: {getattr(res, 'comment', mt5.last_error())}")
        return BrokerOrderResult(True, order_id=str(res.order), message="mt5_limit_placed")

    def place_market_order(
        self,
        symbol: str,
        direction: Direction,
        lot_size: float,
        stop_loss: float,
        take_profit: float,
        comment: str = "",
    ) -> BrokerOrderResult:
        assert self._mt5 is not None, "Call connect() first."
        mt5 = self._mt5
        bsym = self._broker_sym(symbol)
        q = self.get_live_quote(symbol)
        px = q.ask if direction == Direction.LONG else q.bid
        req = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": bsym,
            "volume": float(lot_size),
            "type": mt5.ORDER_TYPE_BUY if direction == Direction.LONG else mt5.ORDER_TYPE_SELL,
            "price": float(px),
            "sl": float(stop_loss),
            "tp": float(take_profit),
            "deviation": 20,
            "magic": self.magic_number,
            "comment": comment[:31],
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_IOC,
        }
        res = mt5.order_send(req)
        if res is None or res.retcode != mt5.TRADE_RETCODE_DONE:
            return BrokerOrderResult(False, message=f"mt5_market_failed: {getattr(res, 'comment', mt5.last_error())}")
        return BrokerOrderResult(True, order_id=str(res.order), message="mt5_market_filled", fill_price=float(res.price))

    def modify_position_sl(self, position_id: str, new_sl: float) -> bool:
        assert self._mt5 is not None, "Call connect() first."
        mt5 = self._mt5
        raw = mt5.positions_get(ticket=int(position_id))
        if not raw:
            return False
        p = raw[0]
        req = {
            "action": mt5.TRADE_ACTION_SLTP,
            "position": int(position_id),
            "symbol": p.symbol,
            "sl": float(new_sl),
            "tp": float(p.tp),
        }
        res = mt5.order_send(req)
        return bool(res is not None and res.retcode == mt5.TRADE_RETCODE_DONE)

    def cancel_order(self, order_id: str) -> bool:
        assert self._mt5 is not None, "Call connect() first."
        mt5 = self._mt5
        res = mt5.order_send({"action": mt5.TRADE_ACTION_REMOVE, "order": int(order_id)})
        return bool(res is not None and res.retcode == mt5.TRADE_RETCODE_DONE)
