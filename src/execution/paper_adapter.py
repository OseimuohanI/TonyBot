"""Zero-credentials local Paper / Replay BrokerAdapter for safe macOS dry-run testing."""

from __future__ import annotations

from typing import Optional

import pandas as pd

from src.data.resampler import resample_ohlcv
from src.execution.base import (
    AccountSnapshot,
    BrokerAdapter,
    BrokerOrderResult,
    BrokerPosition,
    LiveQuote,
)
from src.types import Direction


class PaperBrokerAdapter(BrokerAdapter):
    """In-memory paper broker driven by canonical M15 DataFrames for zero-risk dry-runs & tests."""

    def __init__(
        self,
        m15_by_symbol: dict[str, pd.DataFrame],
        initial_balance: float = 10_000.0,
    ) -> None:
        self._m15 = {k: v.reset_index(drop=True) for k, v in m15_by_symbol.items()}
        self._cursor: dict[str, int] = {k: len(v) - 1 for k, v in self._m15.items()}
        self.balance = float(initial_balance)
        self.equity = float(initial_balance)
        self.connected = False
        self._positions: list[BrokerPosition] = []
        self._pending_orders: dict[str, dict] = {}
        self._order_seq = 0

    def set_cursor(self, symbol: str, bar_idx: int) -> None:
        """Advance paper clock to a specific M15 bar index (for step-by-step replay tests)."""
        self._cursor[symbol] = max(0, min(bar_idx, len(self._m15[symbol]) - 1))

    def connect(self) -> None:
        self.connected = True

    def disconnect(self) -> None:
        self.connected = False

    def get_account_info(self) -> AccountSnapshot:
        return AccountSnapshot(
            balance=self.balance,
            equity=self.equity,
            free_margin=self.equity,
            currency="USD",
            is_demo=True,
            server="PAPER-LOCAL",
            login="paper_001",
        )

    def get_closed_bars(self, symbol: str, timeframe: str, count: int = 300) -> pd.DataFrame:
        cur = self._cursor[symbol]
        sliced = self._m15[symbol].iloc[: cur + 1]
        df = resample_ohlcv(sliced, timeframe, base_tf="15m")
        return df.tail(count).reset_index(drop=True)

    def get_live_quote(self, symbol: str) -> LiveQuote:
        cur = self._cursor[symbol]
        row = self._m15[symbol].iloc[cur]
        bid = float(row["close"])
        spr = max(float(row["spread"]), 0.0)
        return LiveQuote(symbol=symbol, bid=bid, ask=bid + spr, timestamp=row["timestamp"])

    def get_open_positions(self, symbol: Optional[str] = None) -> list[BrokerPosition]:
        if symbol is None:
            return list(self._positions)
        return [p for p in self._positions if p.symbol == symbol]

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
        self._order_seq += 1
        oid = f"PAPER_LMT_{self._order_seq:05d}"
        self._pending_orders[oid] = {
            "order_id": oid,
            "symbol": symbol,
            "direction": direction,
            "lot_size": lot_size,
            "entry_price": entry_price,
            "stop_loss": stop_loss,
            "take_profit": take_profit,
            "comment": comment,
        }
        return BrokerOrderResult(success=True, order_id=oid, message="paper_limit_accepted")

    def place_market_order(
        self,
        symbol: str,
        direction: Direction,
        lot_size: float,
        stop_loss: float,
        take_profit: float,
        comment: str = "",
    ) -> BrokerOrderResult:
        self._order_seq += 1
        pid = f"PAPER_POS_{self._order_seq:05d}"
        q = self.get_live_quote(symbol)
        fill = q.ask if direction == Direction.LONG else q.bid
        self._positions.append(
            BrokerPosition(
                position_id=pid,
                symbol=symbol,
                direction=direction,
                lot_size=lot_size,
                open_price=fill,
                stop_loss=stop_loss,
                take_profit=take_profit,
                open_time=q.timestamp,
                comment=comment,
            )
        )
        return BrokerOrderResult(success=True, order_id=pid, message="paper_market_filled", fill_price=fill)

    def modify_position_sl(self, position_id: str, new_sl: float) -> bool:
        for p in self._positions:
            if p.position_id == position_id:
                p.stop_loss = float(new_sl)
                return True
        return False

    def cancel_order(self, order_id: str) -> bool:
        return self._pending_orders.pop(order_id, None) is not None
