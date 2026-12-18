"""OS-agnostic BrokerAdapter interface shared by Paper, Native MT5 (Windows VPS), and MetaApi (macOS/Linux)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional

import pandas as pd

from src.types import Direction


@dataclass
class AccountSnapshot:
    balance: float
    equity: float
    free_margin: float
    currency: str = "USD"
    is_demo: bool = True
    server: str = ""
    login: str = ""


@dataclass
class LiveQuote:
    symbol: str
    bid: float
    ask: float
    timestamp: pd.Timestamp

    @property
    def spread(self) -> float:
        return max(0.0, self.ask - self.bid)


@dataclass
class BrokerPosition:
    position_id: str
    symbol: str
    direction: Direction
    lot_size: float
    open_price: float
    stop_loss: float
    take_profit: float
    open_time: pd.Timestamp
    comment: str = ""
    profit: float = 0.0

    @property
    def is_risk_free(self) -> bool:
        if self.direction == Direction.LONG:
            return self.stop_loss >= self.open_price
        return self.stop_loss <= self.open_price


@dataclass
class BrokerOrderResult:
    success: bool
    order_id: str = ""
    message: str = ""
    fill_price: Optional[float] = None


class BrokerAdapter(ABC):
    """Abstract execution interface decoupling the Tony Iyke engine from any specific broker API."""

    @abstractmethod
    def connect(self) -> None:
        """Establish connection and validate account access."""

    @abstractmethod
    def disconnect(self) -> None:
        """Close broker connection cleanly."""

    @abstractmethod
    def get_account_info(self) -> AccountSnapshot:
        """Return current equity, balance, currency, and whether the account is Demo."""

    @abstractmethod
    def get_closed_bars(self, symbol: str, timeframe: str, count: int = 300) -> pd.DataFrame:
        """Return canonical UTC bar-CLOSE OHLCV + spread DataFrame excluding the forming live bar."""

    @abstractmethod
    def get_live_quote(self, symbol: str) -> LiveQuote:
        """Return latest Bid/Ask quote for `symbol`."""

    @abstractmethod
    def get_open_positions(self, symbol: Optional[str] = None) -> list[BrokerPosition]:
        """Return currently open positions (optionally filtered by symbol)."""

    @abstractmethod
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
        """Place a BUY LIMIT or SELL LIMIT order with attached SL and TP."""

    @abstractmethod
    def place_market_order(
        self,
        symbol: str,
        direction: Direction,
        lot_size: float,
        stop_loss: float,
        take_profit: float,
        comment: str = "",
    ) -> BrokerOrderResult:
        """Place a market BUY or SELL order with attached SL and TP."""

    @abstractmethod
    def modify_position_sl(self, position_id: str, new_sl: float) -> bool:
        """Update stop loss on an open position (e.g., move to breakeven)."""

    @abstractmethod
    def cancel_order(self, order_id: str) -> bool:
        """Cancel a pending limit order."""
