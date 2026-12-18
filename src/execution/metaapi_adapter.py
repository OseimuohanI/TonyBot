"""MetaApi REST Cloud Bridge Adapter — runs directly from macOS / Linux against any MT5 Demo account.

Zero Windows VPS required for Phase 4 Demo testing! Uses standard HTTPS calls against
MetaApi's client & market-data endpoints using only `METAAPI_TOKEN` and `METAAPI_ACCOUNT_ID`
from your local `.env` file.
"""

from __future__ import annotations

import json
import os
from typing import Any, Optional
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pandas as pd

from src.config import InstrumentConfig
from src.data.loader import normalize_ohlcv
from src.data.resampler import TIMEFRAME_TO_PANDAS, resample_ohlcv
from src.execution.base import (
    AccountSnapshot,
    BrokerAdapter,
    BrokerOrderResult,
    BrokerPosition,
    LiveQuote,
)
from src.types import Direction


class MetaApiAdapter(BrokerAdapter):
    """Lightweight, zero-extra-dependency HTTPS adapter for MetaApi MT5 Cloud Bridge."""

    def __init__(
        self,
        instruments: dict[str, InstrumentConfig],
        region: str = "new-york",
        allow_live_account: bool = False,
    ) -> None:
        self.instruments = instruments
        self.allow_live_account = allow_live_account
        self.token = os.environ.get("METAAPI_TOKEN", "").strip()
        self.account_id = os.environ.get("METAAPI_ACCOUNT_ID", "").strip()
        self.region = os.environ.get("METAAPI_REGION", region).strip()
        self._client_base = f"https://mt-client-api-v1.{self.region}.agiliumtrade.ai"
        self._market_base = f"https://mt-market-data-client-api-v1.{self.region}.agiliumtrade.ai"

    def _broker_sym(self, symbol: str) -> str:
        return self.instruments[symbol].broker_symbol if symbol in self.instruments else symbol

    def _request(self, base: str, path: str, method: str = "GET", body: Optional[dict] = None) -> Any:
        url = f"{base}{path}"
        data = json.dumps(body).encode("utf-8") if body is not None else None
        req = Request(
            url,
            data=data,
            method=method,
            headers={
                "auth-token": self.token,
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
        )
        try:
            with urlopen(req, timeout=20) as resp:
                raw = resp.read().decode("utf-8")
                return json.loads(raw) if raw else {}
        except HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"MetaApi {method} {path} failed ({exc.code}): {err_body}") from exc

    def connect(self) -> None:
        if not self.token or not self.account_id:
            raise RuntimeError(
                "Missing METAAPI_TOKEN or METAAPI_ACCOUNT_ID in local .env file. "
                "See docs/phase4_demo_guide.md for 5-minute MetaApi Demo setup."
            )
        acct = self.get_account_info()
        if not acct.is_demo and not self.allow_live_account:
            raise RuntimeError(
                "SAFETY HALT: MetaApi account appears to be LIVE (non-demo)! "
                "Complete the 2-week Demo forward-test gate before enabling live execution."
            )

    def disconnect(self) -> None:
        return None

    def get_account_info(self) -> AccountSnapshot:
        info = self._request(self._client_base, f"/users/current/accounts/{self.account_id}/account-information")
        acct_type = str(info.get("type", "")).upper()
        server = str(info.get("server", ""))
        is_demo = ("DEMO" in acct_type) or ("DEMO" in server.upper()) or ("TRIAL" in server.upper())
        return AccountSnapshot(
            balance=float(info["balance"]),
            equity=float(info["equity"]),
            free_margin=float(info.get("freeMargin", info["equity"])),
            currency=str(info.get("currency", "USD")),
            is_demo=is_demo,
            server=server,
            login=str(info.get("login", "")),
        )

    def get_closed_bars(self, symbol: str, timeframe: str, count: int = 300) -> pd.DataFrame:
        if timeframe == "45m":
            m15 = self.get_closed_bars(symbol, "15m", count=count * 3 + 12)
            return resample_ohlcv(m15, "45m", base_tf="15m").tail(count).reset_index(drop=True)

        tf_map = {"15m": "15m", "30m": "30m", "1H": "1h", "2H": "2h", "4H": "4h", "1D": "1d"}
        bsym = self._broker_sym(symbol)
        # Request count + 1 and drop the final currently forming bar -> strictly CLOSED bars!
        candles = self._request(
            self._market_base,
            f"/users/current/accounts/{self.account_id}/historical-market-data/symbols/{bsym}/timeframes/{tf_map[timeframe]}/candles?limit={count + 1}",
        )
        if not candles or len(candles) < 2:
            raise RuntimeError(f"MetaApi returned insufficient candles for {bsym} {timeframe}")
        closed = candles[:-1]  # Drop forming bar
        df = pd.DataFrame(closed).rename(columns={"time": "timestamp", "tickVolume": "volume"})
        inst = self.instruments.get(symbol)
        return normalize_ohlcv(
            df[["timestamp", "open", "high", "low", "close", "volume"]],
            instrument=inst,
            bar_duration=TIMEFRAME_TO_PANDAS[timeframe],
            timestamps_are_bar_open=True,
        )

    def get_live_quote(self, symbol: str) -> LiveQuote:
        bsym = self._broker_sym(symbol)
        q = self._request(
            self._client_base,
            f"/users/current/accounts/{self.account_id}/symbols/{bsym}/current-price",
        )
        return LiveQuote(
            symbol=symbol,
            bid=float(q["bid"]),
            ask=float(q["ask"]),
            timestamp=pd.to_datetime(q["time"], utc=True),
        )

    def get_open_positions(self, symbol: Optional[str] = None) -> list[BrokerPosition]:
        raw = self._request(self._client_base, f"/users/current/accounts/{self.account_id}/positions")
        inv_map = {cfg.broker_symbol: sym for sym, cfg in self.instruments.items()}
        out: list[BrokerPosition] = []
        for p in raw or []:
            sym = inv_map.get(p["symbol"], p["symbol"])
            if symbol is not None and sym != symbol:
                continue
            out.append(
                BrokerPosition(
                    position_id=str(p["id"]),
                    symbol=sym,
                    direction=Direction.LONG if "BUY" in str(p["type"]).upper() else Direction.SHORT,
                    lot_size=float(p["volume"]),
                    open_price=float(p["openPrice"]),
                    stop_loss=float(p.get("stopLoss", 0.0)),
                    take_profit=float(p.get("takeProfit", 0.0)),
                    open_time=pd.to_datetime(p["time"], utc=True),
                    comment=str(p.get("comment", "")),
                    profit=float(p.get("profit", 0.0)),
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
        body = {
            "actionType": "ORDER_TYPE_BUY_LIMIT" if direction == Direction.LONG else "ORDER_TYPE_SELL_LIMIT",
            "symbol": self._broker_sym(symbol),
            "volume": float(lot_size),
            "openPrice": float(entry_price),
            "stopLoss": float(stop_loss),
            "takeProfit": float(take_profit),
            "comment": comment[:31],
        }
        res = self._request(self._client_base, f"/users/current/accounts/{self.account_id}/trade", "POST", body)
        ok = str(res.get("stringCode", "")).endswith("DONE") or "orderId" in res
        return BrokerOrderResult(ok, order_id=str(res.get("orderId", "")), message=str(res.get("message", "")))

    def place_market_order(
        self,
        symbol: str,
        direction: Direction,
        lot_size: float,
        stop_loss: float,
        take_profit: float,
        comment: str = "",
    ) -> BrokerOrderResult:
        body = {
            "actionType": "ORDER_TYPE_BUY" if direction == Direction.LONG else "ORDER_TYPE_SELL",
            "symbol": self._broker_sym(symbol),
            "volume": float(lot_size),
            "stopLoss": float(stop_loss),
            "takeProfit": float(take_profit),
            "comment": comment[:31],
        }
        res = self._request(self._client_base, f"/users/current/accounts/{self.account_id}/trade", "POST", body)
        ok = str(res.get("stringCode", "")).endswith("DONE") or "orderId" in res
        return BrokerOrderResult(ok, order_id=str(res.get("orderId", "")), message=str(res.get("message", "")))

    def modify_position_sl(self, position_id: str, new_sl: float) -> bool:
        body = {"actionType": "POSITION_MODIFY", "positionId": position_id, "stopLoss": float(new_sl)}
        res = self._request(self._client_base, f"/users/current/accounts/{self.account_id}/trade", "POST", body)
        return str(res.get("stringCode", "")).endswith("DONE")

    def cancel_order(self, order_id: str) -> bool:
        body = {"actionType": "ORDER_CANCEL", "orderId": order_id}
        res = self._request(self._client_base, f"/users/current/accounts/{self.account_id}/trade", "POST", body)
        return str(res.get("stringCode", "")).endswith("DONE")
