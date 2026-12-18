"""Exact Bid/Ask Triple-Barrier Outcome Labeling across Tony Iyke's LTF suite (15m, 30m, 45m, 1H).

Labels every candidate setup independently with realistic Bid/Ask spread & slippage,
recording exact `entry_time`, `exit_time`, `y_win`, and `pnl_r` so downstream
Purged Walk-Forward Cross-Validation can strictly purge overlapping trades!
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from src.config import InstrumentConfig, RiskConfig, StrategyConfig
from src.data.resampler import resample_ohlcv
from src.features.builder import extract_candle_window_tensors, extract_setup_features
from src.risk.manager import is_in_rollover_blackout
from src.strategy.engine import TonyIykeEngine
from src.types import Direction, LiquidityType, TradeSetup


def label_setups_triple_barrier(
    ltf_df: pd.DataFrame,
    setups: list[TradeSetup],
    instrument: InstrumentConfig,
    risk_cfg: RiskConfig,
    spread_multiplier: float = 1.0,
    slippage_pips: float = 0.3,
    max_pending_bars: int = 96,
    max_hold_bars: int = 240,
) -> pd.DataFrame:
    """Evaluate each candidate setup independently under exact Bid/Ask fill & SL/TP rules.

    Why evaluate independently for labeling?
    In a portfolio backtest, trade #2 might be skipped only because trade #1 was already open.
    Independent Triple-Barrier labeling gives the ML model clean, unbiased ground truth
    for every setup that actually swept Inducement, tapped the POI, and passed spread/rollover hygiene.
    """
    if not setups:
        return pd.DataFrame()

    highs = ltf_df["high"].to_numpy(dtype=float)
    lows = ltf_df["low"].to_numpy(dtype=float)
    closes = ltf_df["close"].to_numpy(dtype=float)
    spreads = ltf_df["spread"].to_numpy(dtype=float) * spread_multiplier
    timestamps = ltf_df["timestamp"].tolist()
    n = len(ltf_df)
    slip = slippage_pips * instrument.pip_size

    rows: list[dict] = []
    for s in setups:
        start_i = s.created_bar_idx + 1
        end_pending = min(n - 1, s.created_bar_idx + max_pending_bars)
        idm_swept = False
        filled = False
        entry_bar = -1
        exit_bar = -1
        fill_px = s.entry_price
        tp_px = s.take_profit
        sl_px = s.stop_loss
        exit_reason = "UNFILLED"
        pnl_r = 0.0

        is_dyn_last = s.liquidity_target.liquidity_type == LiquidityType.LAST_EXTREME

        # Phase A: Wait for Inducement sweep + Bid/Ask POI limit tap
        for i in range(start_i, end_pending + 1):
            bid_hi = float(highs[i])
            bid_lo = float(lows[i])
            spr = max(float(spreads[i]), 0.0)
            ask_lo = bid_lo + spr

            if not idm_swept:
                if is_dyn_last:
                    if s.direction == Direction.LONG and bid_hi > tp_px:
                        tp_px = bid_hi
                    elif s.direction == Direction.SHORT and ask_lo < tp_px:
                        tp_px = ask_lo
                else:
                    if (s.direction == Direction.LONG and bid_hi >= tp_px) or (
                        s.direction == Direction.SHORT and ask_lo <= tp_px
                    ):
                        exit_reason = "TP_BEFORE_ENTRY"
                        break

                if (s.direction == Direction.LONG and bid_lo <= s.inducement.level) or (
                    s.direction == Direction.SHORT and bid_hi >= s.inducement.level
                ):
                    idm_swept = True

            if not idm_swept:
                continue

            tapped = (s.direction == Direction.LONG and ask_lo <= s.entry_price) or (
                s.direction == Direction.SHORT and bid_hi >= s.entry_price
            )
            if not tapped:
                continue

            # Apply static hygiene filters (rollover & spread-to-SL cap)
            ts_fill = timestamps[i]
            blocked, _ = is_in_rollover_blackout(ts_fill, risk_cfg)
            sl_dist = abs(s.entry_price - sl_px)
            if blocked or sl_dist <= 1e-12 or spr > instrument.max_allowed_spread_price:
                exit_reason = "HYGIENE_REJECT"
                break
            if (spr / sl_dist) > risk_cfg.max_spread_to_sl_ratio:
                exit_reason = "SPREAD_REJECT"
                break
            reward_dist = (tp_px - s.entry_price) if s.direction == Direction.LONG else (s.entry_price - tp_px)
            if ((reward_dist - spr) / sl_dist) < risk_cfg.min_risk_reward_ratio:
                exit_reason = "MIN_RR_REJECT"
                break

            filled = True
            entry_bar = i
            fill_px = s.entry_price + slip if s.direction == Direction.LONG else s.entry_price - slip
            break

        # Phase B: Simulate Triple-Barrier exit (conservative SL before TP!)
        if filled:
            init_risk = max(abs(fill_px - sl_px), 1e-12)
            # Check same-bar SL stop-out on fill bar first
            bid_lo_0 = float(lows[entry_bar])
            ask_hi_0 = float(highs[entry_bar]) + max(float(spreads[entry_bar]), 0.0)
            if (s.direction == Direction.LONG and bid_lo_0 <= sl_px) or (
                s.direction == Direction.SHORT and ask_hi_0 >= sl_px
            ):
                exit_bar = entry_bar
                exit_px = sl_px - slip if s.direction == Direction.LONG else sl_px + slip
                pnl_price = (exit_px - fill_px) if s.direction == Direction.LONG else (fill_px - exit_px)
                pnl_r = pnl_price / init_risk
                exit_reason = "SL_SAME_BAR"
            else:
                end_hold = min(n - 1, entry_bar + max_hold_bars)
                active_sl = sl_px
                moved_be = False
                for j in range(entry_bar + 1, end_hold + 1):
                    b_hi = float(highs[j])
                    b_lo = float(lows[j])
                    b_cl = float(closes[j])
                    spr = max(float(spreads[j]), 0.0)
                    a_hi = b_hi + spr
                    a_lo = b_lo + spr
                    a_cl = b_cl + spr

                    if s.direction == Direction.LONG:
                        if b_lo <= active_sl:
                            exit_bar = j
                            exit_px = active_sl - slip
                            pnl_r = (exit_px - fill_px) / init_risk
                            exit_reason = "BREAKEVEN" if moved_be else "SL"
                            break
                        if b_hi >= tp_px:
                            exit_bar = j
                            pnl_r = (tp_px - fill_px) / init_risk
                            exit_reason = "TP"
                            break
                        if risk_cfg.breakeven.enabled and not moved_be:
                            if (b_hi - fill_px) >= risk_cfg.breakeven.trigger_r_multiple * init_risk:
                                active_sl = fill_px + risk_cfg.breakeven.lock_in_r * init_risk
                                moved_be = True
                        if j == end_hold:
                            exit_bar = j
                            pnl_r = (b_cl - fill_px) / init_risk
                            exit_reason = "EOD"
                    else:
                        if a_hi >= active_sl:
                            exit_bar = j
                            exit_px = active_sl + slip
                            pnl_r = (fill_px - exit_px) / init_risk
                            exit_reason = "BREAKEVEN" if moved_be else "SL"
                            break
                        if a_lo <= tp_px:
                            exit_bar = j
                            pnl_r = (fill_px - tp_px) / init_risk
                            exit_reason = "TP"
                            break
                        if risk_cfg.breakeven.enabled and not moved_be:
                            if (fill_px - a_lo) >= risk_cfg.breakeven.trigger_r_multiple * init_risk:
                                active_sl = fill_px - risk_cfg.breakeven.lock_in_r * init_risk
                                moved_be = True
                        if j == end_hold:
                            exit_bar = j
                            pnl_r = (fill_px - a_cl) / init_risk
                            exit_reason = "EOD"

        rows.append(
            {
                "setup_id": s.setup_id,
                "symbol": s.symbol,
                "timeframe": s.timeframe,
                "created_at": s.created_at,
                "entry_time": timestamps[entry_bar] if filled and entry_bar >= 0 else pd.NaT,
                "exit_time": timestamps[exit_bar] if filled and exit_bar >= 0 else pd.NaT,
                "filled": bool(filled),
                "y_win": int(pnl_r > 0.0) if filled else -1,
                "pnl_r": float(pnl_r) if filled else np.nan,
                "exit_reason": exit_reason,
                "entry_price": float(fill_px),
                "stop_loss": float(sl_px),
                "take_profit": float(tp_px),
            }
        )

    return pd.DataFrame(rows)


def build_multi_tf_training_dataset(
    m15_by_symbol: dict[str, pd.DataFrame],
    instruments: dict[str, InstrumentConfig],
    strat_cfg: StrategyConfig,
    risk_cfg: RiskConfig,
    ltf_timeframes: tuple[str, ...] = ("30m", "45m", "1H", "2H"),
    include_sequence_tensors: bool = False,
    window_bars: int = 32,
) -> tuple[pd.DataFrame, Optional[np.ndarray]]:
    """Generate the complete multi-symbol, multi-timeframe ML dataset.

    HTF pairing strictly honors Class 4 (4H & 1D only):
      - 15m, 30m, 45m, 1H -> 4H HTF bias
      - 2H                -> 1D HTF bias (keeps >= 4x HTF-to-LTF separation)
    """
    engine = TonyIykeEngine(strat_cfg)
    frames: list[pd.DataFrame] = []
    tensors: list[np.ndarray] = []

    for sym, m15_df in m15_by_symbol.items():
        inst = instruments[sym]
        htf_4h = resample_ohlcv(m15_df, "4H", base_tf="15m")
        htf_1d = resample_ohlcv(m15_df, "1D", base_tf="15m")

        for tf in ltf_timeframes:
            ltf_df = resample_ohlcv(m15_df, tf, base_tf="15m")
            use_d1 = tf in {"2H", "3H"}
            htf_for_bias = htf_1d if use_d1 else htf_4h
            htf_tf_name = "1D" if use_d1 else "4H"

            setups = engine.generate_setups(
                ltf_df=ltf_df,
                htf_df=htf_for_bias,
                symbol=sym,
                ltf_timeframe=tf,
                htf_timeframe=htf_tf_name,
                require_htf_bias=True,
            )
            if not setups:
                continue

            feat_df = extract_setup_features(ltf_df, htf_4h, htf_1d, setups)
            lbl_df = label_setups_triple_barrier(ltf_df, setups, inst, risk_cfg)
            merged = feat_df.merge(lbl_df, on="setup_id", how="inner")

            filled_mask = merged["filled"].to_numpy(dtype=bool)
            if not np.any(filled_mask):
                continue

            frames.append(merged.loc[filled_mask].reset_index(drop=True))
            if include_sequence_tensors:
                seq = extract_candle_window_tensors(ltf_df, setups, window_bars=window_bars)
                tensors.append(seq[filled_mask])

    if not frames:
        return pd.DataFrame(), None

    full_df = pd.concat(frames, ignore_index=True)
    order = np.argsort(full_df["entry_time"].to_numpy())
    full_df = full_df.iloc[order].reset_index(drop=True)

    full_tensors: Optional[np.ndarray] = None
    if include_sequence_tensors and tensors:
        full_tensors = np.concatenate(tensors, axis=0)[order]

    return full_df, full_tensors
