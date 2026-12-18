"""Causal Quantitative Fundamentals + Tony Iyke SMC Feature Engineering (Phase 3).

ZERO-LOOKAHEAD INVARIANT:
Every single feature for a candidate `TradeSetup` created at `created_bar_idx == i`
is computed strictly from:
  - `ltf_df.iloc[:i+1]`
  - closed `htf_4h_df` bars with `timestamp <= ltf_df.timestamp[i]`
  - closed `htf_1d_df` bars with `timestamp <= ltf_df.timestamp[i]`
  - properties already known on `setup` at `created_bar_idx`.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
import pandas as pd

from src.data.resampler import map_htf_indices_to_ltf
from src.strategy.swings import compute_atr
from src.types import BiasMethod, BreakType, Direction, LiquidityType, POIType, TradeSetup

TIMEFRAME_MINUTES: dict[str, int] = {
    "5m": 5,
    "15m": 15,
    "30m": 30,
    "45m": 45,
    "1H": 60,
    "2H": 120,
    "4H": 240,
    "1D": 1440,
}

SYMBOL_IDS: dict[str, int] = {
    "XAUUSD": 0,
    "GBPJPY": 1,
    "GBPUSD": 2,
    "NZDCAD": 3,
    "EURUSD": 4,
}


def _ema(arr: np.ndarray, span: int) -> np.ndarray:
    return pd.Series(arr, dtype=float).ewm(span=span, adjust=False).mean().to_numpy(dtype=float)


def _rsi(close: np.ndarray, period: int = 14) -> np.ndarray:
    s = pd.Series(close, dtype=float)
    delta = s.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False).mean()
    rs = avg_gain / np.maximum(avg_loss, 1e-12)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi.fillna(50.0).to_numpy(dtype=float)


def _adx(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int = 14) -> np.ndarray:
    n = len(close)
    if n < 3:
        return np.full(n, 20.0, dtype=float)
    up_move = np.zeros(n, dtype=float)
    down_move = np.zeros(n, dtype=float)
    up_move[1:] = high[1:] - high[:-1]
    down_move[1:] = low[:-1] - low[1:]

    plus_dm = np.where((up_move > down_move) & (up_move > 0.0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0.0), down_move, 0.0)

    tr = np.empty(n, dtype=float)
    tr[0] = high[0] - low[0]
    tr[1:] = np.maximum.reduce(
        [high[1:] - low[1:], np.abs(high[1:] - close[:-1]), np.abs(low[1:] - close[:-1])]
    )

    alpha = 1.0 / period
    tr_s = pd.Series(tr).ewm(alpha=alpha, adjust=False).mean().to_numpy(dtype=float)
    pdi = 100.0 * pd.Series(plus_dm).ewm(alpha=alpha, adjust=False).mean().to_numpy(dtype=float) / np.maximum(tr_s, 1e-12)
    mdi = 100.0 * pd.Series(minus_dm).ewm(alpha=alpha, adjust=False).mean().to_numpy(dtype=float) / np.maximum(tr_s, 1e-12)
    dx = 100.0 * np.abs(pdi - mdi) / np.maximum(pdi + mdi, 1e-12)
    adx = pd.Series(dx).ewm(alpha=alpha, adjust=False).mean().fillna(20.0).to_numpy(dtype=float)
    return adx


def _choppiness_index(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int = 14) -> np.ndarray:
    """Choppiness Index in [0, 100]: > 61.8 = choppy range, < 38.2 = strong trend."""
    n = len(close)
    tr = np.empty(n, dtype=float)
    tr[0] = high[0] - low[0]
    if n > 1:
        tr[1:] = np.maximum.reduce(
            [high[1:] - low[1:], np.abs(high[1:] - close[:-1]), np.abs(low[1:] - close[:-1])]
        )
    tr_sum = pd.Series(tr).rolling(period, min_periods=1).sum().to_numpy(dtype=float)
    hh = pd.Series(high).rolling(period, min_periods=1).max().to_numpy(dtype=float)
    ll = pd.Series(low).rolling(period, min_periods=1).min().to_numpy(dtype=float)
    rng = np.maximum(hh - ll, 1e-12)
    ratio = np.maximum(tr_sum / rng, 1.0)
    chop = 100.0 * np.log10(ratio) / np.log10(max(period, 2))
    return np.clip(chop, 0.0, 100.0)


def _compute_tf_indicators(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Precompute strictly causal quantitative regime indicators on a single OHLCV DataFrame."""
    o = df["open"].to_numpy(dtype=float)
    h = df["high"].to_numpy(dtype=float)
    l = df["low"].to_numpy(dtype=float)
    c = df["close"].to_numpy(dtype=float)
    spr = df["spread"].to_numpy(dtype=float)

    atr14 = np.maximum(compute_atr(df, period=14), 1e-12)
    ema20 = _ema(c, 20)
    ema50 = _ema(c, 50)
    rsi14 = _rsi(c, 14)
    adx14 = _adx(h, l, c, 14)
    chop14 = _choppiness_index(h, l, c, 14)

    # Rolling 20-bar range & Bollinger bandwidth compression
    s_c = pd.Series(c, dtype=float)
    bb_std = s_c.rolling(20, min_periods=2).std().fillna(0.0).to_numpy(dtype=float)
    bb_width_atr = (4.0 * bb_std) / atr14

    # Recent momentum returns in ATR units (catches sudden crashes like May 6 Gold immediately!)
    ret_6_atr = (c - np.roll(c, 6)) / atr14
    ret_6_atr[:6] = 0.0
    ret_20_atr = (c - np.roll(c, 20)) / atr14
    ret_20_atr[:20] = 0.0

    # EMA50 slope in ATR units over last 5 bars
    ema50_slope_atr = (ema50 - np.roll(ema50, 5)) / atr14
    ema50_slope_atr[:5] = 0.0

    # Rolling high/low for premium-discount position
    roll_hi_48 = pd.Series(h).rolling(48, min_periods=1).max().to_numpy(dtype=float)
    roll_lo_48 = pd.Series(l).rolling(48, min_periods=1).min().to_numpy(dtype=float)

    # Spike count in last 20 bars (news turbulence proxy)
    bar_rng = h - l
    is_big_bar = (bar_rng > 2.5 * atr14).astype(float)
    spike_cnt_20 = pd.Series(is_big_bar).rolling(20, min_periods=1).sum().to_numpy(dtype=float)

    # Directional efficiency ratio over last 16 bars: |net move| / sum(|bar moves|)
    abs_diff = np.abs(np.diff(c, prepend=c[0]))
    path_16 = pd.Series(abs_diff).rolling(16, min_periods=1).sum().to_numpy(dtype=float)
    net_16 = np.abs(c - np.roll(c, 16))
    net_16[:16] = 0.0
    eff_16 = net_16 / np.maximum(path_16, 1e-12)

    return {
        "open": o,
        "high": h,
        "low": l,
        "close": c,
        "spread": spr,
        "atr14": atr14,
        "ema20": ema20,
        "ema50": ema50,
        "rsi14": rsi14,
        "adx14": adx14,
        "chop14": chop14,
        "bb_width_atr": bb_width_atr,
        "ret_6_atr": ret_6_atr,
        "ret_20_atr": ret_20_atr,
        "ema50_slope_atr": ema50_slope_atr,
        "roll_hi_48": roll_hi_48,
        "roll_lo_48": roll_lo_48,
        "spike_cnt_20": spike_cnt_20,
        "eff_16": eff_16,
    }


def extract_setup_features(
    ltf_df: pd.DataFrame,
    htf_4h_df: pd.DataFrame,
    htf_1d_df: Optional[pd.DataFrame],
    setups: list[TradeSetup],
) -> pd.DataFrame:
    """Build a purely numeric, strictly causal feature DataFrame aligned 1-to-1 with `setups`."""
    if not setups:
        return pd.DataFrame()

    ltf_ind = _compute_tf_indicators(ltf_df)
    h4_ind = _compute_tf_indicators(htf_4h_df) if len(htf_4h_df) > 0 else None
    d1_ind = _compute_tf_indicators(htf_1d_df) if (htf_1d_df is not None and len(htf_1d_df) > 0) else None

    h4_map = map_htf_indices_to_ltf(ltf_df, htf_4h_df).to_numpy(dtype=int) if h4_ind is not None else None
    d1_map = map_htf_indices_to_ltf(ltf_df, htf_1d_df).to_numpy(dtype=int) if d1_ind is not None else None

    rows: list[dict[str, Any]] = []
    for s in setups:
        i = s.created_bar_idx
        dir_sign = 1.0 if s.direction == Direction.LONG else -1.0
        a_ltf = float(ltf_ind["atr14"][i])
        c_ltf = float(ltf_ind["close"][i])
        spr_ltf = float(ltf_ind["spread"][i])

        sl_dist = max(abs(s.entry_price - s.stop_loss), 1e-12)
        tp_dist = max(abs(s.take_profit - s.entry_price), 1e-12)

        # Break candle displacement strength (body / ATR)
        brk_i = s.structure_break.break_bar_idx
        brk_body_atr = abs(float(ltf_ind["close"][brk_i] - ltf_ind["open"][brk_i])) / max(float(ltf_ind["atr14"][brk_i]), 1e-12)

        # Entry premium/discount position inside recent 48-bar LTF swing range
        r_hi = float(ltf_ind["roll_hi_48"][i])
        r_lo = float(ltf_ind["roll_lo_48"][i])
        raw_pos = (s.entry_price - r_lo) / max(r_hi - r_lo, 1e-12)
        # Signed so 0.0 = deep discount (ideal for entry), 1.0 = chasing extreme!
        entry_zone_pos = raw_pos if s.direction == Direction.LONG else (1.0 - raw_pos)

        # 4H Higher-Timeframe fundamental context (strictly closed bars!)
        h4_idx = int(h4_map[i]) if h4_map is not None else -1
        if h4_ind is not None and h4_idx >= 0:
            a_h4 = float(h4_ind["atr14"][h4_idx])
            c_h4 = float(h4_ind["close"][h4_idx])
            h4_ema_align = dir_sign * (float(h4_ind["ema20"][h4_idx] - h4_ind["ema50"][h4_idx]) / a_h4)
            h4_ema50_slope = dir_sign * float(h4_ind["ema50_slope_atr"][h4_idx])
            h4_dist_ema20 = dir_sign * ((c_h4 - float(h4_ind["ema20"][h4_idx])) / a_h4)
            h4_rsi_signed = dir_sign * ((float(h4_ind["rsi14"][h4_idx]) - 50.0) / 50.0)
            h4_adx = float(h4_ind["adx14"][h4_idx])
            h4_chop = float(h4_ind["chop14"][h4_idx])
            h4_ret6_signed = dir_sign * float(h4_ind["ret_6_atr"][h4_idx])
            h4_ret20_signed = dir_sign * float(h4_ind["ret_20_atr"][h4_idx])
            atr_ratio_ltf_h4 = a_ltf / max(a_h4, 1e-12)
            # Entry discount/premium inside 4H 48-bar range
            h4_pos_raw = (s.entry_price - float(h4_ind["roll_lo_48"][h4_idx])) / max(
                float(h4_ind["roll_hi_48"][h4_idx] - h4_ind["roll_lo_48"][h4_idx]), 1e-12
            )
            h4_entry_pos = h4_pos_raw if s.direction == Direction.LONG else (1.0 - h4_pos_raw)
        else:
            h4_ema_align = h4_ema50_slope = h4_dist_ema20 = h4_rsi_signed = 0.0
            h4_adx = 20.0
            h4_chop = 50.0
            h4_ret6_signed = h4_ret20_signed = 0.0
            atr_ratio_ltf_h4 = 0.25
            h4_entry_pos = 0.5

        # 1D Macro-Timeframe alignment (strictly closed Daily bars!)
        d1_idx = int(d1_map[i]) if d1_map is not None else -1
        if d1_ind is not None and d1_idx >= 0:
            a_d1 = float(d1_ind["atr14"][d1_idx])
            d1_ema_align = dir_sign * (float(d1_ind["ema20"][d1_idx] - d1_ind["ema50"][d1_idx]) / a_d1)
            d1_ret6_signed = dir_sign * float(d1_ind["ret_6_atr"][d1_idx])
            d1_rsi_signed = dir_sign * ((float(d1_ind["rsi14"][d1_idx]) - 50.0) / 50.0)
        else:
            d1_ema_align = d1_ret6_signed = d1_rsi_signed = 0.0

        # Cyclical UTC time features (session liquidity & day-of-week structure)
        ts = s.created_at
        utc_ts = ts.tz_convert("UTC") if ts.tzinfo is not None else ts.tz_localize("UTC")
        hour_f = utc_ts.hour + utc_ts.minute / 60.0
        dow = float(utc_ts.day_of_week)

        meta = s.metadata or {}
        rows.append(
            {
                "setup_id": s.setup_id,
                # Identifiers / context
                "symbol_id": float(SYMBOL_IDS.get(s.symbol, -1)),
                "timeframe_min": float(TIMEFRAME_MINUTES.get(s.timeframe, 15)),
                "direction_sign": dir_sign,
                # Tony Iyke SMC structural geometry
                "is_double_bos": 1.0 if s.structure_break.break_type == BreakType.DOUBLE_BOS else 0.0,
                "is_bb": 1.0 if s.selected_poi.poi_type == POIType.BREAKER_BLOCK else 0.0,
                "n_broken_levels": float(len(s.structure_break.broken_levels)),
                "brk_body_atr": float(brk_body_atr),
                "bars_origin_to_break": float(max(0, s.structure_break.break_bar_idx - s.structure_break.origin_bar_idx)),
                "bars_break_to_idm": float(max(0, s.inducement.confirmed_bar_idx - s.structure_break.break_bar_idx)),
                "idm_is_single_candle": 1.0 if s.inducement.is_single_candle else 0.0,
                "idm_broke_prior_extreme": 1.0 if s.inducement.broke_prior_extreme else 0.0,
                "idm_push_ratio": float(np.clip(s.inducement.push_ratio, 0.0, 5.0)),
                "idm_distance_atr": float(meta.get("idm_distance_atr", abs(s.inducement.level - s.entry_price) / a_ltf)),
                "poi_height_atr": float(meta.get("poi_height_atr", abs(s.selected_poi.zone_high - s.selected_poi.zone_low) / a_ltf)),
                "n_candidates": float(meta.get("n_candidates", 1)),
                "n_mitigated_skipped": float(meta.get("n_mitigated_skipped", 0)),
                "ob_is_doji": 1.0 if s.selected_poi.is_doji else 0.0,
                "ob_is_three_candle": 1.0 if s.selected_poi.is_three_candle_ob else 0.0,
                "ob_wick_to_body": float(np.clip(s.selected_poi.entry_wick_to_body_ratio, 0.0, 5.0)),
                # Class 3 approach quality & TP liquidity type
                "approach_impulsiveness": float(np.clip(s.approach_impulsiveness, 0.0, 10.0)),
                "tll_touch_count": float(s.tll_touch_count),
                "tll_r2": float(s.tll_r2),
                "tp_is_tll": 1.0 if s.liquidity_target.liquidity_type == LiquidityType.TRENDLINE else 0.0,
                "tp_is_ranging": 1.0 if s.liquidity_target.liquidity_type == LiquidityType.RANGING else 0.0,
                "tp_is_eq": 1.0 if s.liquidity_target.liquidity_type == LiquidityType.EQUAL_EXTREMES else 0.0,
                "tp_is_last_ext": 1.0 if s.liquidity_target.liquidity_type == LiquidityType.LAST_EXTREME else 0.0,
                "tp_is_htf_cycle": 1.0 if s.liquidity_target.liquidity_type == LiquidityType.HTF_CYCLE else 0.0,
                # HTF Bias state
                "bias_is_trend": 1.0 if s.bias_state.method in {BiasMethod.UPTREND_TL, BiasMethod.DOWNTREND_TL} else 0.0,
                "bias_is_range": 1.0 if s.bias_state.method == BiasMethod.RANGE_SR else 0.0,
                "bias_is_htf_smc": 1.0 if s.bias_state.method == BiasMethod.HTF_DIRECT_SMC else 0.0,
                "htf_zone_tapped": 1.0 if s.bias_state.htf_zone_tapped else 0.0,
                "ltf_mss_confirmed": 1.0 if s.bias_state.ltf_mss_confirmed else 0.0,
                "cycle_progress_pct": float(np.clip(s.bias_state.cycle_progress_pct, 0.0, 2.0)),
                # Execution & R:R geometry
                "sl_dist_atr": float(sl_dist / a_ltf),
                "tp_dist_atr": float(tp_dist / a_ltf),
                "planned_rr": float(np.clip(s.planned_rr, 0.0, 25.0)),
                "log_planned_rr": float(np.log1p(max(s.planned_rr, 0.0))),
                "spread_to_sl_ratio": float(np.clip(spr_ltf / sl_dist, 0.0, 2.0)),
                "close_to_entry_atr": float(dir_sign * (c_ltf - s.entry_price) / a_ltf),
                "entry_zone_pos_ltf": float(np.clip(entry_zone_pos, -0.5, 1.5)),
                "entry_zone_pos_h4": float(np.clip(h4_entry_pos, -0.5, 1.5)),
                # LTF Quantitative Fundamentals (volatility, chop, momentum)
                "ltf_atr_pct": float(s.atr_percentile),
                "ltf_ema_align": float(dir_sign * (ltf_ind["ema20"][i] - ltf_ind["ema50"][i]) / a_ltf),
                "ltf_ema50_slope": float(dir_sign * ltf_ind["ema50_slope_atr"][i]),
                "ltf_rsi_signed": float(dir_sign * ((ltf_ind["rsi14"][i] - 50.0) / 50.0)),
                "ltf_adx14": float(ltf_ind["adx14"][i]),
                "ltf_chop14": float(ltf_ind["chop14"][i]),
                "ltf_bb_width_atr": float(ltf_ind["bb_width_atr"][i]),
                "ltf_ret6_signed": float(dir_sign * ltf_ind["ret_6_atr"][i]),
                "ltf_ret20_signed": float(dir_sign * ltf_ind["ret_20_atr"][i]),
                "ltf_eff16": float(ltf_ind["eff_16"][i]),
                "ltf_spike_cnt_20": float(ltf_ind["spike_cnt_20"][i]),
                # 4H & 1D Quantitative Fundamentals (catches post-crash reversals & macro regimes!)
                "h4_ema_align": float(h4_ema_align),
                "h4_ema50_slope": float(h4_ema50_slope),
                "h4_dist_ema20": float(h4_dist_ema20),
                "h4_rsi_signed": float(h4_rsi_signed),
                "h4_adx14": float(h4_adx),
                "h4_chop14": float(h4_chop),
                "h4_ret6_signed": float(h4_ret6_signed),
                "h4_ret20_signed": float(h4_ret20_signed),
                "atr_ratio_ltf_h4": float(atr_ratio_ltf_h4),
                "d1_ema_align": float(d1_ema_align),
                "d1_ret6_signed": float(d1_ret6_signed),
                "d1_rsi_signed": float(d1_rsi_signed),
                # Cyclical time / session liquidity
                "utc_hour_sin": float(np.sin(2.0 * np.pi * hour_f / 24.0)),
                "utc_hour_cos": float(np.cos(2.0 * np.pi * hour_f / 24.0)),
                "dow_sin": float(np.sin(2.0 * np.pi * dow / 5.0)),
                "dow_cos": float(np.cos(2.0 * np.pi * dow / 5.0)),
                "is_london_ny_session": 1.0 if (7.0 <= hour_f <= 17.0) else 0.0,
            }
        )

    return pd.DataFrame(rows)


def extract_candle_window_tensors(
    ltf_df: pd.DataFrame,
    setups: list[TradeSetup],
    window_bars: int = 32,
) -> np.ndarray:
    """Build strictly causal `(N, 5, window_bars)` ATR-normalized OHLC + body sequence tensors
    for the optional PyTorch 1D-CNN/GRU sequence encoder on Colab GPU.

    Channels (direction-normalized so LONG and SHORT patterns share identical geometry):
      0: (open  - close[i]) / atr[i] * dir_sign
      1: (high  - close[i]) / atr[i] * dir_sign  (swapped with low for SHORT)
      2: (low   - close[i]) / atr[i] * dir_sign
      3: (close - close[i]) / atr[i] * dir_sign
      4: (close - open)     / atr[i] * dir_sign
    """
    n = len(setups)
    out = np.zeros((n, 5, window_bars), dtype=np.float32)
    if n == 0:
        return out

    o = ltf_df["open"].to_numpy(dtype=float)
    h = ltf_df["high"].to_numpy(dtype=float)
    l = ltf_df["low"].to_numpy(dtype=float)
    c = ltf_df["close"].to_numpy(dtype=float)
    atr = np.maximum(compute_atr(ltf_df, period=14), 1e-12)

    for idx, s in enumerate(setups):
        i = s.created_bar_idx
        start = max(0, i - window_bars + 1)
        length = i - start + 1
        ref_c = c[i]
        a = atr[i]
        sign = 1.0 if s.direction == Direction.LONG else -1.0

        so = (o[start : i + 1] - ref_c) / a * sign
        sc = (c[start : i + 1] - ref_c) / a * sign
        if sign > 0:
            sh = (h[start : i + 1] - ref_c) / a
            sl = (l[start : i + 1] - ref_c) / a
        else:
            sh = (ref_c - l[start : i + 1]) / a
            sl = (ref_c - h[start : i + 1]) / a
        sb = sc - so

        pad = window_bars - length
        out[idx, 0, pad:] = np.clip(so, -15.0, 15.0)
        out[idx, 1, pad:] = np.clip(sh, -15.0, 15.0)
        out[idx, 2, pad:] = np.clip(sl, -15.0, 15.0)
        out[idx, 3, pad:] = np.clip(sc, -15.0, 15.0)
        out[idx, 4, pad:] = np.clip(sb, -10.0, 10.0)

    return out


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    """Return strictly the model input feature column names (excluding IDs and labels)."""
    non_features = {
        "setup_id",
        "symbol",
        "timeframe",
        "created_at",
        "entry_time",
        "exit_time",
        "filled",
        "y_win",
        "pnl_r",
        "exit_reason",
        "entry_price",
        "stop_loss",
        "take_profit",
        "sl_mult",
    }
    return [c for c in df.columns if c not in non_features]
