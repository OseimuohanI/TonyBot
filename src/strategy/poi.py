"""Order Block (OB), Breaker Block (BB), and Tony Iyke's 4-Rule POI Selection Engine.

Verified directly against Classes 1, 2, 4, Bonus frames + Whisper Q&A clips (q02, q10, q12):
- Order Block (OB): 2-candle engulfing OR 3-candle engulfing (q10) OR extreme Doji (q02).
  Entry demarcation checks ONLY entry-facing wick vs body (small wick -> wick tip;
  long wick -> body edge; Doji -> body midpoint).
- Breaker Block (BB): Strictly BODY-ONLY [min(O,C), max(O,C)] for both marking & mitigation
  on its native timeframe (q12).
- The 4 Rules:
  1. Map all candidate BBs + origin OB behind MSS/DBOS close.
  2. Disqualify any POI on the wrong side of Inducement (c2_02).
  3. Disqualify any POI mitigated AFTER the break during Inducement creation (c2_05, cb_04).
  4. Pick the single unmitigated POI closest to Inducement.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from src.config import StrategyConfig
from src.types import Direction, Inducement, POI, POIType, StructureBreak, SwingPoint


def _is_doji(o: float, h: float, l: float, c: float, cfg: StrategyConfig) -> bool:
    rng = h - l
    if rng <= 1e-12:
        return True
    return (abs(c - o) / rng) <= cfg.ob_doji_body_to_range_max


def _is_bullish_ob_at(
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    idx: int,
    max_idx: int,
    cfg: StrategyConfig,
) -> tuple[bool, bool, bool]:
    """Return (is_valid, is_three_candle, is_doji) for a Bullish OB starting at bar `idx`."""
    if idx + 1 > max_idx:
        return False, False, False

    o0, h0, l0, c0 = opens[idx], highs[idx], lows[idx], closes[idx]
    o1, c1 = opens[idx + 1], closes[idx + 1]
    doji = cfg.ob_allow_doji_at_extreme and _is_doji(o0, h0, l0, c0, cfg)
    is_bear0 = c0 < o0

    if not (is_bear0 or doji):
        return False, False, False

    if not cfg.ob_require_engulfing:
        return True, False, doji

    # Standard 2-candle bullish engulfing: candle t+1 is bullish and closes above bar t's body top
    body_top0 = max(o0, c0)
    body_bot0 = min(o0, c0)
    if c1 > o1 and c1 > body_top0 and o1 <= body_top0:
        return True, False, doji

    # 3-candle engulfing exception (verified q10): bar t+2 bullish engulfs BOTH t and t+1
    if cfg.ob_allow_three_candle_engulfing and idx + 2 <= max_idx:
        o2, c2 = opens[idx + 2], closes[idx + 2]
        combined_top = max(body_top0, max(o1, c1))
        if c2 > o2 and c2 > combined_top and min(o1, c1) >= body_bot0 - (h0 - l0):
            return True, True, doji

    return False, False, False


def _is_bearish_ob_at(
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    idx: int,
    max_idx: int,
    cfg: StrategyConfig,
) -> tuple[bool, bool, bool]:
    """Return (is_valid, is_three_candle, is_doji) for a Bearish OB starting at bar `idx`."""
    if idx + 1 > max_idx:
        return False, False, False

    o0, h0, l0, c0 = opens[idx], highs[idx], lows[idx], closes[idx]
    o1, c1 = opens[idx + 1], closes[idx + 1]
    doji = cfg.ob_allow_doji_at_extreme and _is_doji(o0, h0, l0, c0, cfg)
    is_bull0 = c0 > o0

    if not (is_bull0 or doji):
        return False, False, False

    if not cfg.ob_require_engulfing:
        return True, False, doji

    body_bot0 = min(o0, c0)
    body_top0 = max(o0, c0)
    if c1 < o1 and c1 < body_bot0 and o1 >= body_bot0:
        return True, False, doji

    # 3-candle engulfing exception (verified q10): bar t+2 bearish engulfs BOTH t and t+1
    if cfg.ob_allow_three_candle_engulfing and idx + 2 <= max_idx:
        o2, c2 = opens[idx + 2], closes[idx + 2]
        combined_bot = min(body_bot0, min(o1, c1))
        if c2 < o2 and c2 < combined_bot and max(o1, c1) <= body_top0 + (h0 - l0):
            return True, True, doji

    return False, False, False


def build_order_block(
    df: pd.DataFrame,
    idx: int,
    direction: Direction,
    timeframe: str,
    cfg: StrategyConfig,
    is_three_candle: bool = False,
    is_doji: bool = False,
) -> POI:
    """Construct an Order Block POI using Tony Iyke's exact entry-facing wick-vs-body rule."""
    o = float(df["open"].iloc[idx])
    h = float(df["high"].iloc[idx])
    l = float(df["low"].iloc[idx])
    c = float(df["close"].iloc[idx])
    ts = df["timestamp"].iloc[idx]

    body_low = min(o, c)
    body_high = max(o, c)
    body = max(body_high - body_low, 1e-12)

    if direction == Direction.LONG:
        entry_wick = max(0.0, h - body_high)
        wick_ratio = entry_wick / body
        if is_doji and cfg.ob_doji_entry_mode == "body_midpoint":
            entry_price = 0.5 * (o + c)
        elif wick_ratio <= cfg.ob_long_wick_ratio_threshold:
            # Small wick -> enter at wick tip (prevents missed entries)
            entry_price = h
        else:
            # Long wick -> enter at candle body top (tighter SL)
            entry_price = body_high
        distal_price = l
        zone_low = l
        zone_high = entry_price
    else:
        entry_wick = max(0.0, body_low - l)
        wick_ratio = entry_wick / body
        if is_doji and cfg.ob_doji_entry_mode == "body_midpoint":
            entry_price = 0.5 * (o + c)
        elif wick_ratio <= cfg.ob_long_wick_ratio_threshold:
            entry_price = l
        else:
            entry_price = body_low
        distal_price = h
        zone_low = entry_price
        zone_high = h

    return POI(
        poi_type=POIType.ORDER_BLOCK,
        direction=direction,
        origin_bar_idx=idx,
        timestamp=ts,
        zone_low=zone_low,
        zone_high=zone_high,
        entry_price=entry_price,
        distal_price=distal_price,
        body_low=body_low,
        body_high=body_high,
        timeframe=timeframe,
        is_doji=is_doji,
        is_three_candle_ob=is_three_candle,
        entry_wick_to_body_ratio=float(wick_ratio),
        sl_anchor_candles=cfg.sl_ob_lookback_candles,
    )


def build_breaker_block(
    df: pd.DataFrame,
    idx: int,
    direction: Direction,
    timeframe: str,
    cfg: StrategyConfig,
) -> POI:
    """Construct a Breaker Block POI strictly BODY-ONLY [min(O,C), max(O,C)] (c2_01..c2_07)."""
    # Use the broken swing candle and optionally include the adjacent candle of a 2-candle BB
    o = float(df["open"].iloc[idx])
    c = float(df["close"].iloc[idx])
    ts = df["timestamp"].iloc[idx]

    body_low = min(o, c)
    body_high = max(o, c)

    # Check if the immediately preceding candle formed a 2-candle opposing OB cluster at the broken level
    lookback = max(1, cfg.sl_bb_lookback_candles)
    start_idx = max(0, idx - (lookback - 1))
    cluster_body_low = body_low
    cluster_body_high = body_high
    if idx > 0 and lookback >= 2:
        prev_o = float(df["open"].iloc[idx - 1])
        prev_c = float(df["close"].iloc[idx - 1])
        # Only widen cluster if prev candle overlaps in price with idx body (failed 2-candle OB)
        prev_bl, prev_bh = min(prev_o, prev_c), max(prev_o, prev_c)
        if prev_bh >= body_low and prev_bl <= body_high:
            cluster_body_low = min(body_low, prev_bl)
            cluster_body_high = max(body_high, prev_bh)

    if direction == Direction.LONG:
        entry_price = cluster_body_high
        distal_price = cluster_body_low
    else:
        entry_price = cluster_body_low
        distal_price = cluster_body_high

    return POI(
        poi_type=POIType.BREAKER_BLOCK,
        direction=direction,
        origin_bar_idx=idx,
        timestamp=ts,
        zone_low=cluster_body_low,
        zone_high=cluster_body_high,
        entry_price=entry_price,
        distal_price=distal_price,
        body_low=cluster_body_low,
        body_high=cluster_body_high,
        timeframe=timeframe,
        sl_anchor_candles=idx - start_idx + 1,
    )


def find_candidate_pois(
    df: pd.DataFrame,
    brk: StructureBreak,
    swings: list[SwingPoint],
    atr: np.ndarray,
    timeframe: str,
    cfg: StrategyConfig,
) -> list[POI]:
    """Rule 1: Gather all candidate POIs (Origin OB + every broken Breaker Block) behind the break."""
    opens = df["open"].to_numpy(dtype=float)
    highs = df["high"].to_numpy(dtype=float)
    lows = df["low"].to_numpy(dtype=float)
    closes = df["close"].to_numpy(dtype=float)

    candidates: list[POI] = []
    start_search = max(0, brk.origin_bar_idx - 2)
    end_search = min(brk.break_bar_idx, len(df) - 1)

    # 1. Locate Origin OB nearest to `brk.origin_bar_idx` moving toward `brk.break_bar_idx`
    ob_found: Optional[POI] = None
    for idx in range(start_search, end_search):
        if brk.direction == Direction.LONG:
            ok, is_3c, is_doji = _is_bullish_ob_at(opens, highs, lows, closes, idx, end_search, cfg)
        else:
            ok, is_3c, is_doji = _is_bearish_ob_at(opens, highs, lows, closes, idx, end_search, cfg)
        if ok:
            cand = build_order_block(df, idx, brk.direction, timeframe, cfg, is_3c, is_doji)
            # Prefer the OB closest to the true origin extreme
            if ob_found is None:
                ob_found = cand
            elif brk.direction == Direction.LONG and cand.distal_price < ob_found.distal_price:
                ob_found = cand
            elif brk.direction == Direction.SHORT and cand.distal_price > ob_found.distal_price:
                ob_found = cand
    if ob_found is not None:
        candidates.append(ob_found)

    # 2. Locate Breaker Blocks at every broken opposing structural swing
    broken_indices = set(brk.swing_indices_broken)
    # Also include any opposing swings strictly between origin_price and break close price
    break_close = float(closes[brk.break_bar_idx])
    for sw in swings:
        if sw.confirmed_idx > brk.break_bar_idx or sw.is_news_spike:
            continue
        if sw.bar_idx < max(0, brk.origin_bar_idx - 60):
            continue
        is_broken_swing = sw.bar_idx in broken_indices
        if brk.direction == Direction.LONG and sw.kind == "HIGH":
            if is_broken_swing or (brk.origin_price < sw.price < break_close):
                candidates.append(build_breaker_block(df, sw.bar_idx, Direction.LONG, timeframe, cfg))
        elif brk.direction == Direction.SHORT and sw.kind == "LOW":
            if is_broken_swing or (break_close < sw.price < brk.origin_price):
                candidates.append(build_breaker_block(df, sw.bar_idx, Direction.SHORT, timeframe, cfg))

    # Deduplicate by origin_bar_idx + poi_type
    seen: set[tuple[int, POIType]] = set()
    unique: list[POI] = []
    for p in candidates:
        key = (p.origin_bar_idx, p.poi_type)
        if key not in seen:
            seen.add(key)
            unique.append(p)

    # Merge co-located POIs within `merge_same_level_pois_atr_tol * ATR` (Class 2 00:35:24)
    a = max(float(atr[brk.break_bar_idx]), 1e-12)
    tol = cfg.merge_same_level_pois_atr_tol * a
    merged: list[POI] = []
    for p in sorted(unique, key=lambda x: x.entry_price, reverse=(brk.direction == Direction.LONG)):
        if merged and abs(p.entry_price - merged[-1].entry_price) <= tol:
            prev = merged[-1]
            # Keep the more protective merged zone while favoring BB if co-located
            prev.zone_low = min(prev.zone_low, p.zone_low)
            prev.zone_high = max(prev.zone_high, p.zone_high)
            prev.body_low = min(prev.body_low, p.body_low)
            prev.body_high = max(prev.body_high, p.body_high)
            if brk.direction == Direction.LONG:
                prev.entry_price = max(prev.entry_price, p.entry_price)
                prev.distal_price = min(prev.distal_price, p.distal_price)
            else:
                prev.entry_price = min(prev.entry_price, p.entry_price)
                prev.distal_price = max(prev.distal_price, p.distal_price)
        else:
            merged.append(p)

    return merged


def _was_mitigated_in_window(
    df: pd.DataFrame,
    poi: POI,
    start_bar: int,
    end_bar: int,
    cfg: StrategyConfig,
) -> tuple[bool, Optional[int]]:
    """Check if `poi` was mitigated strictly AFTER break (`start_bar..end_bar` inclusive).

    Breaker Block mitigation (Class 4 01:54:00 + q12): strictly checks penetration into
    the BB candle BODY on its native timeframe (wick outside body does NOT mitigate).
    """
    if start_bar > end_bar:
        return False, None
    highs = df["high"].to_numpy(dtype=float)
    lows = df["low"].to_numpy(dtype=float)

    for b in range(start_bar, end_bar + 1):
        if poi.poi_type == POIType.BREAKER_BLOCK and cfg.bb_mitigation_mode == "body_only":
            if poi.direction == Direction.LONG and lows[b] <= poi.body_high:
                return True, b
            if poi.direction == Direction.SHORT and highs[b] >= poi.body_low:
                return True, b
        else:
            if poi.direction == Direction.LONG and lows[b] <= poi.entry_price:
                return True, b
            if poi.direction == Direction.SHORT and highs[b] >= poi.entry_price:
                return True, b
    return False, None


def apply_four_rules_poi_selection(
    df: pd.DataFrame,
    candidates: list[POI],
    brk: StructureBreak,
    inducement: Inducement,
    cfg: StrategyConfig,
) -> tuple[Optional[POI], list[POI]]:
    """Apply Tony Iyke's 4 Rules of Picking a POI (Class 2).

    Returns (selected_poi, disqualified_or_unchosen_pois).
    """
    eligible: list[POI] = []
    disqualified: list[POI] = []

    mit_start = brk.break_bar_idx + 1
    mit_end = inducement.confirmed_bar_idx

    for poi in candidates:
        # Rule 2 (c2_02): POI must sit strictly BEYOND Inducement
        if cfg.disqualify_pois_before_inducement:
            if brk.direction == Direction.LONG and poi.entry_price >= inducement.level:
                poi.disqualified_reason = "above_or_at_inducement"
                disqualified.append(poi)
                continue
            if brk.direction == Direction.SHORT and poi.entry_price <= inducement.level:
                poi.disqualified_reason = "below_or_at_inducement"
                disqualified.append(poi)
                continue

        # Rule 3 (c2_05, cb_04): Disqualify POIs mitigated post-break during Inducement formation
        if cfg.disqualify_mitigated_during_idm:
            was_mit, mit_idx = _was_mitigated_in_window(df, poi, mit_start, mit_end, cfg)
            if was_mit:
                poi.mitigated_after_break = True
                poi.mitigated_bar_idx = mit_idx
                poi.disqualified_reason = "mitigated_during_inducement"
                disqualified.append(poi)
                continue

        eligible.append(poi)

    if not eligible:
        return None, disqualified

    # Rule 4: Select the single unmitigated POI CLOSEST to Inducement
    eligible.sort(key=lambda p: abs(inducement.level - p.entry_price))
    selected = eligible[0]
    for other in eligible[1:]:
        other.disqualified_reason = "further_from_inducement"
        disqualified.append(other)

    return selected, disqualified
