"""Order Block (OB), Breaker Block (BB), and Tony Iyke's 4-Rule POI Selection Engine (O(log N) fast)."""

from __future__ import annotations

from bisect import bisect_right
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

    body_top0 = max(o0, c0)
    body_bot0 = min(o0, c0)
    if c1 > o1 and c1 > body_top0 and o1 <= body_top0:
        return True, False, doji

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
    opens: Optional[np.ndarray] = None,
    highs: Optional[np.ndarray] = None,
    lows: Optional[np.ndarray] = None,
    closes: Optional[np.ndarray] = None,
    timestamps: Optional[list] = None,
) -> POI:
    """Construct an Order Block POI using Tony Iyke's exact entry-facing wick-vs-body rule."""
    o = float(opens[idx] if opens is not None else df["open"].iloc[idx])
    h = float(highs[idx] if highs is not None else df["high"].iloc[idx])
    l = float(lows[idx] if lows is not None else df["low"].iloc[idx])
    c = float(closes[idx] if closes is not None else df["close"].iloc[idx])
    ts = timestamps[idx] if timestamps is not None else df["timestamp"].iloc[idx]

    body_low = min(o, c)
    body_high = max(o, c)
    body = max(body_high - body_low, 1e-12)

    if direction == Direction.LONG:
        entry_wick = max(0.0, h - body_high)
        wick_ratio = entry_wick / body
        if is_doji and cfg.ob_doji_entry_mode == "body_midpoint":
            entry_price = 0.5 * (o + c)
        elif wick_ratio <= cfg.ob_long_wick_ratio_threshold:
            entry_price = h
        else:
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
    opens: Optional[np.ndarray] = None,
    highs: Optional[np.ndarray] = None,
    lows: Optional[np.ndarray] = None,
    closes: Optional[np.ndarray] = None,
    timestamps: Optional[list] = None,
) -> POI:
    """Construct a Breaker Block POI:
    - Entry & Mitigation zone: STRICTLY BODY-ONLY [min(O,C), max(O,C)] (c2_01..c2_07, q12).
    - Stop Loss anchor (`distal_price`): Full wick extreme of the last 1-2 BB candles
      (visually verified in c2_04 Gold 45m & cb_03 GBPJPY 15m so SL isn't clipped by the BB's own wick).
    """
    o = float(opens[idx] if opens is not None else df["open"].iloc[idx])
    h = float(highs[idx] if highs is not None else df["high"].iloc[idx])
    l = float(lows[idx] if lows is not None else df["low"].iloc[idx])
    c = float(closes[idx] if closes is not None else df["close"].iloc[idx])
    ts = timestamps[idx] if timestamps is not None else df["timestamp"].iloc[idx]

    body_low = min(o, c)
    body_high = max(o, c)
    wick_low = l
    wick_high = h

    lookback = max(1, cfg.sl_bb_lookback_candles)
    start_idx = max(0, idx - (lookback - 1))
    cluster_body_low = body_low
    cluster_body_high = body_high
    if idx > 0 and lookback >= 2:
        prev_o = float(opens[idx - 1] if opens is not None else df["open"].iloc[idx - 1])
        prev_h = float(highs[idx - 1] if highs is not None else df["high"].iloc[idx - 1])
        prev_l = float(lows[idx - 1] if lows is not None else df["low"].iloc[idx - 1])
        prev_c = float(closes[idx - 1] if closes is not None else df["close"].iloc[idx - 1])
        prev_bl, prev_bh = min(prev_o, prev_c), max(prev_o, prev_c)
        if prev_bh >= body_low and prev_bl <= body_high:
            cluster_body_low = min(body_low, prev_bl)
            cluster_body_high = max(body_high, prev_bh)
            wick_low = min(wick_low, prev_l)
            wick_high = max(wick_high, prev_h)

    if direction == Direction.LONG:
        entry_price = cluster_body_high
        distal_price = wick_low
    else:
        entry_price = cluster_body_low
        distal_price = wick_high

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
    opens: Optional[np.ndarray] = None,
    highs: Optional[np.ndarray] = None,
    lows: Optional[np.ndarray] = None,
    closes: Optional[np.ndarray] = None,
    timestamps: Optional[list] = None,
    swing_conf_idxs: Optional[list[int]] = None,
) -> list[POI]:
    """Rule 1: Gather all candidate POIs (Origin OB + every broken Breaker Block) in O(log N)."""
    o_arr = opens if opens is not None else df["open"].to_numpy(dtype=float)
    h_arr = highs if highs is not None else df["high"].to_numpy(dtype=float)
    l_arr = lows if lows is not None else df["low"].to_numpy(dtype=float)
    c_arr = closes if closes is not None else df["close"].to_numpy(dtype=float)

    candidates: list[POI] = []
    start_search = max(0, brk.origin_bar_idx - 2)
    end_search = min(brk.break_bar_idx, len(o_arr) - 1)

    # 1. Origin OB
    ob_found: Optional[POI] = None
    for idx in range(start_search, end_search):
        if brk.direction == Direction.LONG:
            ok, is_3c, is_doji = _is_bullish_ob_at(o_arr, h_arr, l_arr, c_arr, idx, end_search, cfg)
        else:
            ok, is_3c, is_doji = _is_bearish_ob_at(o_arr, h_arr, l_arr, c_arr, idx, end_search, cfg)
        if ok:
            cand = build_order_block(
                df, idx, brk.direction, timeframe, cfg, is_3c, is_doji,
                opens=o_arr, highs=h_arr, lows=l_arr, closes=c_arr, timestamps=timestamps,
            )
            if ob_found is None:
                ob_found = cand
            elif brk.direction == Direction.LONG and cand.distal_price < ob_found.distal_price:
                ob_found = cand
            elif brk.direction == Direction.SHORT and cand.distal_price > ob_found.distal_price:
                ob_found = cand
    if ob_found is not None:
        candidates.append(ob_found)

    # 2. Breaker Blocks: strictly scoped to the ACTUAL broken swings of THIS structural leg
    # (Phase 2 visual audit fix: never reach 60 bars back before the earliest broken swing!)
    broken_indices = set(brk.swing_indices_broken)
    break_close = float(c_arr[brk.break_bar_idx])
    earliest_broken = min(broken_indices) if broken_indices else brk.origin_bar_idx
    min_bar = max(0, min(earliest_broken, brk.origin_bar_idx))

    if swing_conf_idxs is not None:
        hi_pos = bisect_right(swing_conf_idxs, brk.break_bar_idx)
    else:
        hi_pos = len(swings)

    for k in range(hi_pos - 1, -1, -1):
        sw = swings[k]
        if sw.confirmed_idx > brk.break_bar_idx:
            continue
        if sw.bar_idx < min_bar and sw.bar_idx not in broken_indices:
            if sw.confirmed_idx < min_bar:
                break
            continue
        if sw.is_news_spike:
            continue
        is_broken_swing = sw.bar_idx in broken_indices
        # Only include swings actually broken by this move (or intermediate opposing swings on this leg)
        in_leg = sw.bar_idx >= earliest_broken and sw.bar_idx < brk.break_bar_idx
        if brk.direction == Direction.LONG and sw.kind == "HIGH":
            if is_broken_swing or (in_leg and brk.origin_price < sw.price < break_close):
                candidates.append(
                    build_breaker_block(
                        df, sw.bar_idx, Direction.LONG, timeframe, cfg,
                        opens=o_arr, highs=h_arr, lows=l_arr, closes=c_arr, timestamps=timestamps,
                    )
                )
        elif brk.direction == Direction.SHORT and sw.kind == "LOW":
            if is_broken_swing or (in_leg and break_close < sw.price < brk.origin_price):
                candidates.append(
                    build_breaker_block(
                        df, sw.bar_idx, Direction.SHORT, timeframe, cfg,
                        opens=o_arr, highs=h_arr, lows=l_arr, closes=c_arr, timestamps=timestamps,
                    )
                )

    seen: set[tuple[int, POIType]] = set()
    unique: list[POI] = []
    for p in candidates:
        key = (p.origin_bar_idx, p.poi_type)
        if key not in seen:
            seen.add(key)
            unique.append(p)

    a = max(float(atr[brk.break_bar_idx]), 1e-12)
    tol = cfg.merge_same_level_pois_atr_tol * a
    merged: list[POI] = []
    for p in sorted(unique, key=lambda x: x.entry_price, reverse=(brk.direction == Direction.LONG)):
        if merged and abs(p.entry_price - merged[-1].entry_price) <= tol:
            prev = merged[-1]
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
    highs: Optional[np.ndarray] = None,
    lows: Optional[np.ndarray] = None,
) -> tuple[bool, Optional[int]]:
    if start_bar > end_bar:
        return False, None
    h_arr = highs if highs is not None else df["high"].to_numpy(dtype=float)
    l_arr = lows if lows is not None else df["low"].to_numpy(dtype=float)

    for b in range(start_bar, end_bar + 1):
        if poi.poi_type == POIType.BREAKER_BLOCK and cfg.bb_mitigation_mode == "body_only":
            if poi.direction == Direction.LONG and l_arr[b] <= poi.body_high:
                return True, b
            if poi.direction == Direction.SHORT and h_arr[b] >= poi.body_low:
                return True, b
        else:
            if poi.direction == Direction.LONG and l_arr[b] <= poi.entry_price:
                return True, b
            if poi.direction == Direction.SHORT and h_arr[b] >= poi.entry_price:
                return True, b
    return False, None


def apply_four_rules_poi_selection(
    df: pd.DataFrame,
    candidates: list[POI],
    brk: StructureBreak,
    inducement: Inducement,
    cfg: StrategyConfig,
    highs: Optional[np.ndarray] = None,
    lows: Optional[np.ndarray] = None,
) -> tuple[Optional[POI], list[POI]]:
    """Apply Tony Iyke's 4 Rules of Picking a POI (Class 2)."""
    eligible: list[POI] = []
    disqualified: list[POI] = []

    mit_start = brk.break_bar_idx + 1
    mit_end = inducement.confirmed_bar_idx

    for poi in candidates:
        if cfg.disqualify_pois_before_inducement:
            if brk.direction == Direction.LONG and poi.entry_price >= inducement.level:
                poi.disqualified_reason = "above_or_at_inducement"
                disqualified.append(poi)
                continue
            if brk.direction == Direction.SHORT and poi.entry_price <= inducement.level:
                poi.disqualified_reason = "below_or_at_inducement"
                disqualified.append(poi)
                continue

        if cfg.disqualify_mitigated_during_idm:
            was_mit, mit_idx = _was_mitigated_in_window(
                df, poi, mit_start, mit_end, cfg, highs=highs, lows=lows
            )
            if was_mit:
                poi.mitigated_after_break = True
                poi.mitigated_bar_idx = mit_idx
                poi.disqualified_reason = "mitigated_during_inducement"
                disqualified.append(poi)
                continue

        eligible.append(poi)

    if not eligible:
        return None, disqualified

    eligible.sort(key=lambda p: abs(inducement.level - p.entry_price))
    selected = eligible[0]
    for other in eligible[1:]:
        other.disqualified_reason = "further_from_inducement"
        disqualified.append(other)

    return selected, disqualified
