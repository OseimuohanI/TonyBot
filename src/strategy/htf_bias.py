"""Higher Timeframe (4H / 1D) Directional Bias Engine (Class 4 & June Bonus).

Implements all 4 Tony Iyke HTF directional bias methods strictly causally on 4H/1D closed bars:
  1. Uptrend (HH/HL + ascending wick trendline / OB-BB bounce) -> Target: prior HTF High
  2. Downtrend (LH/LL + descending wick trendline / OB-BB bounce) -> Target: prior HTF Low
  3. Ranging (Horizontal Support <-> Resistance) -> Target: opposite range boundary
  4. Direct HTF SMC Setup (HTF MSS/DBOS + Inducement + unmitigated OB/BB)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import StrategyConfig
from src.strategy.liquidity import _fit_trendline_r2
from src.strategy.poi import apply_four_rules_poi_selection, find_candidate_pois
from src.strategy.structure import detect_inducement_for_break, detect_structure_breaks
from src.strategy.swings import compute_atr, detect_causal_swings
from src.types import BiasMethod, BiasState, Direction, SwingPoint


def compute_htf_bias_series(
    htf_df: pd.DataFrame,
    cfg: StrategyConfig,
    htf_timeframe: str = "4H",
) -> list[BiasState]:
    """Compute a strictly causal `BiasState` for every closed HTF bar `0..len(htf_df)-1`.

    Bar `h` uses ONLY information available at or before bar `h`'s close.
    """
    n = len(htf_df)
    if n == 0:
        return []

    atr = compute_atr(htf_df, period=14)
    swings = detect_causal_swings(htf_df, atr, cfg)
    htf_breaks = detect_structure_breaks(htf_df, swings, cfg)

    swings_by_conf: dict[int, list[SwingPoint]] = {}
    for s in swings:
        if s.is_news_spike and cfg.exclude_news_manipulation_wicks:
            continue
        swings_by_conf.setdefault(s.confirmed_idx, []).append(s)

    breaks_by_bar: dict[int, list] = {}
    for b in htf_breaks:
        breaks_by_bar.setdefault(b.break_bar_idx, []).append(b)

    highs_arr = htf_df["high"].to_numpy(dtype=float)
    lows_arr = htf_df["low"].to_numpy(dtype=float)
    closes_arr = htf_df["close"].to_numpy(dtype=float)
    timestamps = htf_df["timestamp"].tolist()

    conf_highs: list[SwingPoint] = []
    conf_lows: list[SwingPoint] = []
    recent_breaks: list = []

    states: list[BiasState] = []
    active_htf_smc_state: BiasState | None = None

    for h in range(n):
        if h in swings_by_conf:
            for s in swings_by_conf[h]:
                if s.kind == "HIGH":
                    conf_highs.append(s)
                else:
                    conf_lows.append(s)
        if h in breaks_by_bar:
            recent_breaks.extend(breaks_by_bar[h])
            recent_breaks = recent_breaks[-6:]

        a = max(float(atr[h]), 1e-12)
        c = float(closes_arr[h])
        hi = float(highs_arr[h])
        lo = float(lows_arr[h])

        # Check Method 4 (Direct HTF SMC setup) invalidation or completion if active
        if active_htf_smc_state is not None:
            if active_htf_smc_state.direction == Direction.LONG:
                if (
                    active_htf_smc_state.cycle_target is not None
                    and hi >= active_htf_smc_state.cycle_target
                ) or (
                    active_htf_smc_state.invalidation_level is not None
                    and c < active_htf_smc_state.invalidation_level
                ):
                    active_htf_smc_state = None
            elif active_htf_smc_state.direction == Direction.SHORT:
                if (
                    active_htf_smc_state.cycle_target is not None
                    and lo <= active_htf_smc_state.cycle_target
                ) or (
                    active_htf_smc_state.invalidation_level is not None
                    and c > active_htf_smc_state.invalidation_level
                ):
                    active_htf_smc_state = None

        # Check if a fresh Method 4 HTF POI got tapped at bar `h`
        if active_htf_smc_state is None and recent_breaks:
            for brk in reversed(recent_breaks):
                if h - brk.break_bar_idx > 40:
                    continue
                idm = detect_inducement_for_break(htf_df, brk, h, cfg, max_wait_bars=20)
                if idm is None or idm.confirmed_bar_idx >= h:
                    continue
                cands = find_candidate_pois(htf_df, brk, swings, atr, htf_timeframe, cfg)
                sel, _ = apply_four_rules_poi_selection(htf_df, cands, brk, idm, cfg)
                if sel is None:
                    continue
                tapped = (
                    (brk.direction == Direction.LONG and lo <= sel.entry_price and c > sel.distal_price)
                    or (brk.direction == Direction.SHORT and hi >= sel.entry_price and c < sel.distal_price)
                )
                if tapped:
                    target = (
                        float(np.max(highs_arr[brk.break_bar_idx : h + 1]))
                        if brk.direction == Direction.LONG
                        else float(np.min(lows_arr[brk.break_bar_idx : h + 1]))
                    )
                    active_htf_smc_state = BiasState(
                        direction=brk.direction,
                        method=BiasMethod.HTF_DIRECT_SMC,
                        htf_timeframe=htf_timeframe,
                        cycle_target=target,
                        htf_zone_low=sel.zone_low,
                        htf_zone_high=sel.zone_high,
                        htf_zone_tapped=True,
                        ltf_mss_confirmed=False,
                        confirmed_at=timestamps[h],
                        invalidation_level=sel.distal_price,
                    )
                    break

        if active_htf_smc_state is not None:
            st = BiasState(**active_htf_smc_state.__dict__)
            if st.htf_zone_high is not None and st.cycle_target is not None:
                denom = max(abs(st.cycle_target - st.htf_zone_high), 1e-12)
                st.cycle_progress_pct = float(
                    np.clip(abs(c - st.htf_zone_high) / denom, 0.0, 1.5)
                )
            states.append(st)
            continue

        # Methods 1–3 require at least 2 confirmed HTF highs and 2 confirmed HTF lows
        if len(conf_highs) < 2 or len(conf_lows) < 2:
            states.append(BiasState(direction=Direction.NEUTRAL, method=BiasMethod.NONE, htf_timeframe=htf_timeframe))
            continue

        h1, h2 = conf_highs[-2], conf_highs[-1]
        l1, l2 = conf_lows[-2], conf_lows[-1]

        # Check Method 3: Ranging S/R (both highs & lows horizontally bounded within 0.85 * HTF ATR)
        is_range = abs(h2.price - h1.price) <= 0.85 * a and abs(l2.price - l1.price) <= 0.85 * a
        if is_range and (max(h1.price, h2.price) - min(l1.price, l2.price)) >= 1.5 * a:
            r_high = max(h1.price, h2.price)
            r_low = min(l1.price, l2.price)
            mid = 0.5 * (r_high + r_low)
            if c <= mid:
                # Near support -> bullish range bias targeting resistance
                zone_hi = r_low + 0.6 * a
                states.append(
                    BiasState(
                        direction=Direction.LONG,
                        method=BiasMethod.RANGE_SR,
                        htf_timeframe=htf_timeframe,
                        cycle_target=r_high,
                        htf_zone_low=r_low - 0.3 * a,
                        htf_zone_high=zone_hi,
                        htf_zone_tapped=bool(lo <= zone_hi),
                        invalidation_level=r_low - 0.8 * a,
                        cycle_progress_pct=float(np.clip((c - r_low) / max(r_high - r_low, 1e-12), 0.0, 1.0)),
                    )
                )
            else:
                # Near resistance -> bearish range bias targeting support
                zone_lo = r_high - 0.6 * a
                states.append(
                    BiasState(
                        direction=Direction.SHORT,
                        method=BiasMethod.RANGE_SR,
                        htf_timeframe=htf_timeframe,
                        cycle_target=r_low,
                        htf_zone_low=zone_lo,
                        htf_zone_high=r_high + 0.3 * a,
                        htf_zone_tapped=bool(hi >= zone_lo),
                        invalidation_level=r_high + 0.8 * a,
                        cycle_progress_pct=float(np.clip((r_high - c) / max(r_high - r_low, 1e-12), 0.0, 1.0)),
                    )
                )
            continue

        # Method 1: Uptrend (HH + HL, or unbroken close above last HL after HH)
        if h2.price > h1.price and l2.price > l1.price and c > l2.price:
            recent_lows = conf_lows[-3:]
            slope, _ = _fit_trendline_r2(
                np.array([s.bar_idx for s in recent_lows], dtype=float),
                np.array([s.price for s in recent_lows], dtype=float),
            )
            # Project ascending wick trendline to bar `h` for pullback zone confluence
            tl_proj = l2.price + max(0.0, slope) * (h - l2.bar_idx)
            zone_lo = min(l2.price, tl_proj) - 0.35 * a
            zone_hi = max(l2.price, tl_proj) + 0.65 * a
            progress = float(np.clip((c - l2.price) / max(h2.price - l2.price, 1e-12), 0.0, 1.5))
            states.append(
                BiasState(
                    direction=Direction.LONG,
                    method=BiasMethod.UPTREND_TL,
                    htf_timeframe=htf_timeframe,
                    cycle_target=h2.price,
                    htf_zone_low=zone_lo,
                    htf_zone_high=zone_hi,
                    htf_zone_tapped=bool(lo <= zone_hi),
                    invalidation_level=l2.price,
                    cycle_progress_pct=progress,
                    trendline_slope=slope,
                )
            )
            continue

        # Method 2: Downtrend (LH + LL, and unbroken close below last LH)
        if h2.price < h1.price and l2.price < l1.price and c < h2.price:
            recent_highs = conf_highs[-3:]
            slope, _ = _fit_trendline_r2(
                np.array([s.bar_idx for s in recent_highs], dtype=float),
                np.array([s.price for s in recent_highs], dtype=float),
            )
            tl_proj = h2.price + min(0.0, slope) * (h - h2.bar_idx)
            zone_lo = min(h2.price, tl_proj) - 0.65 * a
            zone_hi = max(h2.price, tl_proj) + 0.35 * a
            progress = float(np.clip((h2.price - c) / max(h2.price - l2.price, 1e-12), 0.0, 1.5))
            states.append(
                BiasState(
                    direction=Direction.SHORT,
                    method=BiasMethod.DOWNTREND_TL,
                    htf_timeframe=htf_timeframe,
                    cycle_target=l2.price,
                    htf_zone_low=zone_lo,
                    htf_zone_high=zone_hi,
                    htf_zone_tapped=bool(hi >= zone_lo),
                    invalidation_level=h2.price,
                    cycle_progress_pct=progress,
                    trendline_slope=slope,
                )
            )
            continue

        # Fallback: check most recent HTF structural break direction if swings are transitional
        if h2.price > h1.price and c > l2.price:
            states.append(
                BiasState(
                    direction=Direction.LONG,
                    method=BiasMethod.UPTREND_TL,
                    htf_timeframe=htf_timeframe,
                    cycle_target=h2.price,
                    htf_zone_low=l2.price - 0.3 * a,
                    htf_zone_high=l2.price + 0.6 * a,
                    htf_zone_tapped=bool(lo <= l2.price + 0.6 * a),
                    invalidation_level=l2.price,
                )
            )
        elif l2.price < l1.price and c < h2.price:
            states.append(
                BiasState(
                    direction=Direction.SHORT,
                    method=BiasMethod.DOWNTREND_TL,
                    htf_timeframe=htf_timeframe,
                    cycle_target=l2.price,
                    htf_zone_low=h2.price - 0.6 * a,
                    htf_zone_high=h2.price + 0.3 * a,
                    htf_zone_tapped=bool(hi >= h2.price - 0.6 * a),
                    invalidation_level=h2.price,
                )
            )
        else:
            states.append(BiasState(direction=Direction.NEUTRAL, method=BiasMethod.NONE, htf_timeframe=htf_timeframe))

    return states
