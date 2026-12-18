"""Main deterministic Tony Iyke SMC Strategy Engine (strictly zero-lookahead, O(N) fast)."""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from src.config import StrategyConfig
from src.data.resampler import map_htf_indices_to_ltf
from src.strategy.htf_bias import compute_htf_bias_series
from src.strategy.liquidity import (
    compute_approach_impulsiveness,
    detect_trendline_liquidity,
    select_take_profit_target,
)
from src.strategy.poi import apply_four_rules_poi_selection, find_candidate_pois
from src.strategy.structure import detect_inducement_for_break, detect_structure_breaks
from src.strategy.swings import compute_atr, compute_atr_percentile, detect_causal_swings
from src.types import (
    BiasState,
    BreakType,
    Direction,
    LiquidityType,
    StructureBreak,
    TradeSetup,
)


class TonyIykeEngine:
    """Strictly causal Tony Iyke multi-timeframe SMC setup generator."""

    def __init__(self, cfg: StrategyConfig) -> None:
        self.cfg = cfg

    def generate_setups(
        self,
        ltf_df: pd.DataFrame,
        htf_df: Optional[pd.DataFrame] = None,
        symbol: str = "XAUUSD",
        ltf_timeframe: str = "15m",
        htf_timeframe: str = "4H",
        require_htf_bias: bool = True,
        min_rr_floor: float = 1.5,
    ) -> list[TradeSetup]:
        """Run the deterministic strategy strictly bar-by-bar over `ltf_df` in O(N log N)."""
        n = len(ltf_df)
        if n < 20:
            return []

        ltf_atr = compute_atr(ltf_df, period=14)
        ltf_atr_pct = compute_atr_percentile(ltf_atr, window=min(500, max(50, n)))
        ltf_swings = detect_causal_swings(ltf_df, ltf_atr, self.cfg)
        swing_conf_idxs = [s.confirmed_idx for s in ltf_swings]
        ltf_breaks = detect_structure_breaks(ltf_df, ltf_swings, self.cfg)

        htf_states: list[BiasState] = []
        htf_idx_map: Optional[np.ndarray] = None
        if htf_df is not None and len(htf_df) > 0:
            htf_states = compute_htf_bias_series(htf_df, self.cfg, htf_timeframe=htf_timeframe)
            htf_idx_map = map_htf_indices_to_ltf(ltf_df, htf_df).to_numpy(dtype=int)

        breaks_by_bar: dict[int, list[StructureBreak]] = {}
        for b in ltf_breaks:
            breaks_by_bar.setdefault(b.break_bar_idx, []).append(b)

        # Pre-extract all arrays ONCE (eliminates O(N^2) DataFrame conversions inside bar loop!)
        timestamps = ltf_df["timestamp"].tolist()
        opens = ltf_df["open"].to_numpy(dtype=float)
        highs = ltf_df["high"].to_numpy(dtype=float)
        lows = ltf_df["low"].to_numpy(dtype=float)
        closes = ltf_df["close"].to_numpy(dtype=float)
        spreads = ltf_df["spread"].to_numpy(dtype=float)

        waiting_breaks: list[StructureBreak] = []
        resolved_break_ids: set[tuple[int, Direction]] = set()
        setups: list[TradeSetup] = []
        setup_counter = 0

        confirmed_cycle_direction = Direction.NEUTRAL
        confirmed_cycle_target: Optional[float] = None
        empty_bias = BiasState(direction=Direction.NEUTRAL, htf_timeframe=htf_timeframe)

        for i in range(n):
            if htf_idx_map is not None and htf_idx_map[i] >= 0:
                bias = htf_states[int(htf_idx_map[i])]
            else:
                bias = empty_bias

            if confirmed_cycle_direction != Direction.NEUTRAL:
                if bias.direction != confirmed_cycle_direction:
                    confirmed_cycle_direction = Direction.NEUTRAL
                    confirmed_cycle_target = None
                elif confirmed_cycle_target is not None:
                    if confirmed_cycle_direction == Direction.LONG and highs[i] >= confirmed_cycle_target:
                        confirmed_cycle_direction = Direction.NEUTRAL
                        confirmed_cycle_target = None
                    elif confirmed_cycle_direction == Direction.SHORT and lows[i] <= confirmed_cycle_target:
                        confirmed_cycle_direction = Direction.NEUTRAL
                        confirmed_cycle_target = None

            if i in breaks_by_bar:
                for brk in breaks_by_bar[i]:
                    if brk.break_type == BreakType.MSS and brk.direction == bias.direction:
                        confirmed_cycle_direction = bias.direction
                        confirmed_cycle_target = bias.cycle_target
                    waiting_breaks.append(brk)

            if not waiting_breaks:
                continue

            # Immediately drop resolved or stale (>32 bars) breaks
            waiting_breaks = [
                b
                for b in waiting_breaks
                if (i - b.break_bar_idx) <= 32 and (b.break_bar_idx, b.direction) not in resolved_break_ids
            ]

            for brk in waiting_breaks:
                brk_key = (brk.break_bar_idx, brk.direction)

                if require_htf_bias:
                    if bias.direction == Direction.NEUTRAL or brk.direction != bias.direction:
                        continue
                    if (
                        brk.break_type == BreakType.DOUBLE_BOS
                        and confirmed_cycle_direction != bias.direction
                        and not bias.htf_zone_tapped
                    ):
                        continue

                idm = detect_inducement_for_break(
                    ltf_df, brk, max_bar_idx=i, cfg=self.cfg,
                    highs=highs, lows=lows, timestamps=timestamps,
                )
                if idm is None or idm.confirmed_bar_idx != i:
                    continue

                resolved_break_ids.add(brk_key)

                if self.cfg.forbid_countertrend_inside_liquidity and bias.direction != brk.direction:
                    opp_dir = Direction.SHORT if brk.direction == Direction.LONG else Direction.LONG
                    opp_tll = detect_trendline_liquidity(
                        ltf_swings, opp_dir, eval_bar_idx=i, entry_price=float(closes[i]),
                        swing_conf_idxs=swing_conf_idxs,
                    )
                    if opp_tll is not None:
                        continue

                candidates = find_candidate_pois(
                    ltf_df, brk, ltf_swings, ltf_atr, ltf_timeframe, self.cfg,
                    opens=opens, highs=highs, lows=lows, closes=closes,
                    timestamps=timestamps, swing_conf_idxs=swing_conf_idxs,
                )
                selected_poi, disqualified_pois = apply_four_rules_poi_selection(
                    ltf_df, candidates, brk, idm, self.cfg, highs=highs, lows=lows
                )
                if selected_poi is None:
                    continue

                a_i = max(float(ltf_atr[i]), 1e-12)
                spr_i = float(spreads[i])
                sl_buffer = self.cfg.sl_buffer_atr_mult * a_i + spr_i
                entry_price = selected_poi.entry_price

                if brk.direction == Direction.LONG:
                    sl_price = selected_poi.distal_price - sl_buffer
                    if sl_price >= entry_price:
                        continue
                else:
                    sl_price = selected_poi.distal_price + sl_buffer
                    if sl_price <= entry_price:
                        continue

                liq_target = select_take_profit_target(
                    df=ltf_df,
                    swings=ltf_swings,
                    direction=brk.direction,
                    break_bar_idx=brk.break_bar_idx,
                    eval_bar_idx=i,
                    entry_price=entry_price,
                    sl_price=sl_price,
                    htf_cycle_target=bias.cycle_target,
                    atr=a_i,
                    cfg=self.cfg,
                    min_rr_floor=min_rr_floor,
                    highs=highs,
                    lows=lows,
                    swing_conf_idxs=swing_conf_idxs,
                )
                if liq_target is None:
                    continue

                tp_price = liq_target.target_price
                risk_dist = abs(entry_price - sl_price)
                reward_dist = (
                    (tp_price - entry_price)
                    if brk.direction == Direction.LONG
                    else (entry_price - tp_price)
                )
                planned_rr = reward_dist / max(risk_dist, 1e-12)
                if planned_rr < min_rr_floor:
                    continue

                impulsiveness = compute_approach_impulsiveness(
                    ltf_df, brk.origin_bar_idx, i, a_i, highs=highs, lows=lows, closes=closes
                )
                tll_info = detect_trendline_liquidity(
                    ltf_swings, brk.direction, eval_bar_idx=i, entry_price=entry_price,
                    swing_conf_idxs=swing_conf_idxs,
                )

                setup_counter += 1
                bias_snapshot = BiasState(**bias.__dict__)
                bias_snapshot.ltf_mss_confirmed = confirmed_cycle_direction == brk.direction

                setups.append(
                    TradeSetup(
                        setup_id=f"{symbol}_{ltf_timeframe}_{setup_counter:05d}",
                        symbol=symbol,
                        timeframe=ltf_timeframe,
                        direction=brk.direction,
                        created_bar_idx=i,
                        created_at=timestamps[i],
                        structure_break=brk,
                        inducement=idm,
                        selected_poi=selected_poi,
                        disqualified_pois=disqualified_pois,
                        liquidity_target=liq_target,
                        bias_state=bias_snapshot,
                        entry_price=entry_price,
                        stop_loss=sl_price,
                        take_profit=tp_price,
                        planned_rr=float(planned_rr),
                        atr_at_creation=a_i,
                        approach_impulsiveness=impulsiveness,
                        tll_touch_count=tll_info.touch_count if tll_info else 0,
                        tll_r2=tll_info.fit_r2 if tll_info else 0.0,
                        atr_percentile=float(ltf_atr_pct[i]),
                        metadata={
                            "n_candidates": len(candidates),
                            "n_mitigated_skipped": sum(
                                1 for p in disqualified_pois if p.mitigated_after_break
                            ),
                            "idm_distance_atr": abs(idm.level - entry_price) / a_i,
                            "poi_height_atr": abs(selected_poi.zone_high - selected_poi.zone_low) / a_i,
                            "idm_is_single_candle": idm.is_single_candle,
                            "idm_broke_prior_extreme": idm.broke_prior_extreme,
                            "idm_push_ratio": idm.push_ratio,
                            "ob_is_doji": selected_poi.is_doji,
                            "ob_is_three_candle": selected_poi.is_three_candle_ob,
                            "ob_wick_to_body": selected_poi.entry_wick_to_body_ratio,
                            "tp_is_tll": liq_target.liquidity_type == LiquidityType.TRENDLINE,
                        },
                    )
                )

        return setups
