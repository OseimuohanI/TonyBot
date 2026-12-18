# Tony Iyke SMC + Quantitative Fundamentals — Strategy Specification (v1.0 — FROZEN)

> **Purpose:** Single machine-implementable ground truth for Phase 2 (`src/strategy/` and `src/features/`).
> **Sources audited:** All 5 Zoom masterclass sessions (`*.transcript.vtt` + `*newChat.txt`, ~6h 40m), direct visual verification of **36 extracted `.mp4` chart walkthrough frames**, **plus** targeted Colab Whisper `large-v3` Q&A cleanup (`phase1_whisper_qa.md`) and direct audio verification of `q12`. Corrupted Turkish `*.cc.vtt` files were excluded.

---

## 1. Strategy Identity & Scope

- **Trading Style:** Multi-timeframe **Intraday Smart Money Concepts (SMC)** aligned strictly with Higher-Timeframe (**HTF**) directional cycles.
- **Core Instruments (Phase 2–4 initial set):** `XAUUSD` (Gold), `GBPJPY`, `GBPUSD` (extensible via `configs/instruments.yaml` to `NZDCAD`, `EURUSD`).
- **Explicit Exclusions (Do NOT build into core signals):**
  - **No Fair Value Gaps (FVGs) / Imbalances** (explicitly rejected in Class 4 `01:42:47`).
  - **No candlestick-pattern confirmations** like pin bars or rejection wicks at POIs (Class 4 `01:33:14`).
  - **No ultra-low timeframe scalping by default (`3m` explicitly rejected in Class 4):** While Tony confirmed in `q07` that the strategy is fractal down to `1m` when strictly aligned with HTF bias, MT5 Forex/Gold spread-to-SL economics make `1m`/`3m` unviable; primary execution stays on `15m`/`30m`/`45m`/`1H` (with `5m` toggleable via `configs/strategy.yaml` if spread-to-SL passes risk checks).
  - **No session/killzone filters** (Asian/London/NY all permitted; **only rollover / spread hour is blocked**).

---

## 2. Timeframe Hierarchy & Volatility-Adaptive LTF Rule

| Layer | Allowed Timeframes | Role |
| :--- | :--- | :--- |
| **HTF (Directional Bias)** | **`1D`, `4H` strictly** | Establishes directional bias, reversal POIs, and cycle completion target. Never use `< 4H` for macro bias. |
| **LTF (Confirmation & Execution)** | **`15m`, `30m`, `45m`, `1H`** | Executes reversal confirmation (at HTF zone) and daily continuation stacking entries. |

### Volatility-Adaptive LTF Selection
- Compute rolling `ATR(14)` percentile over the last 90 days on `1H`:
  - **High volatility** (`>= 70th` percentile): prefer **`15m` / `30m`** (cleaner internal inducement & tighter structural SL).
  - **Normal volatility** (`30th–70th` percentile): prefer **`15m` / `30m` / `45m`**.
  - **Low volatility** (`<= 30th` percentile): step up to **`45m` / `1H`** to avoid chop.
- **Same-Timeframe Closure Integrity (Class 2 `00:58:08`):** Once MSS/DBOS closes on a chosen LTF (e.g., `15m`), build the inducement and POI on that timeframe; do **not** invalidate a `15m` close merely because `1H`/`4H` only shows a wick. Only check adjacent LTFs if no clean engulfing OB/BB exists on the primary LTF.

---

## 3. Formal Rulebook (Deterministic Engine — Layer 3)

### Rule Group A — HTF Directional Bias (`4H` / `1D`)
Bias is determined **once per HTF cycle** and held strictly one-sided (long-only or short-only) until the HTF cycle target is hit or HTF structure invalidates.

1. **Four Valid HTF Bias Methods (Class 4):**
   - **Method 1 — Uptrend (`HH/HL`):** Identify ascending wick-anchored trendline + recurring HTF pullback zone (OB/Demand, Breaker Block, or Support). Wait for price to tap the HTF zone → confirm **LTF bullish MSS** while at/leaving the HTF zone → set HTF cycle target at **previous HTF High** → **LONG ONLY** until that high is taken out.
   - **Method 2 — Downtrend (`LH/LL`):** Exact inverse. Descending wick-anchored trendline + HTF supply/OB/BB → confirm **LTF bearish MSS** at HTF zone → target **previous HTF Low** → **SHORT ONLY** until that low is taken out.
   - **Method 3 — Ranging (`S/R`):** Horizontal `4H`/`1D` Support and Resistance bounds (visually verified `c4_05` Gold D1 `3,247.40–3,498.95`). At Support, confirm LTF bullish MSS → **LONG ONLY** toward Resistance. At Resistance, confirm LTF bearish MSS → **SHORT ONLY** toward Support.
   - **Method 4 — Direct HTF SMC Setup:** Apply BOS → Inducement → Closest Unmitigated OB/BB directly on `4H`/`1D`. Once tapped, the HTF target (last HTF high/low before POI tap) defines directional bias for days/weeks until reached.
2. **Bias Confirmation Nuance (Class 4 `00:21:20`):** At the HTF zone's first touch, an **LTF MSS alone** is sufficient to confirm directional bias holds (even if the very first bounce didn't offer a clean inducement entry — you simply trade subsequent LTF continuations in that confirmed bias).
3. **Never Enter Blindly on HTF:** Always require LTF structure confirmation (avoids massive 300+ pip Gold SLs).
4. **HTF Invalidation:**
   - A trendline wick/break alone does **not** flip bias if price is simply sweeping deeper to tap an unmitigated HTF OB below the trendline (Class 4 `01:18:13`).
   - True HTF invalidation requires `4H`/`1D` **body close beyond the last major HL/LH** + HTF inducement + opposing HTF POI (or sudden extreme volatility/news breakdown violating major lows → switch state to **FLAT / STAND ASIDE** until clean structure forms).
5. **Post-Target Caution:** Once the previous HTF High/Low is swept (cycle complete), pause intraday continuations and wait for the next HTF pullback zone + fresh LTF confirmation.

---

### Rule Group B — Structural Breaks (MSS vs. Double BOS)
Visually verified across `c1_01`, `c1_02`, `c1_05`, `c2_03`, `c2_07`, `c4_06`, `c4_07`, `cb_02b`:

1. **Level Anchoring & News-Spike Filter:**
   - Swing highs and lows are anchored on **regular candle wick tips** (`high[i]`, `low[i]`).
   - **Anomalous News-Wick Exclusion (`c3_01` Gold Jul 16, `c4_07` GBPJPY Jun 18 `17:00`):** Exclude any single-candle spike wick where `(wick_length > news_wick_atr_threshold * ATR(14))` AND the candle fails to close beyond structure or complete a swing cycle. Use the genuine structural swing high/low that drove the trend leg instead.
   - *Zero-Lookahead Constraint:* A pivot at bar `i` is only known to the engine at bar `i + swing_right_bars` (never earlier).
2. **Market Structure Shift (`MSS`) — Reversals:**
   - *Bullish MSS:* Inside a counter-trend pullback at a bullish HTF zone, a candle **body closes above** (`close > level`) the last downtrend lower-high wick tip (can be an internal reversal LH, verified in `c1_01`, `c1_05`, `cb_02b`).
   - *Bearish MSS:* Exact inverse (`close < last_HL_wick_tip`).
   - *Equal-Extreme Failure Swing:* Valid even if price failed to make a new HH/LL before breaking the last HL/LH (Class 1 Q&A `00:48:52`).
3. **Double Break of Structure (`Double BOS`) — Continuations:**
   - **Single BOS is strictly IGNORED** for continuation entries (Class 1 & 2).
   - **Double BOS** requires a move whose candle **body closes beyond >= 2 prior structural highs (bullish) or lows (bearish)** — either breaking out of a multi-swing range (`c2_03`, `c2_07`) or taking out both the immediate swing and a prior structural high/low (`c4_06`, `cb_03`). Distance between the two broken levels does not matter.

---

### Rule Group C — Inducement (`IDM`)
Visually verified across `c1_05`, `c1_06`, `c1_07`, `c2_03`, `c2_06`, `cb_02b`:

1. **Strict Timing:** Must form **strictly AFTER** the MSS or Double BOS candle closes (`bar_idx > break_bar_idx`). Never mark pullbacks prior to the break.
2. **Multi-Candle OR Single-Candle Inducement:**
   - *Multi-candle pullback (`c1_05`):* First swing low (bullish) / swing high (bearish) formed after the break, anchored on its **wick tip**.
   - *Single-candle / single-wick inducement (`c2_03` Gold 15m `06:45`, `cb_02b` GJ 15m):* Color-agnostic single candle making a counter-move extreme (`low[t] < low[t-1]` for bullish; `high[t] > high[t-1]` for bearish), anchored on its wick tip.
3. **Continuation Validation (80–95% rule, Class 2):** After forming the pullback bar(s), price makes a continuation push breaking the pre-pullback extreme (`high > pre_pullback_high` for bullish; `low < pre_pullback_low` for bearish), locking in the inducement level.
4. **Sweep Requirement:** **Never enter before inducement is swept.** Entry requires price to trade past `idm_level` before (or on the same bar as, `c2_03`) tapping the selected POI. As verified in `c1_06`, inducement may be swept on an earlier leg before a deeper retrace taps the POI.

---

### Rule Group D — Points of Interest (OB vs. BB) & The 4 Selection Rules

#### Candidate POI Definitions
1. **Order Block (`OB`) — Origin Zone:**
   - Located at the origin that launched the MSS or Double BOS leg.
   - **Engulfing Rule (2-Candle OR 3-Candle — verified via `q10`):**
     - *Standard 2-candle:* Bearish candle `t` immediately engulfed by bullish candle `t+1` (Bullish OB), or bullish candle `t` engulfed by bearish candle `t+1` (Bearish OB).
     - *3-candle exception (`q10`):* If candle `t+1` does not engulf `t`, the pattern is still valid if candle `t+2` engulfs **both `t` and `t+1`**.
     - *Doji OB (`c1_08`, `q02`):* A Doji candle at the extreme before displacement is valid — **enter at the midpoint of the Doji body (`(open + close) / 2`)**, with SL placed beyond the opposite extreme wick.
   - **Exact Entry Demarcation (Class 1 + `q02` Wick-vs-Body Rule):**
     - Evaluate **only the entry-facing wick** (`upper_wick` for Bullish OB; `lower_wick` for Bearish OB); ignore the distal wick for entry demarcation.
     - If `entry_wick <= body` (small wick): **Entry = wick tip** (prevents missed entries).
     - If `entry_wick > body` (long wick): **Entry = candle body edge** (tighter SL).
   - **Distal Edge:** Opposite extreme of the OB candle (`low` for Bullish OB; `high` for Bearish OB) — excluding unrelated deeper sweep wicks from earlier bars (`c1_05`).
2. **Breaker Block (`BB`) — Broken Zone (Failed OB / Flipped S&R):**
   - Any opposing structural swing / failed OB that price broke through during the MSS or Double BOS leg.
   - **STRICT BODY-ONLY MARKING (Visually confirmed across `c2_01`–`c2_07`, `cb_02b`, `cb_03`):**
     - Box bounds = `[min(open, close), max(open, close)]` of the broken candle(s), **explicitly ignoring wicks** (wicks protrude outside the box).
     - **Entry:** Proximal edge of the BB body (`max(O,C)` for Bullish BB; `min(O,C)` for Bearish BB).
     - **Mitigation:** Evaluated strictly on the **BB body on its native timeframe** (Class 4 `01:54:00` + `q12` verbatim: *"If the 1-hour breaker block is not mitigated, then it's still valid"* even if `15m` internal BBs were mitigated; a wick brushing outside the body does NOT mitigate the BB).
3. **Co-located Zones:** If two BBs (or a BB + OB) sit within `0.25 * ATR` horizontally, merge them into a single zone (`c2_03`).

#### The 4 Rules of Picking the Valid POI (Sequential Filter)
1. **Rule 1 (Break):** Identify all candidate POIs (every broken BB + origin OB) behind the MSS / Double BOS body close.
2. **Rule 2 (Inducement):** Confirm a valid post-break Inducement (`idm_level`). **Immediately disqualify any POI positioned on the *wrong* side of Inducement** (above `idm_level` for buys; below `idm_level` for sells — visually confirmed in `c2_02`).
3. **Rule 3 (Unmitigated):** Ignore any pre-break touches. Disqualify any candidate POI that price **mitigated *after* the break while forming Inducement** (`c2_05`, `cb_04`).
4. **Rule 4 (Proximity Tie-Breaker):** Among all surviving unmitigated POIs strictly beyond Inducement, **select the single POI closest to `idm_level`**.
   - *Persistence rule:* If price moves far away and forms a second BOS without tapping a valid unmitigated earlier POI, the earlier POI remains valid until mitigated or HTF bias invalidates (`cb_04`, Class 2 `01:13:55`).

---

### Rule Group E — Stop Loss (`SL`) & Take Profit (`TP`)

#### Stop Loss (Visually Verified Tight Structural SL)
- **Placement (`c1_05`, `c2_02`, `c2_04`, `c2_06`, `c2_07`, `cb_03`):**
  - Placed tightly at the **distal edge of the selected POI** — covering the OB candle (or last 2 candles of the BB) + a small calibrated protective buffer (`sl_buffer_atr_mult * ATR(14)` + live spread adjustment for shorts).
  - Do **NOT** place SL past the entire HTF swing extreme (that destroys Tony's high R:R asymmetry).

#### Take Profit — The 4 Liquidity Types (Class 3)
Default intraday execution targets the **nearest unswept Draw on Liquidity (`DOL`)** in the bias direction (optional swing mode targets the full HTF cycle high/low as in `cb_03`):
1. **Trendline Liquidity (`TLL` — ~80% of setups, `c3_01`–`c3_04`, `c3_07`):** Target the **origin (extreme base high/low)** where the opposing trendline began.
2. **Ranging Liquidity (`BSL` / `SSL`, `c3_06` NZDCAD 4H 9.79R):** After MSS + IDM + range sweep into POI, target the **exact opposite range boundary — nowhere further, nowhere before**.
3. **Equal Highs / Equal Lows (`EQH` / `EQL`, `c3_05`):** Target the horizontal sweep level of the equal highs (buys) or equal lows (sells).
4. **Last High / Last Low Before POI Trigger (`c3_07`):** Target the immediate pre-retracement swing high (buys) or swing low (sells) formed before price pulled back into the POI.

#### Anti-Countertrend Rule ("Don't Be Liquidity")
- While an active liquidity draw (`TLL`, `Range`, `EQH/EQL`) remains unswept, **never trade opposing internal POIs enclosed inside that liquidity pool** (`c3_02`–`c3_06`). Clearing liquidity lifts the ban, but does *not* automatically trigger a reversal without a fresh HTF zone + MSS + IDM + POI.

---

## 4. Quantitative Fundamentals & ML Meta-Labeling Features (Layer 4)

Because ~20% of Tony's edge is discretionary quality filtering (approach quality, chop avoidance, news distortion, volatility fit), our Colab-trained ML meta-model receives **every deterministic candidate setup** enriched with structured features:

| Feature Group | Specific Quantitative & SMC Features |
| :--- | :--- |
| **Approach Quality (Class 3 Filter)** | Ratio of pullback bars to ATR distance (`approach_impulsiveness`), number of opposing micro-swings forming a trendline into POI (`tll_touch_count`, `tll_r2_fit`), pullback velocity vs. impulse velocity. |
| **Structure & POI Geometry** | POI type (`OB` vs `BB`), `entry_wick / body` ratio, zone height in ATR units, distance from `idm_level` to POI in ATR, number of disqualified/mitigated BBs skipped, setup type (`Reversal MSS` vs `Continuation DBOS`), HTF bias method (`1–4`) & cycle progress (`% distance to HTF target`). |
| **Quantitative Volatility & Regime** | `ATR(14)` 90-day percentile across `15m`/`1H`/`4H`, ADX / directional efficiency ratio, Bollinger bandwidth compression (range detector), recent abnormal spike count (news turbulence proxy). |
| **Execution & Microstructure Cost** | Estimated spread-to-SL ratio, hours since rollover / weekend open, planned Reward-to-Risk ratio net of spread & slippage, day-of-week & cyclical UTC hour (`sin/cos`). |

### Labeling & Validation Protocol (Zero Leakage)
- **Target Label (Triple-Barrier):** Simulate exact entry fill (Bid/Ask adjusted + slippage) → `y = 1` if TP hit strictly before SL within max hold horizon; `y = 0` if SL hit first or expired underwater; also track realized `R_net` for expectancy-weighted ranking.
- **Validation:** **Purged & Embargoed Walk-Forward Cross-Validation** (time-ordered expanding/rolling windows; purge any training trade whose exit timestamp overlaps the test window start).
- **Acceptance Gate:** `Rules + ML` must beat `Rules-Only` strictly out-of-sample across `XAUUSD`, `GBPJPY`, `GBPUSD` and remain profitable under `1.5x–2.0x` spread/slippage stress tests.

---

## 5. Hard Risk Management Contract (`configs/risk.yaml`)

Enforced independently of the ML model (all values editable in YAML without touching code):
- **Risk per trade:** `0.75%` of current equity (default; suggested `0.5%–1.0%`), dynamically sized from `|entry - sl|` and broker tick value.
- **Hard Kill-Switches:** `3.0%` max daily loss, `6.0%` max weekly loss, `9.0%` max total drawdown from equity high-water mark.
- **Exposure Caps:** Max `3` open trades total, max `1` per symbol (stacking unlocked only when prior position SL is at/beyond breakeven and total open risk `<= 2.0%`), max `2` correlated USD positions (`XAUUSD` + `GBPUSD`).
- **Execution Hygiene:** Hard rollover/spread-hour blackout (`21:45–23:15 UTC` + `60m` after Sunday open), reject if `spread / SL > 15%` or net `R:R < 2.0`.

---

## 6. Resolved Q&A Edge Cases (Whisper Colab Run + Direct Audio Audit — CLOSED)

All 4 remaining edge cases have been resolved and frozen into `configs/strategy.yaml`:

| Clip | Question | Verified Resolution |
| :--- | :--- | :--- |
| `q02_c1_doji_ob_rule.m4a` | Doji OB entry demarcation & SL | Ignore distal wick; for Doji OB enter at **body midpoint** with SL beyond opposite extreme. |
| `q06_c2_idm_completion.m4a` | Inducement continuation break | Breaks pre-pullback extreme **80–95%** of the time (strict default; `idm_push_ratio` exposed to ML). |
| `q07_c2_min_timeframe_1m_5m.m4a` | Are `1m` / `5m` allowed? | Conceptually fractal down to `1m` if HTF-aligned, but primary execution stays `15m`–`1H` for MT5 Forex/Gold spread economics (`5m` optional config). |
| `q08_c3_impulsive_approach.m4a` | Impulsive vs. trendline approach | Verbatim skepticism on huge impulsive approaches; trendline approach provides high-conviction opposing DOL (key ML feature). |
| `q10_c4_ob_3candle_engulfing.m4a` | 2-candle vs. 3-candle OB engulfing | **3-candle engulfing allowed:** if bar `t+1` fails to engulf `t`, bar `t+2` engulfing **both `t` and `t+1`** qualifies as a valid OB. |
| `q11_c4_mtf_wick_mitigation.m4a` | Lokomotive MTF wick Q&A | Student's Zoom network dropped before Tony could hear; no hidden exception. |
| `q12_cb_1h_vs_15m_bb_mitigation.m4a` | 1H BB valid when 15m BBs mitigated? | **Yes — verbatim confirmed:** *"If the 1-hour breaker block is not mitigated, then it's still valid."* Evaluate mitigation strictly on each POI's native timeframe body. |
