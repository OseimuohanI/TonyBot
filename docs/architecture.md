# Tony Iyke Hybrid Trading Bot — Architecture & Process Blueprint

> [!NOTE]
> **Status:** Approved & Frozen (Phase 0 complete). Proceeding into **Phase 1: Strategy Formalization & Ground Truth**.

---

## 1. Agreed Decisions Summary

| Dimension | Agreed Choice |
| :--- | :--- |
| **Bot Intelligence** | **Hybrid:** Deterministic Tony Iyke SMC structural engine + Colab-trained ML meta-model (setup scoring & filtering) |
| **Target Markets & Broker** | **Forex & Gold** (starting core: `XAUUSD`, `GBPJPY`, `GBPUSD`; extensible to `NZDCAD`, `EURUSD`, etc.) via **MetaTrader 5 (MT5)** |
| **Trading Fundamentals Scope** | **Quantitative & technical fundamentals:** market structure, volatility/ATR regimes, risk/drawdown math, realistic spread & slippage modeling |
| **Dev & Training Workflow** | **GitHub** (versioned Python code & notebooks) + **Google Drive** (datasets, chart frames, model artifacts) + **Google Colab** (GPU training & walk-forward evaluation) |

---

## 2. End-to-End System Architecture

```mermaid
flowchart TD
    subgraph P1["Phase 1: Knowledge Grounding (Local + Colab)"]
        V["5 Zoom Sessions (.transcript.vtt + chat + .mp4 + .m4a)"]
        FF["Local ffmpeg Keyframe Extraction (~40 chart markups)"]
        WH["Colab Targeted Whisper (10-15 garbled Q&A clips)"]
        SPEC["Frozen strategy_spec.md (Exact Rules + Edge Cases)"]
        V --> FF --> SPEC
        V --> WH --> SPEC
    end

    subgraph P2["Phase 2-3: Research & Training Loop (GitHub + Colab + Drive)"]
        GH["GitHub Repo (src/, tests/, notebooks/, configs/)"]
        GD["Google Drive (raw OHLCV, parquet features, model bundles)"]
        DATA["MTF OHLCV + Spread Pipeline (15m, 30m, 1H, 4H, 1D)"]
        ENG["Deterministic Tony Iyke Structural Engine"]
        FEAT["Quant Fundamentals + SMC Feature Builder"]
        ML["Colab Purged Walk-Forward ML Meta-Model"]
        EVAL["Out-of-Sample + Spread/Slippage Stress Tests"]

        GH --> DATA
        GD --> DATA
        SPEC --> ENG
        DATA --> ENG
        ENG --> FEAT
        DATA --> FEAT
        FEAT --> ML
        ML --> EVAL
        EVAL --> GD
    end

    subgraph P4["Phase 4: Execution & Safety Loop (MT5 Demo -> Live)"]
        FEED["Live MT5 Bar & Spread Feed"]
        INF["Frozen Structural Engine + Exported ML Model"]
        RISK["Hard Risk Guardrails & Spread/Rollover Blocker"]
        EXEC["MT5 Execution Adapter (Windows VPS or Bridge)"]
        MON["Trade Journal, Chart Snapshots & Parity Logs"]

        GD --> INF
        FEED --> INF
        INF --> RISK
        RISK --> EXEC
        EXEC --> MON
    end
```

---

## 3. Core Architectural Layers

### Layer 1 — Strategy & Fundamentals Ground Truth (`strategy_spec.md`)
Before any detector is coded, every visual and verbal ambiguity in the masterclass is resolved and frozen:
- **Source hygiene:** Ignore corrupted `*.cc.vtt` files (Turkish Zoom caption bug); use `*.transcript.vtt` + `*newChat.txt`.
- **Visual verification (Local `ffmpeg`):** Extract ~35–45 key chart frames from the `.mp4` files (e.g., GBPJPY 5-trade stacking, Gold 1:25 BB sell, NZDCAD 4H range liquidity, OB wick-vs-body demarcation, Doji OB, single-candle inducement) to verify exact candle-body vs. wick markings and SL buffers.
- **Targeted audio cleanup (Colab Whisper `large-v3`):** Re-transcribe only the ~10–15 garbled Q&A segments (e.g., minimum `1m`/`5m` floor, missing 1H-vs-15m mitigation answer, 3-candle OB engulfing nuance) rather than re-processing all 6h 40m.

### Layer 2 — Multi-Timeframe Data & Quant Fundamentals Pipeline
- **Timeframes:** `15m`, `30m`, `45m` (resampled from `15m`), `1H`, `4H`, `1D` — strictly aligned to bar-close timestamps (no partial-candle lookahead).
- **Historical Data Strategy:**
  - *Primary (preferred for parity):* Multi-year M1/M15 OHLCV + real spread history exported from your target **MT5 broker**.
  - *R&D Bootstrap (if broker history is short):* High-fidelity **Dukascopy** historical bid/ask bars (3–5+ years) for initial Colab training, followed by broker-candle calibration & validation before Demo deployment.
- **Quantitative Fundamentals Computed Per Bar:**
  - Volatility regime: ATR(14), ATR percentile vs. rolling 90-day distribution, candle range expansion, realized volatility (drives volatility-adaptive LTF selection `15m` vs. `30m`/`45m`/`1H`).
  - Market regime: trend persistence, swing efficiency, consolidation compression ratio.
  - Execution realism: time-of-day spread curve, rollover/spread-hour indicator, dynamic spread-to-SL ratio.

### Layer 3 — Deterministic Tony Iyke Structural Engine (`src/strategy/`)
Pure, testable, zero-lookahead Python modules implementing the masterclass verbatim:
1. **HTF Directional Bias (`4H` / `1D` only):** Tracks market regime (Uptrend HH/HL, Downtrend LH/LL, Range S/R, and HTF BOS+IDM+POI), active HTF reversal POIs, and the horizontal cycle target. Blocks counter-trend trades until the HTF cycle completes or invalidates.
2. **LTF Structural Break Detector (`15m`–`1H`):** Detects candle-body-close **MSS** (reversals, including equal-high/low failure swings) and **Double BOS** (continuations; ignores Single BOS), with a news-spike outlier filter for uncompleted manipulation wicks.
3. **Inducement Detector:** Identifies the first valid pullback (single-candle or multi-candle, color-agnostic) formed strictly *after* MSS/DBOS closure, plus continuation-break validation.
4. **4-Rule POI Selector:** Maps candidate **2-candle Engulfing OBs** (wick-vs-body entry demarcation rule) and **Breaker Blocks** (body-only marking & mitigation), disqualifies any POI touched *after* MSS/DBOS during inducement formation, and selects the single unmitigated POI closest to inducement.
5. **4-Type Liquidity TP & Structural SL Engine:** Maps nearest Draw on Liquidity (Trendline Liquidity, EQH/EQL, Ranging BSL/SSL, Last High/Low before POI), enforces the *"don't be liquidity"* ban on internal counter-trend POIs, and places SL behind the OB or last 2 BB candles plus a calibrated spread/volatility buffer.

### Layer 4 — ML Meta-Labeling Layer (Trained on Google Colab)
Instead of asking an ML model to predict raw price direction (high noise, extreme overfitting), we use **Meta-Labeling**:
- **What the deterministic engine proposes:** Every valid Tony Iyke candidate setup `(direction, entry, SL, TP, timeframe)`.
- **What the ML model predicts:** `P(setup reaches TP before SL net of spread & slippage)` + expected R-multiple.
- **Features fed to the model:**
  - *Tony's discretionary cues:* Approach impulsiveness vs. trendline-approach score, inducement cleanliness/depth, distance to HTF POI and nearest DOL, OB wick-to-body ratio, number of mitigated POIs skipped, alignment across `15m`/`30m`/`1H`/`4H`.
  - *Quant fundamentals:* Volatility percentile, session liquidity/spread ratio, HTF trend age/exhaustion, recent swing noise/chop index.
- **Model Family:** Start with **LightGBM / XGBoost** (fast, strong on tabular features, SHAP-explainable so we can inspect *why* setups are accepted/rejected), optionally benchmarked against a lightweight **PyTorch temporal sequence encoder** (1D-CNN/GRU on the pre-entry candle window) on Colab GPU — kept *only* if it beats gradient boosting out-of-sample.
- **Anti-Overfitting Protocol (Non-Negotiable):**
  - **Strict Purged & Embargoed Walk-Forward Validation** (train on past years -> validate on next unseen window -> roll forward; purge overlapping open trades between train/test boundaries).
  - **Zero lookahead unit tests** (shuffling future bars must not alter past signals or features by a single bit).
  - **Realistic execution simulation:** Bid/Ask spread (entries on Ask for buys, SL/TP on Bid/Ask appropriately), variable rollover spread widening, and configurable slippage.

### Layer 5 — Hard Risk Guardrails & MT5 Execution Bridge
The ML model **cannot** override risk limits. Every trade passes through a deterministic `RiskManager`:
- **Position Sizing:** Fixed fractional risk per trade (default proposal: **0.5%–1.0%** of account equity, computed from exact entry-to-SL distance and broker tick value).
- **Drawdown Kill-Switches:** Auto-halt trading if daily loss hits **3.0%** or cumulative equity drawdown hits **8%–10%**.
- **Exposure Caps:** Max concurrent open positions (default: **3 total**, max **1 per symbol** unless prior position is moved to breakeven/risk-free to support Tony's stacking safely).
- **Execution Filters:** Hard block during **rollover / spread hour** (21:45–23:15 UTC) and whenever live spread exceeds `max_spread_to_sl_ratio` (e.g., > 15% of SL distance).

> [!WARNING]
> **Important macOS + MetaTrader 5 Architectural Note:**
> The official `MetaTrader5` Python library runs **only on Windows** (it talks directly to the Windows MT5 terminal via local IPC). Because you are on macOS, our `BrokerAdapter` interface will keep the bot 100% OS-agnostic while supporting two clean MT5 deployment options for Phase 4:
> 1. **Windows VPS (Recommended for 24/5 live/demo execution):** Run the MT5 terminal + lightweight Python bot directly on a small Windows VPS using native `MetaTrader5` — lowest latency, zero bridge dependencies, and stays online when your Mac sleeps.
> 2. **Remote Bridge from macOS (MetaApi or MQL5 Socket EA):** Run the Python bot locally on your Mac while sending orders to an MT5 account via MetaApi REST/WebSocket or a lightweight MQL5 EA running inside MT5.

---

## 4. Repository, Google Drive & Colab Layout

Large media files (`*.mp4`, `*.m4a`) and gigabytes of candle data **stay out of GitHub**.

```text
tony-iyke-bot/                     # GitHub Repo (clean code + notebooks only)
├── docs/
│   ├── architecture.md
│   └── strategy_spec.md           # Frozen Tony Iyke rules + visual ground truth
├── configs/
│   ├── instruments.yaml           # XAUUSD, GBPJPY, GBPUSD specs, pip values, sessions
│   ├── strategy.yaml              # Structural thresholds & LTF mapping
│   └── risk.yaml                  # Risk %, daily/max DD caps, spread limits
├── src/
│   ├── data/                      # MT5 / Dukascopy loaders, MTF resampler, spread model
│   ├── strategy/                  # HTF bias, MSS/DBOS, inducement, 4-rule POI, TP/SL
│   ├── features/                  # Quant fundamentals + SMC feature engineering
│   ├── backtest/                  # Event-driven bid/ask simulator + metrics + charts
│   ├── ml/                        # Triple-barrier labeling, purged WF-CV, LightGBM/PyTorch
│   ├── risk/                      # Position sizing, drawdown kill-switch, spread guard
│   └── execution/                 # BrokerAdapter base + MT5 native/bridge implementations
├── notebooks/                     # Reproducible Google Colab notebooks
│   ├── 01_whisper_qa_cleanup.ipynb
│   ├── 02_data_and_visual_parity.ipynb
│   ├── 03_features_and_walkforward_ml.ipynb
│   └── 04_stress_test_and_export.ipynb
└── tests/                         # Unit tests + strict zero-lookahead tests
```

```text
Google Drive: /MyDrive/tony_iyke_bot/   # Mounted in Colab
├── audio_clips/                   # Only the ~15 short clipped Q&A audio windows
├── visual_frames/                 # Extracted .mp4 chart walkthrough PNGs
├── data/raw/                      # MT5 / Dukascopy multi-year OHLCV + spreads
├── data/processed/                # Feature parquet tables & labeled setups
├── runs/                          # Walk-forward metrics, SHAP plots, chart overlays
└── models/                        # Versioned exported model bundles + schemas
```

---

## 5. Phased Process & Exit Gates

| Phase | Goal | Key Deliverable | Gate to Advance |
| :--- | :--- | :--- | :--- |
| **Phase 1: Strategy Formalization** | Lock down every Tony Iyke rule & edge case visually and verbally | `docs/strategy_spec.md` + annotated `.mp4` keyframes + targeted Whisper Q&A notes | You review & sign off on all rule definitions (OB/BB markings, SL buffer, invalidation, risk defaults) |
| **Phase 2: Structural Engine & Visual Parity** | Build deterministic SMC engine + bid/ask backtester & zero-lookahead tests | `src/strategy/`, `src/backtest/`, Colab notebook `02`, plotted historical charts | Visual audit of >= 20 detected setups across `XAUUSD`, `GBPJPY`, `GBPUSD` matches Tony's rules; 100% lookahead tests pass |
| **Phase 3: Fundamentals & Colab ML Training** | Engineer quant fundamental + SMC features; train & validate ML meta-model on Colab | Colab notebooks `03` & `04`, versioned model bundle, full benchmark report | Out-of-sample Walk-Forward **Rules + ML** outperforms **Rules-Only**, survives 1.5x–2x spread/slippage stress tests, acceptable max DD |
| **Phase 4: MT5 Demo Forward-Test** | Wire up MT5 adapter + hard risk manager on a **Demo account** | Running Demo bot + daily trade journal & chart snapshot logs | Minimum **2 weeks of live Demo trading** (matching Tony's own rule) with verified execution parity before considering live capital |

---

## 6. Confirmed Operational Decisions
1. **Repo Location:** Standalone Git repo at `tony-iyke-bot/` inside this folder — completely separate from the parent directory's raw `.mp4`/`.m4a` masterclass files.
2. **Editable Risk & Instrument Configs:** Starting with `XAUUSD`, `GBPJPY`, `GBPUSD` and default risk caps (**0.5%–1.0%** risk/trade, **3%** daily loss halt, **8%–10%** max DD halt) — all centralized in human-readable `configs/risk.yaml` and `configs/instruments.yaml` so changing any limit later requires editing a single line with zero code changes.
3. **MT5 Onboarding & Credential Safety (Phase 4):**
   - **No MT5 login is needed during Phases 1–3.**
   - **Never share passwords in chat or commit them to GitHub.** When Phase 4 starts, you open a free **MT5 Demo account** (no real money) and put the 3 fields (`MT5_LOGIN`, `MT5_PASSWORD`, `MT5_SERVER`) — or a MetaApi token — into a local `.gitignore`d `.env` file (created from `.env.example`).
   - Our `BrokerAdapter` will cleanly support both a **Windows VPS running MT5 natively** and a **MetaApi bridge from macOS**.
4. **Google Colab Tier:** Google AI Pro plan (expanded GPU compute + runtime limits), paired with automatic **Google Drive checkpointing** in every notebook so disconnects never lose progress.
