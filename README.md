# Tony Iyke Hybrid Trading Bot (`tony-iyke-bot`)

A hybrid **deterministic Smart Money Concepts (SMC) + ML Meta-Labeling** Forex & Gold trading bot (`XAUUSD`, `GBPJPY`, `GBPUSD`) built around the Tony Iyke 4-class masterclass, trained via **Purged Walk-Forward Validation** on **Google Colab**, and designed for **MetaTrader 5 (MT5)** Demo-first execution.

## Architecture Overview
See [`docs/architecture.md`](docs/architecture.md) for the full system blueprint and [`docs/strategy_spec.md`](docs/strategy_spec.md) for the frozen strategy specification.

1. **Deterministic Structural Engine (`src/strategy/`):** Exact, zero-lookahead implementation of HTF (`4H`/`1D`) Directional Bias, LTF (`15m`–`1H`) MSS & Double BOS, Inducement, 4-Rule OB/BB selection, and 4-Type Liquidity TP / Structural SL.
2. **Quant Fundamentals & ML Meta-Model (`src/features/`, `src/ml/`, `notebooks/`):** Trained on Google Colab GPU to score/filter setups using both Tony's discretionary cues and quantitative trading fundamentals (volatility regimes, spread dynamics, structure quality).
3. **Hard Risk Guardrails (`configs/risk.yaml`, `src/risk/`):** Editable YAML risk limits (risk %, daily/max drawdown kill-switches, rollover spread blackout) that the ML model can never override.
4. **MT5 Execution Adapter (`src/execution/`):** OS-agnostic adapter supporting paper simulation, native MT5 on Windows VPS, or MetaApi bridge from macOS/Linux.

## Security Reminder
- **Never commit `.env` or real MT5 passwords to Git.** Copy `.env.example` to `.env` only when entering Phase 4 Demo testing.
- Large datasets, audio/video files, and trained model bundles live in **Google Drive** (`/MyDrive/tony_iyke_bot/`), never inside Git.

## Project Phases
- [x] **Phase 0:** Architecture & process alignment
- [x] **Phase 1:** Strategy formalization (visual `.mp4` frame audit + targeted Colab Whisper Q&A cleanup + frozen `docs/strategy_spec.md` v1.0)
- [x] **Phase 2:** Structural engine, realistic bid/ask backtester, zero-lookahead tests & visual parity audit (`1,062` 3-yr trades verified)
- [x] **Phase 3:** Quant fundamentals feature engineering & Purged Walk-Forward ML training on Google Colab (`ensemble_gbdt_ev`: **`+104.1R`, PF `1.31` OOS**; **`1H` PF `2.47`**, survived `2.0x` spread stress & 1,000-path Monte Carlo; exported to `models/v1/`)
- [x] **Phase 4:** MT5 Demo execution bot (`Paper`, `MetaApi` for macOS, `MT5Native` for Windows VPS), persistent watchlist state, trade journal, visual snapshots, and Telegram alerts — ready for 2-week MT5 Demo gate ([`docs/phase4_demo_guide.md`](docs/phase4_demo_guide.md))

## One-Click Colab Notebooks
- **Notebook 01 (Phase 1 Whisper Q&A Cleanup):** [Open in Colab](https://colab.research.google.com/github/OseimuohanI/TonyBot/blob/main/notebooks/01_whisper_qa_cleanup.ipynb)
- **Notebook 02 (Phase 2 Data Ingest & Visual Parity):** [Open in Colab](https://colab.research.google.com/github/OseimuohanI/TonyBot/blob/main/notebooks/02_data_and_visual_parity.ipynb)
- **Notebook 03 (Phase 3 Quant Features & Purged Walk-Forward ML):** [Open in Colab](https://colab.research.google.com/github/OseimuohanI/TonyBot/blob/main/notebooks/03_features_and_walkforward_ml.ipynb)
- **Notebook 04 (Phase 3 Stress Test, Monte Carlo & Export):** [Open in Colab](https://colab.research.google.com/github/OseimuohanI/TonyBot/blob/main/notebooks/04_stress_test_and_export.ipynb)
- **Notebook 05 (Blind 2026 Final Exam, BE Ablation & NZDCAD/EURUSD):** [Open in Colab](https://colab.research.google.com/github/OseimuohanI/TonyBot/blob/main/notebooks/05_blind_2026_and_ablation.ipynb)
