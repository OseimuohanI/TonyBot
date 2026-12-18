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
- [x] **Phase 2:** Structural engine, realistic bid/ask backtester, zero-lookahead tests & Colab visual parity notebook (`02_data_and_visual_parity.ipynb` — awaiting Colab visual parity audit)
- [ ] **Phase 3:** Quant fundamentals feature engineering & Walk-Forward ML training on Google Colab
- [ ] **Phase 4:** MT5 Demo forward-test (minimum 2-week validation gate before live capital)

## One-Click Colab Notebooks
- **Notebook 01 (Phase 1 Whisper Q&A Cleanup):** [Open in Colab](https://colab.research.google.com/github/OseimuohanI/TonyBot/blob/main/notebooks/01_whisper_qa_cleanup.ipynb)
- **Notebook 02 (Phase 2 Data Ingest & Visual Parity):** [Open in Colab](https://colab.research.google.com/github/OseimuohanI/TonyBot/blob/main/notebooks/02_data_and_visual_parity.ipynb)
