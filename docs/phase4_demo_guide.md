# Phase 4 — Beginner MT5 Demo Trading & Onboarding Guide

> [!IMPORTANT]
> **Mandatory 2-Week Demo Gate (Matches Tony Iyke's Own Rule):**
> Never start on real capital. Run the bot on a **FREE MT5 Demo account** for at least **2 full trading weeks**, visually comparing the bot's saved chart snapshots (`runs/live/snapshots/`) against your MT5/TradingView charts to verify 100% execution parity before ever considering live funds.

---

## Step 1 — Test Everything Locally First (Zero Credentials, 10 Seconds)
Verify that your exported Colab model (`models/v1/`), strategy engine, risk guardrails, and trade journal all run cleanly on your Mac before connecting any broker *(on macOS, ensure `brew install libomp` is installed for LightGBM/XGBoost)*:

```bash
cd "tony-iyke-bot"
.venv/bin/python scripts/run_bot.py --adapter paper --once
```

Check the outputs created in `runs/live/`:
- `trade_journal.csv` — logs every evaluated setup, ML probability/EV score, RiskManager decision, and order ID.
- `bot_state.json` — persists pending setups waiting for Inducement sweep across restarts.
- `snapshots/` — TradingView-style PNG charts for every ML-approved setup.

---

## Step 2 — Open a Free MT5 Demo Account (5 Minutes)
1. Sign up for a free **MT5 Raw / Standard Demo account** with any reputable Forex & Gold broker (e.g., IC Markets, Pepperstone, Exness, or FTMO Free Trial).
2. Choose **USD** currency, **$10,000** demo balance, **1:100** leverage (or similar), and **MetaTrader 5**.
3. Save the 3 credentials the broker emails you:
   - **Account Number (Login)**
   - **Trading Password** *(NOT the read-only investor password)*
   - **Server Name** (e.g., `ICMarketsSC-Demo`, `Exness-MT5Trial8`)
4. **Verify broker symbol names** in MT5 Market Watch:
   - If your broker adds suffixes like `XAUUSDm`, `GBPJPY.raw`, or `GBPUSD+`, update `broker_symbol:` in [`configs/instruments.yaml`](../configs/instruments.yaml).

> [!CAUTION]
> **Credential Security:** NEVER paste your MT5 password into chat, NEVER hardcode it into Python files, and NEVER commit `.env` to GitHub (`.gitignore` already blocks `.env`).

---

## Step 3 — Choose Your MT5 Connection Path

### Option A — Run Directly From Your Mac via MetaApi (Easiest for Demo!)
Because the official `MetaTrader5` Python library is Windows-only, **MetaApi** provides a secure HTTPS cloud bridge to your MT5 Demo account so you can run the bot straight from macOS:
1. Create a free account at `https://app.metaapi.cloud/` (free tier covers 1 MT5 demo account).
2. Click **New Account → Connect existing account**, enter your **Demo** Login, Password, and Server Name, and wait ~60 seconds until status shows **DEPLOYED / CONNECTED**.
3. Copy your **API Token** (Settings → API Access) and your **Account ID** (and check your account's region, e.g., `new-york` or `london`).
4. Copy `.env.example` to `.env` locally and fill in ONLY the MetaApi section:
   ```bash
   cp .env.example .env
   ```
   Edit `.env`:
   ```env
   EXECUTION_ADAPTER=metaapi
   TRADING_MODE=demo
   METAAPI_TOKEN=paste_your_token_here
   METAAPI_ACCOUNT_ID=paste_your_demo_account_id_here
   METAAPI_REGION=new-york
   ```
5. Run a single safe check first, then start the continuous Demo loop:
   ```bash
   .venv/bin/python scripts/run_bot.py --adapter metaapi --once
   .venv/bin/python scripts/run_bot.py --adapter metaapi --poll-seconds 30
   ```

### Option B — Run 24/5 on a Windows VPS with Native MT5 (Best for Unattended 24/5 Operation)
1. Spin up any basic Windows VPS ($5–15/mo or free broker VPS) and install the **MetaTrader 5** desktop terminal logged into your Demo account (enable **Algo Trading** in MT5 top toolbar).
2. Clone `OseimuohanI/TonyBot`, install dependencies (`pip install -r requirements.txt MetaTrader5`), and copy your exported `/MyDrive/tony_iyke_bot/models/v1/` folder into `TonyBot/models/v1/`.
3. Copy `.env.example` to `.env` on the VPS and fill in `EXECUTION_ADAPTER=mt5_native`, `MT5_LOGIN`, `MT5_PASSWORD`, and `MT5_SERVER`.
4. Launch:
   ```bash
   python scripts/run_bot.py --adapter mt5_native --poll-seconds 30
   ```

---

## Step 4 — How to Edit Risk Limits Anytime (Zero Code Changes)
Open [`configs/risk.yaml`](../configs/risk.yaml) in any editor and save + restart the bot:
- `risk_per_trade_pct`: default **`0.50`** (calibrated from Phase 3 Monte Carlo so `1H` drawdown stays ~4.5%–6.7%, comfortably under the `9%` halt; adjust to `0.25`–`1.0` anytime).
- `max_daily_loss_pct`: default **`3.0`** (auto-halts new entries for the rest of the UTC day if hit).
- `max_total_drawdown_pct`: default **`9.0`** (auto-halts bot if equity drops 9% from high-water mark).
- `rollover_blackout`: blocks **`21:45–23:15 UTC`** + 60m after Sunday open (Tony Iyke's spread-hour rule).

---

## Step 5 — Optional Phone Alerts via Telegram
1. Message `@BotFather` on Telegram → `/newbot` → copy the bot token.
2. Message `@userinfobot` to get your numeric Chat ID.
3. Add `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID` to `.env`. You'll receive instant phone pings whenever a setup passes the ML filter or fills on MT5 Demo.

---

## Step 6 — 2-Week Demo Parity Checklist (Before Ever Touching Real Capital)
- [ ] Bot ran cleanly through at least 2 full weeks (10 trading days) with zero unhandled crashes.
- [ ] Every trade in `runs/live/trade_journal.csv` matches the exact entry/SL/TP prices in your MT5 History tab (within normal broker spread).
- [ ] Visual snapshots in `runs/live/snapshots/` show valid Tony Iyke MSS/Double BOS + Inducement + OB/BB setups aligned with `4H` bias.
- [ ] Actual broker spreads & slippage on `XAUUSD`, `GBPJPY`, and `GBPUSD` stay within the `1.0x–1.5x` stress-test envelope validated in Notebook 04.
- [ ] *Safety Lock:* The bot physically refuses to trade a non-Demo MT5 account unless you explicitly pass `--i-completed-2-week-demo-and-confirm-live`.
