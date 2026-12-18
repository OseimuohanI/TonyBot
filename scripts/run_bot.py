#!/usr/bin/env python3
"""CLI entrypoint for Tony Iyke Hybrid Trading Bot (Phase 4: Paper / MT5 Demo).

Usage examples:
  # 1. Zero-credentials local Paper Dry-Run (smoke test right on macOS):
  python scripts/run_bot.py --adapter paper --once

  # 2. MT5 Demo forward-test from macOS via MetaApi (reads local .env):
  python scripts/run_bot.py --adapter metaapi --poll-seconds 30

  # 3. MT5 Demo forward-test on Windows VPS via native MetaTrader5:
  python scripts/run_bot.py --adapter mt5_native --poll-seconds 30
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.config import load_instruments, load_risk_config, load_strategy_config
from src.data.synthetic import make_synthetic_market_series
from src.execution.metaapi_adapter import MetaApiAdapter
from src.execution.mt5_native import MT5NativeAdapter
from src.execution.paper_adapter import PaperBrokerAdapter
from src.execution.runner import TonyIykeBotRunner


def _load_dotenv_if_present() -> None:
    env_path = REPO_ROOT / ".env"
    if not env_path.exists():
        return
    try:
        from dotenv import load_dotenv  # type: ignore

        load_dotenv(env_path)
    except ImportError:
        # Lightweight fallback parser if python-dotenv isn't installed
        for line in env_path.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if not s or s.startswith("#") or "=" not in s:
                continue
            k, v = s.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Tony Iyke Hybrid Trading Bot")
    parser.add_argument(
        "--adapter",
        choices=["paper", "metaapi", "mt5_native"],
        default=None,
        help="Execution adapter (defaults to EXECUTION_ADAPTER in .env or 'paper')",
    )
    parser.add_argument("--once", action="store_true", help="Run a single scan/quote cycle and exit")
    parser.add_argument("--poll-seconds", type=int, default=30, help="Polling interval in seconds")
    parser.add_argument("--run-dir", default=str(REPO_ROOT / "runs" / "live"), help="Journal/state output directory")
    parser.add_argument("--model-dir", default=None, help="Override path to exported Phase 3 model bundle")
    parser.add_argument(
        "--i-completed-2-week-demo-and-confirm-live",
        action="store_true",
        help="Explicit safety override required before connecting a non-Demo MT5 account",
    )
    args = parser.parse_args()

    _load_dotenv_if_present()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    instruments = load_instruments()
    risk_cfg = load_risk_config()
    strat_cfg = load_strategy_config()

    adapter_name = args.adapter or os.environ.get("EXECUTION_ADAPTER", "paper").strip().lower()
    allow_live = bool(args.i_completed_2_week_demo_and_confirm_live)

    if adapter_name == "paper":
        m15_demo = {
            sym: make_synthetic_market_series(n_bars=2500, seed=42 + idx)
            for idx, (sym, cfg) in enumerate(instruments.items())
            if cfg.enabled
        }
        broker = PaperBrokerAdapter(m15_demo, initial_balance=10_000.0)
    elif adapter_name == "metaapi":
        broker = MetaApiAdapter(instruments, allow_live_account=allow_live)
    elif adapter_name == "mt5_native":
        broker = MT5NativeAdapter(instruments, allow_live_account=allow_live)
    else:
        raise ValueError(f"Unsupported adapter: {adapter_name}")

    model_dir = args.model_dir or (str(REPO_ROOT / strat_cfg.ml_model_path) if strat_cfg.ml_model_path else None)
    runner = TonyIykeBotRunner(
        broker=broker,
        strat_cfg=strat_cfg,
        risk_cfg=risk_cfg,
        instruments=instruments,
        run_dir=args.run_dir,
        model_bundle_dir=model_dir,
    )

    if args.once:
        broker.connect()
        try:
            summary = runner.step_once()
            print("Single-cycle dry-run summary:", summary)
        finally:
            broker.disconnect()
    else:
        runner.run_forever(poll_seconds=args.poll_seconds)


if __name__ == "__main__":
    main()
