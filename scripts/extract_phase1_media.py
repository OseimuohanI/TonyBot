#!/usr/bin/env python3
"""Phase 1 Media Extractor (runs locally using ffmpeg).

Extracts:
  1. 34 high-signal chart walkthrough PNGs from the 5 masterclass .mp4 files
     into drive_staging/visual_frames/ for visual rule verification.
  2. 12 short garbled Q&A audio clips (~11 min total) from the .m4a files
     into drive_staging/audio_clips/ for targeted Whisper large-v3 cleanup on Colab.

All extracted assets stay inside gitignored drive_staging/ (never committed to Git).
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
MEDIA_ROOT = REPO_ROOT.parent
FRAMES_DIR = REPO_ROOT / "drive_staging" / "visual_frames"
AUDIO_DIR = REPO_ROOT / "drive_staging" / "audio_clips"

VIDEOS = {
    "c1": MEDIA_ROOT / "GMT20250706-190829_Recording_1920x1080.mp4",
    "c2": MEDIA_ROOT / "GMT20250713-192355_Recording_2560x1920.mp4",
    "c3": MEDIA_ROOT / "GMT20250726-192807_Recording_1920x1440.mp4",
    "c4": MEDIA_ROOT / "GMT20250727-200650_Recording_1920x1440.mp4",
    "cb": MEDIA_ROOT / "GMT20250622-191119_Recording_1920x1080.mp4",
}

AUDIOS = {
    "c1": MEDIA_ROOT / "GMT20250706-190829_Recording.m4a",
    "c2": MEDIA_ROOT / "GMT20250713-192355_Recording.m4a",
    "c3": MEDIA_ROOT / "GMT20250726-192807_Recording.m4a",
    "c4": MEDIA_ROOT / "GMT20250727-200650_Recording.m4a",
    "cb": MEDIA_ROOT / "GMT20250622-191119_Recording.m4a",
}

# (session_key, timestamp_hhmmss, output_stem, description)
FRAME_SPECS: list[tuple[str, str, str, str]] = [
    # Class 1 (Jul 6)
    ("c1", "00:12:40", "c1_01_mss_example", "Live chart MSS marking (wick vs body close)"),
    ("c1", "00:21:10", "c1_02_dbos_chart", "Single BOS vs Double BOS chart drawing"),
    ("c1", "00:30:35", "c1_03_inducement_btc", "Inducement on real BTC chart"),
    ("c1", "00:35:25", "c1_04_ob_wick_vs_body", "OB wick-vs-body demarcation schematic"),
    ("c1", "00:37:45", "c1_05_ob_trade1_1to8", "Trade 1 Bullish OB 1:8 entry and SL"),
    ("c1", "00:42:35", "c1_06_ob_btc_bearish", "Bearish OB BTC 1:13 entry and SL above OB"),
    ("c1", "00:44:50", "c1_07_gold_bb_teaser", "Gold 1:20+ Breaker Block vs skipped OB"),
    ("c1", "01:02:38", "c1_08_doji_ob", "Doji OB entry vs SL marking"),
    # Class 2 (Jul 13)
    ("c2", "00:03:20", "c2_01_bb_body_marking", "Breaker Block body marking vs OB"),
    ("c2", "00:30:10", "c2_02_rule3_4_bb_selected", "Bearish MSS Rule 3/4 BB2 selected + SL"),
    ("c2", "00:36:10", "c2_03_single_candle_idm", "Ranging DBOS + 15m single-candle inducement"),
    ("c2", "00:41:00", "c2_04_gold_1to25_bb_sell", "Gold 1:25 BB Sell (2-candle BB box + SL buffer)"),
    ("c2", "00:44:45", "c2_05_btc_ob_mitigated_bb", "BTC OB buy after 2 BBs mitigated during IDM"),
    ("c2", "00:49:15", "c2_06_mtf_1h_bb_to_3h_ob", "MTF alignment: 1H BB -> 2H/3H OB + SL"),
    ("c2", "00:51:35", "c2_07_ranging_dbos_1to13", "Ranging DBOS 1:13 Sell + single-wick IDM + SL"),
    # Class 3 (Jul 26)
    ("c3", "00:03:35", "c3_01_tll_news_excluded", "Trendline Liquidity + excluded news spike"),
    ("c3", "00:07:30", "c3_02_gold_tll_origin", "Gold HTF reversal + realistic TLL origin TP"),
    ("c3", "00:14:40", "c3_03_impulsive_vs_tll", "Trendline approach vs impulsive approach schematic"),
    ("c3", "00:17:10", "c3_04_bb_buy_tll_tp", "Real chart BB Buy targeting TLL"),
    ("c3", "00:28:55", "c3_05_eql_schematic", "Equal Lows TP schematic"),
    ("c3", "00:34:40", "c3_06_nzdcad_4h_range_tp", "NZDCAD 4H Ranging Liquidity BSL->4H OB->SSL TP"),
    ("c3", "00:40:20", "c3_07_last_low_high_tp", "Last High/Low before POI coinciding with TLL"),
    # Class 4 (Jul 27)
    ("c4", "00:06:45", "c4_01_gj_4h_trendline_ob", "GBPJPY 4H ascending trendline + OB/Demand bounces"),
    ("c4", "00:13:50", "c4_02_htf_ltf_fractal", "4H vs 15m/30m LTF confirmation inside HTF bounce"),
    ("c4", "00:34:30", "c4_03_gold_d1_bb_stacking", "Gold Daily/4H Breaker-to-Breaker + intraday entries"),
    ("c4", "00:54:50", "c4_04_btc_d1_range_bias", "BTCUSD Daily Ranging bias S/R"),
    ("c4", "00:58:50", "c4_05_gold_d1_method4", "Gold Daily Method 4 pure HTF BOS+IDM+BB"),
    ("c4", "01:29:30", "c4_06_btc_2h_dbos_sell", "BTC 2H Double BOS skip mitigated -> enter unmitigated"),
    ("c4", "01:47:30", "c4_07_news_wick_excluded_mss", "GBPJPY sharp news wick excluded from MSS high"),
    # June Bonus (Jun 22)
    ("cb", "00:33:50", "cb_01_gj_4h_zone", "GBPJPY 4H trendline + OB + HH target"),
    ("cb", "00:36:05", "cb_02_gj_15m_entry1_sl", "GBPJPY 15m MSS + IDM + closest BB + SL (body vs wick)"),
    ("cb", "00:38:55", "cb_03_gj_15m_stacking_5trades", "All 5 stacked GBPJPY 15m trades (1:15 to 1:7 R:R)"),
    ("cb", "00:52:00", "cb_04_gu_mitigated_bb_to_ob", "GBPUSD IDM mitigating BB -> deeper OB entry"),
    ("cb", "01:17:10", "cb_05_dbos_single_candle_idm", "GBPUSD close-up Double BOS + single-candle wick IDM"),
]

# (session_key, start_hhmmss, end_hhmmss, output_stem, question_to_resolve)
AUDIO_CLIPS: list[tuple[str, str, str, str, str]] = [
    ("c1", "00:58:25", "00:59:15", "q01_c1_dbos_bb_preview", "Double BOS + Breaker Block pairing rule"),
    ("c1", "01:01:40", "01:03:00", "q02_c1_doji_ob_rule", "Exact Doji OB entry demarcation & SL rule"),
    ("c1", "01:04:10", "01:05:30", "q03_c1_4h_bias_preview", "4H directional bias preview before LTF entry"),
    ("c2", "00:41:25", "00:42:25", "q04_c2_late_candle_confirm", "Exact missed-entry candlestick confirmation wording"),
    ("c2", "00:50:20", "00:51:45", "q05_c2_single_wick_idm", "Single-candle / single-wick inducement phrasing"),
    ("c2", "01:02:55", "01:05:25", "q06_c2_idm_completion", "Inducement continuation break completion nuance"),
    ("c2", "01:19:50", "01:21:00", "q07_c2_min_timeframe_1m_5m", "CRITICAL: Are 1m / 5m timeframes allowed or forbidden?"),
    ("c3", "00:13:55", "00:15:10", "q08_c3_impulsive_approach", "Exact impulsive vs trendline approach filter wording"),
    ("c3", "00:21:55", "00:24:45", "q09_c3_eqh_audio_breakup", "Check if .m4a audio survived Zoom lag on EQH double-top"),
    ("c4", "01:35:10", "01:36:10", "q10_c4_ob_3candle_engulfing", "Exact 2-candle vs 3-candle OB engulfing exception"),
    ("c4", "01:44:15", "01:45:45", "q11_c4_mtf_wick_mitigation", "CRITICAL: MTF wick mitigation Q&A (lokomotive)"),
    ("cb", "01:26:15", "01:27:25", "q12_cb_1h_vs_15m_bb_mitigation", "CRITICAL: Missing VTT answer on 1H BB when 15m BBs are mitigated"),
]


def run_ffmpeg(cmd: list[str]) -> None:
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def main() -> None:
    FRAMES_DIR.mkdir(parents=True, exist_ok=True)
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)

    frame_manifest = []
    for sess, ts, stem, desc in FRAME_SPECS:
        src = VIDEOS[sess]
        out = FRAMES_DIR / f"{stem}.png"
        run_ffmpeg([
            "ffmpeg", "-y", "-ss", ts, "-i", str(src),
            "-frames:v", "1", "-q:v", "2", str(out),
        ])
        frame_manifest.append({
            "file": out.name,
            "session": sess,
            "source_video": src.name,
            "timestamp": ts,
            "description": desc,
        })

    audio_manifest = []
    for sess, start, end, stem, question in AUDIO_CLIPS:
        src = AUDIOS[sess]
        out = AUDIO_DIR / f"{stem}.m4a"
        run_ffmpeg([
            "ffmpeg", "-y", "-ss", start, "-to", end, "-i", str(src),
            "-c", "copy", str(out),
        ])
        audio_manifest.append({
            "file": out.name,
            "session": sess,
            "source_audio": src.name,
            "start": start,
            "end": end,
            "question": question,
        })

    (FRAMES_DIR / "manifest.json").write_text(json.dumps(frame_manifest, indent=2))
    (AUDIO_DIR / "manifest.json").write_text(json.dumps(audio_manifest, indent=2))
    print(f"Extracted {len(frame_manifest)} chart frames -> {FRAMES_DIR}")
    print(f"Extracted {len(audio_manifest)} Q&A audio clips -> {AUDIO_DIR}")


if __name__ == "__main__":
    main()
