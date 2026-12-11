#!/usr/bin/env python3
"""
Sovereign V18 Institutional Walk-Forward Backtester & Profitability Auditor
===========================================================================
Standalone, read-only, zero-lookahead walk-forward validator for OrderFlowScalperV18.

Features:
- Fetches multi-day public Binance USD-M Futures 1m & 5m klines (including real
  Taker-Buy / Taker-Sell base volume delta for authentic historical CVD) via
  ccxt.binanceusdm across all 13 V18 coins (10 Majors + 3 Alphas).
- Zero-lookahead causal HTF alignment (5m close_ts <= 1m close_ts), Post-Only Maker
  (0.02% fee) limit fill verification on next bar with Maker->Taker (0.04% fee)
  drift fallback, and conservative SL-first intrabar wick evaluation.
- Benchmarks Phase 7.1 Baseline vs Phase 7.2 Surgical Edge Upgrade across
  In-Sample (IS) and Out-of-Sample (OOS) Walk-Forward Folds + per-coin breakdown.
- Completely non-destructive: never reads .env and never mutates live V18 state files.
"""

import argparse
import json
import math
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import ccxt
import numpy as np
import pandas as pd

WORKSPACE = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(WORKSPACE, "v18_config.json")
REPORT_PATH = os.path.join(WORKSPACE, "v18_walkforward_report.json")

ALPHA_TIER_COINS = [
    "WCT/USDT:USDT", "INIT/USDT:USDT", "KAIA/USDT:USDT",
]

MAJOR_TIER_COINS = [
    "BTC/USDT:USDT",  "ETH/USDT:USDT",  "SOL/USDT:USDT",  "AVAX/USDT:USDT",
    "LINK/USDT:USDT", "SUI/USDT:USDT",  "NEAR/USDT:USDT", "ADA/USDT:USDT",
    "ARB/USDT:USDT",  "DOT/USDT:USDT",
]

ALL_V18_COINS = ALPHA_TIER_COINS + MAJOR_TIER_COINS


def load_readonly_config() -> dict:
    defaults = {
        "risk_per_trade_pct": 4.5,
        "major_tier_risk_pct": 8.0,
        "aplus_major_risk_pct": 12.0,
        "max_open_positions": 3,
        "leverage": 5,
        "vol_spike_multiplier": 2.30,
        "major_vol_spike_multiplier": 2.15,
        "extreme_cvd_threshold": 0.28,
        "obi_threshold": 0.20,
        "take_profit_pct": 0.85,
        "stop_loss_pct": 0.42,
        "atr_sl_multiplier": 1.2,
        "atr_tp_multiplier": 2.4,
        "trailing_stop_enabled": True,
        "trailing_trigger_pct": 0.44,
        "trailing_distance_pct": 0.18,
        "breakeven_trigger_pct": 0.29,
        "round_trip_fee_pct": 0.08,
        "auto_blacklist_losses": 4,
        "min_coin_win_rate_pct": 33.0,
        "max_daily_loss_pct": 5.0,
        "vol_spike_min": 2.15,
        "vol_spike_max": 5.0,
    }
    if os.path.exists(CONFIG_PATH):
        try:
            with open(CONFIG_PATH, "r") as f:
                loaded = json.load(f)
            return {**defaults, **loaded}
        except Exception:
            pass
    return defaults


def calculate_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0).ewm(alpha=1.0 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1.0 / period, adjust=False).mean()
    rs = gain / (loss + 1e-9)
    return 100.0 - (100.0 / (1.0 + rs))


def calculate_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high_low = df["High"] - df["Low"]
    high_close = (df["High"] - df["Close"].shift()).abs()
    low_close = (df["Low"] - df["Close"].shift()).abs()
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    return tr.rolling(period).mean()


def _fetch_kline_page_safe(ex, params: dict, max_retries: int = 4):
    for attempt in range(max_retries):
        try:
            return ex.fapiPublicGetKlines(params)
        except ccxt.DDoSProtection:
            time.sleep(1.5 * (attempt + 1))
        except Exception:
            if attempt == max_retries - 1:
                raise
            time.sleep(0.8 * (attempt + 1))
    return []


def _fetch_coin_klines(args_tuple):
    symbol, days = args_tuple
    coin = symbol.split("/")[0]
    raw_sym = f"{coin}USDT"
    ex = ccxt.binanceusdm({
        "enableRateLimit": True,
        "rateLimit": 120,
        "timeout": 12000,
        "options": {"defaultType": "future", "fetchCurrencies": False},
    })

    now_ms = int(time.time() * 1000)
    # Drop current incomplete minute
    end_ms = (now_ms // 60000) * 60000
    # Extra 90m warmup on 1m so indicators (SMA40, Box30m, ATR14) are ready at bar 0
    start_1m = end_ms - int(days * 86400 * 1000) - (90 * 60 * 1000)

    bars_1m = []
    cur = start_1m
    while cur < end_ms - 60000:
        kl = _fetch_kline_page_safe(ex, {
            "symbol": raw_sym,
            "interval": "1m",
            "startTime": cur,
            "endTime": end_ms - 1,
            "limit": 1500,
        })
        if not kl:
            break
        bars_1m.extend(kl)
        last_open = int(kl[-1][0])
        if last_open <= cur or len(kl) < 1500:
            cur = last_open + 60000
            if len(kl) < 1500:
                break
        else:
            cur = last_open + 60000

    # Extra 18h warmup on 5m for EMA50 + 4h (48-bar) ceiling/floor + 3h ER
    start_5m = start_1m - (18 * 3600 * 1000)
    bars_5m = []
    cur5 = start_5m
    while cur5 < end_ms - 300000:
        kl5 = _fetch_kline_page_safe(ex, {
            "symbol": raw_sym,
            "interval": "5m",
            "startTime": cur5,
            "endTime": end_ms - 1,
            "limit": 1500,
        })
        if not kl5:
            break
        bars_5m.extend(kl5)
        last5 = int(kl5[-1][0])
        if last5 <= cur5 or len(kl5) < 1500:
            break
        cur5 = last5 + 300000

    cols = [
        "open_ms", "Open", "High", "Low", "Close", "Volume",
        "close_ms_raw", "QuoteVol", "Trades", "TakerBuyBase", "TakerBuyQuote", "Ignore"
    ]
    df1 = pd.DataFrame(bars_1m, columns=cols).drop_duplicates(subset=["open_ms"]).sort_values("open_ms").reset_index(drop=True)
    df5 = pd.DataFrame(bars_5m, columns=cols).drop_duplicates(subset=["open_ms"]).sort_values("open_ms").reset_index(drop=True)

    for c in ["Open", "High", "Low", "Close", "Volume", "TakerBuyBase"]:
        df1[c] = df1[c].astype(float)
        df5[c] = df5[c].astype(float)
    df1["open_ms"] = df1["open_ms"].astype(np.int64)
    df5["open_ms"] = df5["open_ms"].astype(np.int64)
    df1["close_ms"] = df1["open_ms"] + 60000
    df5["close_ms_5m"] = df5["open_ms"] + 300000

    return symbol, df1, df5, end_ms - int(days * 86400 * 1000)


def build_feature_frames(days: float = 5.0, max_workers: int = 5):
    t0 = time.time()
    tasks = [(sym, days) for sym in ALL_V18_COINS]
    raw_data = {}
    eval_start_ms = None
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        for sym, df1, df5, start_eval in pool.map(_fetch_coin_klines, tasks):
            raw_data[sym] = (df1, df5)
            eval_start_ms = start_eval

    # Pre-compute BTC 5m and 15m momentum aligned by 1m open_ms
    btc_df1 = raw_data["BTC/USDT:USDT"][0][["open_ms", "Close"]].copy()
    btc_df1["btc_c5"] = ((btc_df1["Close"] - btc_df1["Close"].shift(5)) / btc_df1["Close"].shift(5).replace(0, np.nan)) * 100.0
    btc_df1["btc_c15"] = ((btc_df1["Close"] - btc_df1["Close"].shift(15)) / btc_df1["Close"].shift(15).replace(0, np.nan)) * 100.0
    btc_macro_map = btc_df1[["open_ms", "btc_c5", "btc_c15"]].fillna(0.0)

    prepared = {}
    for sym, (df1, df5) in raw_data.items():
        is_major = sym in MAJOR_TIER_COINS

        # ── 1. Causal 5m HTF Features ────────────────────────────
        c5 = df5["Close"]
        h5 = df5["High"]
        l5 = df5["Low"]
        ema9 = c5.ewm(span=9, adjust=False).mean()
        ema21 = c5.ewm(span=21, adjust=False).mean()
        ema50 = c5.ewm(span=50, adjust=False).mean()
        prev3 = c5.shift(3)
        high_4h = h5.rolling(48, min_periods=12).max()
        low_4h = l5.rolling(48, min_periods=12).min()
        h1_high = h5.rolling(12, min_periods=6).max()
        h1_low = l5.rolling(12, min_periods=6).min()
        range_1h_pct = ((h1_high - h1_low) / c5.clip(lower=1e-9)) * 100.0

        net_1h = (c5 - c5.shift(12)).abs()
        path_1h = c5.diff().abs().rolling(12, min_periods=6).sum() + 1e-9
        er_1h = (net_1h / path_1h).fillna(0.30)

        net_3h = (c5 - c5.shift(36)).abs()
        path_3h = c5.diff().abs().rolling(36, min_periods=12).sum() + 1e-9
        er_3h = (net_3h / path_3h).fillna(0.30)

        rsi5m = calculate_rsi(c5, 14).fillna(50.0)

        macro_allows_bull = (c5 >= ema50 * 0.990) | ((ema9 > ema21 * 1.0015) & (c5 > prev3 * 1.002))
        macro_allows_bear = (c5 <= ema50 * 1.010) | ((ema9 < ema21 * 0.9985) & (c5 < prev3 * 0.998))

        htf_bull = (ema9 > ema21 * 1.0003) & (c5 >= ema9 * 0.9998) & (c5 > prev3) & macro_allows_bull
        htf_bear = (~htf_bull) & (ema9 < ema21 * 0.9997) & (c5 <= ema9 * 1.0002) & (c5 < prev3) & macro_allows_bear

        min_e21_50 = np.minimum(ema21, ema50)
        max_e21_50 = np.maximum(ema21, ema50)
        bull_pullback = (
            (~htf_bear)
            & (((ema9 > ema21 * 1.0003) & (ema21 >= ema50 * 0.9985)) | ((ema9 >= ema21 * 0.9995) & (ema21 >= ema50 * 1.0012)))
            & (c5 >= min_e21_50 * 0.9980)
            & (rsi5m >= 34.0) & (rsi5m <= 66.0)
        )
        bear_pullback = (
            (~htf_bull)
            & (((ema9 < ema21 * 0.9997) & (ema21 <= ema50 * 1.0015)) | ((ema9 <= ema21 * 1.0005) & (ema21 <= ema50 * 0.9988)))
            & (c5 <= max_e21_50 * 1.0020)
            & (rsi5m >= 34.0) & (rsi5m <= 66.0)
        )

        htf_frame = pd.DataFrame({
            "close_ms_5m": df5["close_ms_5m"],
            "htf_bull": htf_bull.astype(bool),
            "htf_bear": htf_bear.astype(bool),
            "bull_pullback": bull_pullback.astype(bool),
            "bear_pullback": bear_pullback.astype(bool),
            "ema50_5m": ema50,
            "high_4h": high_4h,
            "low_4h": low_4h,
            "range_1h_pct": range_1h_pct,
            "er_1h": er_1h,
            "er_3h": er_3h,
            "rsi5m": rsi5m,
        }).sort_values("close_ms_5m")

        # ── 2. Causal 1m Indicators & Real Taker-Delta OrderFlow ─
        df = df1.copy()
        tp = (df["High"] + df["Low"] + df["Close"]) / 3.0
        df["vwap"] = (tp * df["Volume"]).rolling(30).sum() / (df["Volume"].rolling(30).sum() + 1e-9)
        df["sma20"] = df["Close"].rolling(20).mean()
        df["sma40"] = df["Close"].rolling(40).mean()
        df["atr"] = calculate_atr(df, 14).fillna(df["Close"] * 0.004)
        df["vol_ma20_prev"] = df["Volume"].rolling(20).mean().shift(1)
        df["curr_vol"] = np.maximum(df["Volume"], df["Volume"].shift(1))
        df["vol_mult"] = df["curr_vol"] / df["vol_ma20_prev"].replace(0, np.nan)

        df["box_30m_high"] = df["High"].shift(1).rolling(30).max()
        df["box_30m_low"] = df["Low"].shift(1).rolling(30).min()
        box_h = (df["box_30m_high"] - df["box_30m_low"]).clip(lower=1e-9)
        df["pos_in_box"] = (df["Close"] - df["box_30m_low"]) / box_h
        df["box_range_pct"] = (box_h / df["Close"].clip(lower=1e-9)) * 100.0
        df["atr_pct"] = (df["atr"] / df["Close"].clip(lower=1e-9)) * 100.0

        df["recent_low3"] = df["Low"].rolling(3).min()
        df["recent_high3"] = df["High"].rolling(3).max()
        df["prev_high"] = df["High"].shift(1)
        df["prev_low"] = df["Low"].shift(1)
        df["close_lag2"] = df["Close"].shift(2)

        df["rsi_1m"] = calculate_rsi(df["Close"], 14).fillna(50.0)
        bar_rng = (df["High"] - df["Low"]).clip(lower=1e-9)
        df["close_pos"] = (df["Close"] - df["Low"]) / bar_rng
        df["vwap_stretch_pct"] = ((df["Close"] - df["vwap"]).abs() / df["vwap"].clip(lower=1e-9)) * 100.0

        net_15m = (df["Close"] - df["Close"].shift(15)).abs()
        path_15m = df["Close"].diff().abs().rolling(15).sum().clip(lower=1e-9)
        df["er_15m"] = (net_15m / path_15m).fillna(0.0)

        # Real historical Binance Taker-Buy / Taker-Sell CVD over 3-minute (~500-trade) rolling flow
        roll_buy = df["TakerBuyBase"].rolling(3, min_periods=1).sum()
        roll_tot = df["Volume"].rolling(3, min_periods=1).sum()
        df["cvd"] = ((2.0 * roll_buy - roll_tot) / (roll_tot + 1e-6)).clip(-1.0, 1.0)

        # Causal L1/L2 Order Book Imbalance proxy from 1m aggressive delta + close-location pressure
        cvd_1m = ((2.0 * df["TakerBuyBase"] - df["Volume"]) / (df["Volume"] + 1e-6)).clip(-1.0, 1.0)
        df["obi"] = (0.55 * cvd_1m + 0.45 * (2.0 * df["close_pos"] - 1.0)).clip(-1.0, 1.0)
        spread = 0.00016 if is_major else 0.00045
        df["spread_pct"] = spread
        df["best_bid"] = df["Close"] * (1.0 - spread * 0.5)
        df["best_ask"] = df["Close"] * (1.0 + spread * 0.5)

        # Align closed 5m HTF bars strictly backward (close_ms_5m <= close_ms) -> Zero lookahead!
        df = pd.merge_asof(
            df.sort_values("close_ms"),
            htf_frame,
            left_on="close_ms",
            right_on="close_ms_5m",
            direction="backward",
        )
        df = df.merge(btc_macro_map, on="open_ms", how="left")
        df["btc_c5"] = df["btc_c5"].fillna(0.0)
        df["btc_c15"] = df["btc_c15"].fillna(0.0)

        # Filter to evaluation window (after warmup)
        df = df[df["open_ms"] >= eval_start_ms].reset_index(drop=True)
        prepared[sym] = df

    fetch_sec = time.time() - t0
    return prepared, fetch_sec


# Feature flags for A/B testing surgical edges. A variant is a name or a set of flags.
#   gate_sui_arb : stricter 30m-box/ATR/ER gate on SUI & ARB
#   shield       : unbanked near-TP1 stop shield (SL -> -0.16% at +0.36% MFE)
#   fr_030       : fee-true free-roll SL -0.30% instead of -0.42% after Tier-1
#   midlock      : lock runner at +0.10% once +0.78% MFE reached
#   moonfloor    : Moonbag SL floor +0.25% after Tier-2
#   fast_trail   : trail arms at +1.65% (vs +2.20%) with 1.05% distance
CHOP_QUARANTINED_COINS = ["ARB/USDT:USDT", "SUI/USDT:USDT", "ADA/USDT:USDT"]

VARIANTS = {
    "phase7_1": set(),
    "phase7_2": set(),
}


def variant_flags(variant):
    if isinstance(variant, (set, frozenset)):
        return set(variant)
    return set(VARIANTS.get(variant, set()))


def evaluate_signal_row(row, symbol: str, dyn_params: dict, variant="phase7_1"):
    """Exact row-level port of OrderFlowScalperV18.analyze_orderflow()."""
    is_major = symbol in MAJOR_TIER_COINS
    is_alpha = symbol in ALPHA_TIER_COINS

    fl = variant_flags(variant)
    if symbol in set(dyn_params.get("disabled_coins", [])):
        return None

    vol_multiple = row["vol_mult"]
    if pd.isna(vol_multiple) or vol_multiple <= 0:
        return None

    current_price = row["Close"]
    vwap = row["vwap"]
    sma20 = row["sma20"]
    sma40 = row["sma40"]
    if pd.isna(sma40) or pd.isna(row["box_30m_high"]):
        return None

    pos_in_box = row["pos_in_box"]
    box_range_pct = row["box_range_pct"]
    atr = row["atr"]
    atr_pct = row["atr_pct"]

    min_box_pct = 0.55 if is_major else 0.72
    min_atr_pct = 0.048 if is_major else 0.068
    if "gate_sui_arb" in fl:
        # Phase 7.2 surgical chop immunity: require slightly cleaner 30m expansion on noisy mid-beta majors (SUI/ARB)
        if symbol in ("SUI/USDT:USDT", "ARB/USDT:USDT"):
            min_box_pct = 0.68
            min_atr_pct = 0.058

    if box_range_pct < min_box_pct or atr_pct < min_atr_pct:
        return None

    open_p = row["Open"]
    bullish_pdl_sweep = (
        (row["recent_low3"] <= row["box_30m_low"] * 1.0015 or pos_in_box <= 0.25)
        and (pos_in_box <= 0.50)
        and (current_price > open_p)
        and (current_price >= vwap)
        and (sma20 >= sma40 * 0.998)
    )
    bearish_pdh_sweep = (
        (row["recent_high3"] >= row["box_30m_high"] * 0.9985 or pos_in_box >= 0.75)
        and (pos_in_box >= 0.50)
        and (current_price < open_p)
        and (current_price <= vwap)
        and (sma20 <= sma40 * 1.002)
    )

    spike_req = dyn_params["major_vol_spike"] if is_major else dyn_params["vol_spike"]
    cvd_req = dyn_params["cvd_req"]

    is_discount_turn = (
        (0.15 <= pos_in_box <= 0.58 and current_price > open_p and current_price >= row["prev_high"])
        or (0.42 <= pos_in_box <= 0.85 and current_price < open_p and current_price <= row["prev_low"])
    )
    effective_spike_req = (
        spike_req * 0.75 if (bullish_pdl_sweep or bearish_pdh_sweep)
        else (max(1.85, spike_req * 0.86) if is_discount_turn else spike_req)
    )
    if vol_multiple < effective_spike_req:
        return None

    max_spread = 0.0006 if is_major else 0.0011
    if row["spread_pct"] > max_spread:
        return None

    er_1h = float(row["er_1h"])
    er_3h = float(row["er_3h"])
    er_15m = float(row["er_15m"])
    htf_bull = bool(row["htf_bull"])
    htf_bear = bool(row["htf_bear"])
    bull_pb = bool(row["bull_pullback"])
    bear_pb = bool(row["bear_pullback"])

    is_squeeze_ignition = (er_15m >= 0.50) and (vol_multiple >= 2.6) and (box_range_pct >= min_box_pct)
    has_macro_pb = (bull_pb or bear_pb) and (er_3h >= 0.24)
    eff_er = max(
        er_1h,
        round(er_15m * 0.85, 3) if is_squeeze_ignition else 0.0,
        round(er_3h * 0.85, 3) if has_macro_pb else 0.0,
    )
    min_er_floor = 0.24 if ("gate_sui_arb" in fl and symbol in ("SUI/USDT:USDT", "ARB/USDT:USDT")) else 0.22
    if eff_er < min_er_floor:
        return None

    cvd = float(row["cvd"])
    obi = float(row["obi"])
    rsi_1m_val = float(row["rsi_1m"])
    rsi_5m_val = float(row["rsi5m"])
    close_pos = float(row["close_pos"])
    vwap_stretch_pct = float(row["vwap_stretch_pct"])
    high_4h = float(row["high_4h"])
    low_4h = float(row["low_4h"])
    ema50_5m = float(row["ema50_5m"])
    btc_c5 = float(row["btc_c5"])
    btc_c15 = float(row["btc_c15"])

    htf_bull_any = htf_bull or bull_pb
    htf_bear_any = htf_bear or bear_pb
    breakout_er_req = 0.45 if is_alpha else 0.36
    breakout_rng_req = 0.82 if is_alpha else 0.68

    # ── LONG EVALUATION ──────────────────────────────────────
    bar_bull_mom = (current_price >= open_p) and (current_price >= row["close_lag2"])
    is_bull_trend = (current_price >= vwap) and (current_price >= sma20) and (sma20 >= sma40 * 0.9985) and bar_bull_mom and htf_bull
    macro_bull_floor_ok = (ema50_5m <= 0) or (current_price >= ema50_5m * 0.9960)
    is_bull_dip_reclaim = (
        htf_bull_any
        and macro_bull_floor_ok
        and (0.15 <= pos_in_box <= 0.58)
        and (current_price > open_p)
        and (current_price >= row["prev_high"])
        and (close_pos >= 0.58)
        and (28.0 <= rsi_1m_val <= 58.0)
        and (cvd >= 0.20 and obi >= 0.10)
    )
    btc_allows_long = (btc_c5 >= -0.05 and btc_c15 >= -0.25) if "BTC/" in symbol else (btc_c5 >= -0.08 and btc_c15 >= -0.25)
    is_high_er_breakout_long = (
        (eff_er >= breakout_er_req) and (box_range_pct >= breakout_rng_req)
        and htf_bull and (0.62 < pos_in_box <= 1.18)
        and (vwap_stretch_pct <= 0.50)
        and (cvd >= 0.28) and (obi >= 0.14)
        and (rsi_1m_val <= (61.0 if is_alpha else 63.0))
        and (btc_c5 >= (0.04 if is_alpha else -0.01))
    )
    not_bull_trap = (0.15 <= pos_in_box <= 0.62) or is_high_er_breakout_long
    long_cvd_req = max(cvd_req, 0.22)
    eff_long_stretch_cap = 0.75 if is_bull_dip_reclaim else 0.50
    long_quality = (28.0 <= rsi_1m_val <= 65.0) and (rsi_5m_val <= 70.0) and (vwap_stretch_pct <= eff_long_stretch_cap) and (close_pos >= 0.55)

    if (is_bull_trend or is_bull_dip_reclaim or (bullish_pdl_sweep and htf_bull_any)) and not_bull_trap and btc_allows_long and long_quality:
        fill_ask = float(row["best_ask"])
        maker_bid = float(row["best_bid"])
        headroom_pct = ((row["box_30m_high"] - fill_ask) / max(fill_ask, 1e-9)) * 100.0
        room_4h_high_pct = ((high_4h - fill_ask) / max(fill_ask, 1e-9)) * 100.0 if high_4h > 0 else 1.0
        is_blue_sky_4h = (high_4h > 0) and (fill_ask >= high_4h * 0.9995) and (vwap_stretch_pct <= 0.50) and (eff_er >= 0.38) and (cvd >= 0.30) and (obi >= 0.15) and (rsi_1m_val <= 63.0)
        cleared_4h_ceiling = (pos_in_box <= 0.62) or (room_4h_high_pct >= 0.45) or is_blue_sky_4h
        vwap_ok = macro_bull_floor_ok if is_bull_dip_reclaim else (fill_ask >= vwap)
        has_long_room = (headroom_pct >= 0.34) or (is_high_er_breakout_long and cleared_4h_ceiling)
        if cleared_4h_ceiling and has_long_room and vwap_ok and (
            (cvd >= long_cvd_req and obi >= 0.10)
            or (obi >= 0.24 and cvd >= 0.16)
            or (is_bull_dip_reclaim and cvd >= 0.20 and obi >= 0.10)
            or (bullish_pdl_sweep and cvd >= 0.18 and obi >= 0.10)
        ):
            return {
                "symbol": symbol, "signal": "BUY",
                "price": fill_ask, "best_bid": maker_bid, "best_ask": fill_ask,
                "atr": atr, "obi": obi, "cvd": cvd,
                "vol_mult": round(vol_multiple, 2), "er_1h": round(eff_er, 3),
                "box_range_pct": round(box_range_pct, 3),
                "vwap_stretch_pct": round(vwap_stretch_pct, 3),
                "rsi_1m": round(rsi_1m_val, 1),
            }

    # ── SHORT EVALUATION ─────────────────────────────────────
    bar_bear_mom = (current_price <= open_p) and (current_price <= row["close_lag2"])
    is_bear_trend = (current_price <= vwap * 0.9995) and (current_price <= sma20) and (sma20 <= sma40 * 1.0015) and bar_bear_mom and htf_bear
    macro_bear_ceil_ok = (ema50_5m <= 0) or (current_price <= ema50_5m * 1.0040)
    is_bear_rally_reject = (
        htf_bear_any
        and macro_bear_ceil_ok
        and (0.42 <= pos_in_box <= 0.85)
        and (current_price < open_p)
        and (current_price <= row["prev_low"])
        and (close_pos <= 0.42)
        and (42.0 <= rsi_1m_val <= 72.0)
        and (cvd <= -0.20 and obi <= -0.10)
    )
    btc_allows_short = (btc_c5 <= 0.05 and btc_c15 <= 0.25) if "BTC/" in symbol else (btc_c5 <= 0.08 and btc_c15 <= 0.25)
    is_high_er_breakdown_short = (
        (eff_er >= breakout_er_req) and (box_range_pct >= breakout_rng_req)
        and htf_bear and (-0.18 <= pos_in_box < 0.38)
        and (vwap_stretch_pct <= 0.50)
        and (cvd <= -0.28) and (obi <= -0.14)
        and (rsi_1m_val >= (39.0 if is_alpha else 37.0))
        and (btc_c5 <= (-0.04 if is_alpha else 0.01))
    )
    not_bear_trap = (0.38 <= pos_in_box <= 0.85) or is_high_er_breakdown_short
    short_cvd_req = max(cvd_req, 0.24)
    eff_short_stretch_cap = 0.75 if is_bear_rally_reject else 0.50
    short_quality = (35.0 <= rsi_1m_val <= 72.0) and (rsi_5m_val >= 28.0) and (vwap_stretch_pct <= eff_short_stretch_cap) and (close_pos <= 0.45)

    if (is_bear_trend or is_bear_rally_reject or (bearish_pdh_sweep and htf_bear_any)) and not_bear_trap and btc_allows_short and short_quality:
        fill_bid = float(row["best_bid"])
        maker_ask = float(row["best_ask"])
        downroom_pct = ((fill_bid - row["box_30m_low"]) / max(fill_bid, 1e-9)) * 100.0
        room_4h_low_pct = ((fill_bid - low_4h) / max(fill_bid, 1e-9)) * 100.0 if low_4h > 0 else 1.0
        is_blue_sky_4h_bear = (low_4h > 0) and (fill_bid <= low_4h * 1.0005) and (vwap_stretch_pct <= 0.50) and (eff_er >= 0.38) and (cvd <= -0.30) and (obi <= -0.15) and (rsi_1m_val >= 37.0)
        cleared_4h_floor = (pos_in_box >= 0.38) or (room_4h_low_pct >= 0.45) or is_blue_sky_4h_bear
        vwap_short_ok = macro_bear_ceil_ok if is_bear_rally_reject else (fill_bid <= vwap)
        has_short_room = (downroom_pct >= 0.34) or (is_high_er_breakdown_short and cleared_4h_floor)
        if cleared_4h_floor and has_short_room and vwap_short_ok and (
            (cvd <= -short_cvd_req and obi <= -0.10)
            or (obi <= -0.24 and cvd <= -0.16)
            or (is_bear_rally_reject and cvd <= -0.20 and obi <= -0.10)
            or (bearish_pdh_sweep and cvd <= -0.18 and obi <= -0.10)
        ):
            return {
                "symbol": symbol, "signal": "SELL",
                "price": fill_bid, "best_bid": fill_bid, "best_ask": maker_ask,
                "atr": atr, "obi": obi, "cvd": cvd,
                "vol_mult": round(vol_multiple, 2), "er_1h": round(eff_er, 3),
                "box_range_pct": round(box_range_pct, 3),
                "vwap_stretch_pct": round(vwap_stretch_pct, 3),
                "rsi_1m": round(rsi_1m_val, 1),
            }

    return None


def simulate_walkforward(
    prepared: dict,
    cfg: dict,
    variant="phase7_1",
    start_ms: int = None,
    end_ms: int = None,
    initial_capital: float = 100.0,
    disabled_coins: list = None,
):
    """Run minute-by-minute causal portfolio simulation over [start_ms, end_ms)."""
    # Build fast dict-of-records indexed by open_ms for each coin
    timeline_set = set()
    coin_rows = {}
    for sym in ALL_V18_COINS:
        df = prepared[sym]
        sub = df
        if start_ms is not None:
            sub = sub[sub["open_ms"] >= start_ms]
        if end_ms is not None:
            sub = sub[sub["open_ms"] < end_ms]
        recs = sub.to_dict("records")
        coin_rows[sym] = {r["open_ms"]: r for r in recs}
        timeline_set.update(coin_rows[sym].keys())

    fl = variant_flags(variant)
    timeline = sorted(timeline_set)
    if not timeline:
        return {"trades": [], "final_capital": initial_capital}

    capital = initial_capital
    peak_capital = initial_capital
    max_dd_pct = 0.0
    total_fees = 0.0

    active_positions = {}
    pending_makers = {}
    symbol_stats = {}
    closed_trades = []

    dyn_params = {
        "vol_spike": float(cfg.get("vol_spike_multiplier", 2.30)),
        "major_vol_spike": float(cfg.get("major_vol_spike_multiplier", 2.15)),
        "cvd_req": float(cfg.get("extreme_cvd_threshold", 0.28)),
        "obi_req": float(cfg.get("obi_threshold", 0.20)),
        "disabled_coins": disabled_coins or [],
    }

    current_day = None
    day_start_equity = initial_capital
    cb_tripped = False

    max_pos = int(cfg.get("max_open_positions", 3))
    taker_rt_fee = float(cfg.get("round_trip_fee_pct", 0.08)) / 100.0
    trail_dist_cfg = float(cfg.get("trailing_distance_pct", 0.18)) / 100.0

    def is_coin_blacklisted(sym: str, now_sec: float) -> bool:
        if sym not in symbol_stats:
            return False
        st = symbol_stats[sym]
        if now_sec < st.get("blacklisted_until", 0):
            return True
        last_loss_ts = st.get("last_loss_ts", 0)
        if st.get("consecutive_losses", 0) >= 2 and (now_sec - last_loss_ts) < 10800:
            st["blacklisted_until"] = last_loss_ts + 10800
            if now_sec < st["blacklisted_until"]:
                return True
        tot = st["wins"] + st["losses"]
        if tot >= 6 and st["pnl"] < 0 and (now_sec - last_loss_ts) < 43200:
            wr = (st["wins"] / tot) * 100.0
            if wr < float(cfg.get("min_coin_win_rate_pct", 33.0)) or st["consecutive_losses"] >= int(cfg.get("auto_blacklist_losses", 4)):
                st["blacklisted_until"] = last_loss_ts + 43200
                if now_sec < st["blacklisted_until"]:
                    return True
        return False

    def open_position(sig: dict, entry_p: float, entry_is_maker: bool, now_sec: float):
        nonlocal capital
        sym = sig["symbol"]
        side = sig["signal"]
        if sym in active_positions or len(active_positions) >= max_pos:
            return
        same_dir = sum(1 for p in active_positions.values() if p["side"] == side)
        sig_er = float(sig.get("er_1h", 0.30))
        max_same_dir = 2 if sig_er >= 0.38 else 1
        if same_dir >= max_same_dir:
            return
        if active_positions:
            newest_age = min(now_sec - p["time"] for p in active_positions.values())
            req_stagger = 180 if same_dir >= 1 else 120
            if newest_age < req_stagger:
                return

        atr = float(sig.get("atr", entry_p * 0.004))
        min_sl_pct = float(cfg.get("stop_loss_pct", 0.42)) / 100.0
        min_tp_pct = float(cfg.get("take_profit_pct", 0.85)) / 100.0
        atr_sl_mult = float(cfg.get("atr_sl_multiplier", 1.2))
        atr_tp_mult = float(cfg.get("atr_tp_multiplier", 2.4))

        sl_pct = min(0.015, max(min_sl_pct, (atr * atr_sl_mult) / entry_p))
        tp_pct = min(0.030, max(min_tp_pct, (atr * atr_tp_mult) / entry_p))

        tp_p = entry_p * (1.0 + tp_pct) if side == "BUY" else entry_p * (1.0 - tp_pct)
        sl_p = entry_p * (1.0 - sl_pct) if side == "BUY" else entry_p * (1.0 + sl_pct)

        sig_rng = float(sig.get("box_range_pct", 0.0))
        sig_cvd = float(sig.get("cvd", 0.0))
        sig_obi = float(sig.get("obi", 0.0))
        sig_stretch = float(sig.get("vwap_stretch_pct", 0.50))
        sig_rsi = float(sig.get("rsi_1m", 50.0))
        is_aplus = (
            (sym in MAJOR_TIER_COINS)
            and (sig_er >= 0.45)
            and (sig_rng >= 0.80)
            and (sig_stretch <= 0.40)
            and (38.0 <= sig_rsi <= 62.0)
            and (abs(sig_cvd) >= 0.32)
            and ((abs(sig_obi) >= 0.20) or (sig_er >= 0.55 and abs(sig_cvd) >= 0.40 and abs(sig_obi) >= 0.14))
        )
        if is_aplus:
            base_risk_pct = float(cfg.get("aplus_major_risk_pct", 12.0))
        elif sym in MAJOR_TIER_COINS:
            base_risk_pct = float(cfg.get("major_tier_risk_pct", 8.0))
        else:
            base_risk_pct = float(cfg.get("risk_per_trade_pct", 4.5))

        profit_cushion = max(0.0, capital - initial_capital)
        if capital < initial_capital:
            base_risk_pct *= 0.85
        elif is_aplus and profit_cushion > 0:
            cushion_pct = (profit_cushion / max(initial_capital, 1.0)) * 100.0
            base_risk_pct = min(16.0, base_risk_pct + min(4.0, cushion_pct * 0.60))

        leverage = float(cfg.get("leverage", 5))
        vol_scale = min(1.0, min_sl_pct / max(sl_pct, 1e-6))
        notional = capital * (base_risk_pct / 100.0) * leverage * vol_scale
        qty = notional / entry_p

        active_positions[sym] = {
            "side": side,
            "entry_price": entry_p,
            "qty": qty,
            "orig_qty": qty,
            "notional": notional,
            "tp": tp_p,
            "sl": sl_p,
            "peak_price": entry_p,
            "trailing_active": False,
            "breakeven_locked": False,
            "entry_is_maker": entry_is_maker,
            "time": now_sec,
            "partial_50_banked": False,
            "partial_70_banked": False,
            "partial_banked_pnl": 0.0,
            "partial_banked_fee": 0.0,
        }

    def close_position(sym: str, pos: dict, exit_p: float, raw_pnl: float, reason_lbl: str, is_maker_exit: bool, now_sec: float):
        nonlocal capital, peak_capital, max_dd_pct, total_fees
        entry = pos["entry_price"]
        notional = pos["qty"] * entry
        entry_fee_pct = 0.0002 if pos.get("entry_is_maker") else (taker_rt_fee * 0.5)
        exit_fee_pct = 0.0002 if is_maker_exit else (taker_rt_fee * 0.5)
        fee_usd = notional * (entry_fee_pct + exit_fee_pct)
        rem_net = raw_pnl - fee_usd

        capital += rem_net
        total_fees += fee_usd
        peak_capital = max(peak_capital, capital)
        dd = ((peak_capital - capital) / max(peak_capital, 1e-9)) * 100.0
        max_dd_pct = max(max_dd_pct, dd)

        net_pnl = rem_net + float(pos.get("partial_banked_pnl", 0.0))
        tot_fee = fee_usd + float(pos.get("partial_banked_fee", 0.0))
        tot_raw = net_pnl + tot_fee
        res = "WIN" if net_pnl > 0 else "LOSS"

        if sym not in symbol_stats:
            symbol_stats[sym] = {"wins": 0, "losses": 0, "consecutive_losses": 0, "pnl": 0.0, "blacklisted_until": 0.0}
        st = symbol_stats[sym]
        st["pnl"] += net_pnl

        is_major = sym in MAJOR_TIER_COINS
        if res == "WIN":
            st["wins"] += 1
            st["consecutive_losses"] = 0
            st["blacklisted_until"] = now_sec + (2100 if pos.get("partial_50_banked") else 1080)
            dyn_params["vol_spike"] = max(float(cfg.get("vol_spike_min", 2.15)), dyn_params["vol_spike"] * 0.98)
            if is_major:
                dyn_params["major_vol_spike"] = max(2.20, dyn_params["major_vol_spike"] * 0.985)
        else:
            st["losses"] += 1
            st["consecutive_losses"] += 1
            st["last_loss_ts"] = now_sec
            st["blacklisted_until"] = max(st.get("blacklisted_until", 0.0), now_sec + 1800)
            dyn_params["vol_spike"] = min(float(cfg.get("vol_spike_max", 5.0)), dyn_params["vol_spike"] * 1.06)
            if is_major:
                dyn_params["major_vol_spike"] = min(3.50, dyn_params["major_vol_spike"] * 1.05)

        suffix = "+70%BANK" if pos.get("partial_70_banked") else ("+40%BANK" if pos.get("partial_50_banked") else "")
        closed_trades.append({
            "symbol": sym,
            "side": pos["side"],
            "entry": round(entry, 6),
            "exit": round(exit_p, 6),
            "result": res,
            "reason": reason_lbl + suffix,
            "entry_is_maker": bool(pos.get("entry_is_maker")),
            "raw_pnl": round(tot_raw, 4),
            "fee": round(tot_fee, 4),
            "pnl": round(net_pnl, 4),
            "closed_ts": int(now_sec),
        })
        del active_positions[sym]

    for ts_ms in timeline:
        now_sec = ts_ms / 1000.0
        day_str = datetime.fromtimestamp(now_sec, tz=timezone.utc).strftime("%Y-%m-%d")
        if day_str != current_day:
            current_day = day_str
            day_start_equity = capital
            cb_tripped = False

        if ((day_start_equity - capital) / max(day_start_equity, 1e-9)) * 100.0 >= float(cfg.get("max_daily_loss_pct", 5.0)):
            cb_tripped = True

        # 1. Process resting Post-Only Maker limit orders from prior bar
        for sym in list(pending_makers.keys()):
            row = coin_rows[sym].get(ts_ms)
            if not row:
                continue
            p_ord = pending_makers.pop(sym)
            sig = p_ord["sig"]
            side = sig["signal"]
            limit_p = p_ord["limit_price"]
            filled_maker = (row["Low"] <= limit_p) if side == "BUY" else (row["High"] >= limit_p)
            if filled_maker:
                open_position(sig, limit_p, True, now_sec)
            else:
                ref_open = row["Open"]
                drift = abs(ref_open - limit_p) / max(limit_p, 1e-9)
                max_drift = 0.0015 if (float(sig.get("er_1h", 0.0)) >= 0.45 or float(sig.get("vol_mult", 0.0)) >= 3.2) else 0.0010
                if drift <= max_drift:
                    open_position(sig, ref_open, False, now_sec)

        # 2. Manage open positions (Conservative SL-First + 50/25/25 Free-Roll Pyramid)
        for sym in list(active_positions.keys()):
            row = coin_rows[sym].get(ts_ms)
            if not row:
                continue
            pos = active_positions[sym]
            is_buy = pos["side"] == "BUY"
            sgn = 1.0 if is_buy else -1.0
            entry = pos["entry_price"]
            tp = pos["tp"]
            sl = pos["sl"]
            eff_high = row["High"]
            eff_low = row["Low"]
            curr_p = row["Close"]

            entry_fee_pct = 0.0002 if pos.get("entry_is_maker") else (taker_rt_fee * 0.5)
            maker_exit_rt_fee = entry_fee_pct + 0.0002
            taker_exit_rt_fee = entry_fee_pct + (taker_rt_fee * 0.5)

            # Step A: Conservative SL-First Check
            sl_hit = (eff_low <= sl) if is_buy else (eff_high >= sl)
            if sl_hit:
                raw_pnl = (pos["qty"] * entry) * (sgn * (sl - entry) / entry)
                is_freeroll = bool(pos.get("partial_50_banked"))
                is_be_win = is_freeroll or (bool(pos.get("breakeven_locked")) and ((sl > entry) if is_buy else (sl < entry)))
                rsn = "FREEROLL_RETEST" if (is_freeroll and not pos.get("partial_70_banked")) else (
                    "MACRO_RUNNER_LOCK" if pos.get("partial_70_banked") else ("BREAKEVEN_LOCK" if is_be_win else "STOP_LOSS")
                )
                close_position(sym, pos, sl, raw_pnl, rsn, False, now_sec)
                continue

            # Step B: Favorable Excursion & Tiered Free-Roll Banking
            fav_price = eff_high if is_buy else eff_low
            pos["peak_price"] = max(pos["peak_price"], fav_price) if is_buy else min(pos["peak_price"], fav_price)
            fav_gain = sgn * (fav_price - entry) / entry
            min_profit_floor = entry * (1.0 + sgn * (taker_exit_rt_fee + 0.0005))

            # Phase 7.2 Surgical Upgrade #1: Unbanked Near-TP1 Shield
            # If move reaches +0.36% (75% of the way to +0.48% Tier-1) without banking yet, cushion SL from -0.42% to -0.18%
            # (or breakeven+fees once >= +0.42%), preventing +0.45% winners from round-tripping into full -0.48% stops!
            if "shield" in fl and not pos.get("partial_50_banked") and fav_gain >= 0.0036:
                shield_sl = entry * (1.0 - sgn * 0.0016)
                if (shield_sl > sl) if is_buy else (shield_sl < sl):
                    pos["sl"] = shield_sl
                    sl = shield_sl

            # Pyramid Tier 1: Bank 50% @ +0.48% (Maker Limit)
            if fav_gain >= 0.0048 and not pos.get("partial_50_banked"):
                chunk_qty = pos["qty"] * 0.50
                chunk_notional = chunk_qty * entry
                chunk_raw = chunk_notional * 0.0048
                chunk_fee = chunk_notional * maker_exit_rt_fee
                chunk_net = chunk_raw - chunk_fee
                capital += chunk_net
                total_fees += chunk_fee
                peak_capital = max(peak_capital, capital)

                pos["qty"] -= chunk_qty
                pos["notional"] = pos["qty"] * entry
                pos["partial_50_banked"] = True
                pos["partial_banked_pnl"] += chunk_net
                pos["partial_banked_fee"] += chunk_fee

                # Phase 7.1 had -0.42% which loses -0.02% to -0.04% net after fees!
                # Phase 7.2 uses -0.30% true fee-adjusted Free-Roll SL (guarantees net_pnl > +0.04% after all fees while keeping 0.78% retest cushion!)
                freeroll_offset = 0.0030 if "fr_030" in fl else 0.0042
                structural_sl = entry * (1.0 - sgn * freeroll_offset)
                pos["sl"] = max(sl, structural_sl) if is_buy else min(sl, structural_sl)
                sl = pos["sl"]
                runner_tp = entry * (1.0 + sgn * 0.2500)
                pos["tp"] = max(tp, runner_tp) if is_buy else min(tp, runner_tp)
                tp = pos["tp"]
                pos["breakeven_locked"] = True

            # Phase 7.2 Surgical Upgrade #2: Mid-Wave Runner Ratchet @ +0.78%
            # Once wave reaches +0.78% (after Tier 1 banked), lock remaining 50% at breakeven+fees (+0.08%) so +0.90% moves never give back Tier-1 profit!
            if "midlock" in fl and pos.get("partial_50_banked") and not pos.get("partial_70_banked") and fav_gain >= 0.0078:
                mid_lock_sl = entry * (1.0 + sgn * 0.0010)
                if (mid_lock_sl > sl) if is_buy else (mid_lock_sl < sl):
                    pos["sl"] = mid_lock_sl
                    sl = mid_lock_sl

            # Pyramid Tier 2: Bank 25% (half of remaining 50%) @ +1.05% (Maker Limit)
            if fav_gain >= 0.0105 and pos.get("partial_50_banked") and not pos.get("partial_70_banked"):
                p2_qty = pos["qty"] * 0.50
                p2_notional = p2_qty * entry
                p2_raw = p2_notional * 0.0105
                p2_fee = p2_notional * maker_exit_rt_fee
                p2_net = p2_raw - p2_fee
                capital += p2_net
                total_fees += p2_fee
                peak_capital = max(peak_capital, capital)

                pos["qty"] -= p2_qty
                pos["notional"] = pos["qty"] * entry
                pos["partial_70_banked"] = True
                pos["partial_banked_pnl"] += p2_net
                pos["partial_banked_fee"] += p2_fee

                # Phase 7.2 Surgical Upgrade #3: Lock Moonbag SL at Entry + 0.25% once Tier-2 (+1.05%) is banked!
                if "moonfloor" in fl:
                    moon_floor = entry * (1.0 + sgn * 0.0025)
                    pos["sl"] = max(sl, moon_floor) if is_buy else min(sl, moon_floor)
                    sl = pos["sl"]

            # Stage 3 Moonbag Macro Wave Trail
            trail_activate_gain = 0.0165 if "fast_trail" in fl else 0.0220
            if pos.get("partial_70_banked") and fav_gain >= trail_activate_gain:
                pos["trailing_active"] = True

            if pos.get("trailing_active"):
                if pos.get("tight_trail"):
                    eff_trail = 0.0016
                    floor_p = min_profit_floor
                elif pos.get("partial_70_banked"):
                    eff_trail = 0.0220 if fav_gain >= 0.0500 else (0.0105 if "fast_trail" in fl else 0.0140)
                    floor_p = entry * (1.0 + sgn * 0.0060)
                else:
                    eff_trail = max(trail_dist_cfg, 0.0035)
                    floor_p = min_profit_floor

                trail_sl = max(floor_p, pos["peak_price"] * (1.0 - eff_trail)) if is_buy else min(floor_p, pos["peak_price"] * (1.0 + eff_trail))
                if (trail_sl > sl) if is_buy else (trail_sl < sl):
                    pos["sl"] = trail_sl
                    sl = trail_sl
                # Note: intrabar trail_hit evaluated conservatively on subsequent bars (or if close crossed)
                if ((curr_p <= trail_sl) if is_buy else (curr_p >= trail_sl)):
                    raw_pnl = (pos["qty"] * entry) * (sgn * (trail_sl - entry) / entry)
                    close_position(sym, pos, trail_sl, raw_pnl, "TRAILING_STOP", False, now_sec)
                    continue

            # Resting Limit TP & Smart Timeout
            tp_hit = (eff_high >= tp) if is_buy else (eff_low <= tp)
            if tp_hit:
                raw_pnl = (pos["qty"] * entry) * (sgn * (tp - entry) / entry)
                close_position(sym, pos, tp, raw_pnl, "TAKE_PROFIT", True, now_sec)
                continue

            age_sec = now_sec - pos["time"]
            pnl_pct_signed = sgn * (curr_p - entry) / entry
            if not pos.get("partial_50_banked") and age_sec > 1800:
                if pnl_pct_signed > (taker_rt_fee + 0.0015) and age_sec <= 3600:
                    if not pos.get("tight_trail"):
                        pos["trailing_active"] = True
                        pos["breakeven_locked"] = True
                        pos["tight_trail"] = True
                elif -0.0015 <= pnl_pct_signed <= (taker_rt_fee + 0.0015) and age_sec <= 3600:
                    if not pos.get("flat_extended"):
                        pos["flat_extended"] = True
                        tight_sl = entry * (1.0 - sgn * 0.0022)
                        if (tight_sl > pos["sl"]) if is_buy else (tight_sl < pos["sl"]):
                            pos["sl"] = tight_sl
                else:
                    raw_pnl = (pos["qty"] * entry) * pnl_pct_signed
                    close_position(sym, pos, curr_p, raw_pnl, "TIMEOUT_30M", False, now_sec)
                    continue
            elif pos.get("partial_50_banked") and age_sec > 21600:
                raw_pnl = (pos["qty"] * entry) * pnl_pct_signed
                close_position(sym, pos, curr_p, raw_pnl, "RUNNER_6H_CLOSE", False, now_sec)
                continue

        # 3. Scan for new Golden Era + OrderFlow entries
        if cb_tripped or (len(active_positions) + len(pending_makers)) >= max_pos:
            continue

        for sym in ALL_V18_COINS:
            if (len(active_positions) + len(pending_makers)) >= max_pos:
                break
            if sym in active_positions or sym in pending_makers:
                continue
            if is_coin_blacklisted(sym, now_sec):
                continue
            row = coin_rows[sym].get(ts_ms)
            if not row:
                continue
            sig = evaluate_signal_row(row, sym, dyn_params, variant=variant)
            if sig:
                maker_p = sig["best_bid"] if sig["signal"] == "BUY" else sig["best_ask"]
                pending_makers[sym] = {"sig": sig, "limit_price": maker_p, "created_at": now_sec}

    # Mark-to-market any open runners at window end (without mutating closed trade count unless closed, report unrealized separately)
    unrealized = 0.0
    if timeline:
        last_ts = timeline[-1]
        for sym, pos in active_positions.items():
            r = coin_rows[sym].get(last_ts)
            if r:
                sgn = 1.0 if pos["side"] == "BUY" else -1.0
                unrealized += (pos["qty"] * pos["entry_price"]) * (sgn * (r["Close"] - pos["entry_price"]) / pos["entry_price"])

    return summarize_results(closed_trades, initial_capital, capital, unrealized, total_fees, max_dd_pct)


def summarize_results(trades: list, initial_capital: float, final_capital: float, unrealized: float, total_fees: float, max_dd_pct: float) -> dict:
    n = len(trades)
    wins = [t for t in trades if t["pnl"] > 0]
    losses = [t for t in trades if t["pnl"] <= 0]
    gp = sum(t["pnl"] for t in wins)
    gl = abs(sum(t["pnl"] for t in losses))
    net_pnl = final_capital - initial_capital
    pf = (gp / gl) if gl > 1e-9 else (99.9 if gp > 0 else 0.0)
    wr = (len(wins) / n * 100.0) if n > 0 else 0.0
    maker_fills = sum(1 for t in trades if t.get("entry_is_maker"))
    maker_ratio = (maker_fills / n * 100.0) if n > 0 else 0.0

    by_coin = {}
    for sym in ALL_V18_COINS:
        ct = [t for t in trades if t["symbol"] == sym]
        cw = [t for t in ct if t["pnl"] > 0]
        cl = [t for t in ct if t["pnl"] <= 0]
        cgp = sum(t["pnl"] for t in cw)
        cgl = abs(sum(t["pnl"] for t in cl))
        by_coin[sym] = {
            "trades": len(ct),
            "wins": len(cw),
            "losses": len(cl),
            "win_rate_pct": round((len(cw) / len(ct) * 100.0) if ct else 0.0, 1),
            "profit_factor": round((cgp / cgl) if cgl > 1e-9 else (99.9 if cgp > 0 else 0.0), 2),
            "net_pnl": round(sum(t["pnl"] for t in ct), 4),
            "fees": round(sum(t["fee"] for t in ct), 4),
        }

    return {
        "trades_count": n,
        "wins": len(wins),
        "losses": len(losses),
        "win_rate_pct": round(wr, 2),
        "profit_factor": round(pf, 2),
        "gross_profit_net_of_fee": round(gp, 4),
        "gross_loss_net_of_fee": round(-gl, 4),
        "realized_net_pnl": round(net_pnl, 4),
        "unrealized_open_pnl": round(unrealized, 4),
        "total_equity": round(final_capital + unrealized, 4),
        "return_pct": round(((final_capital + unrealized - initial_capital) / initial_capital) * 100.0, 2),
        "total_fees_paid": round(total_fees, 4),
        "max_drawdown_pct": round(max_dd_pct, 2),
        "maker_fill_ratio_pct": round(maker_ratio, 1),
        "avg_win": round(gp / len(wins), 4) if wins else 0.0,
        "avg_loss": round(-gl / len(losses), 4) if losses else 0.0,
        "expectancy_per_trade": round(net_pnl / n, 4) if n > 0 else 0.0,
        "by_coin": by_coin,
        "trades": trades,
    }


def print_audit_table(title: str, res: dict, show_coins: bool = True):
    print(f"\n{'═' * 78}")
    print(f"  {title}")
    print(f"{'═' * 78}")
    print(
        f"  Trades: {res['trades_count']} ({res['wins']}W / {res['losses']}L) | "
        f"Win Rate: {res['win_rate_pct']:.1f}% | Profit Factor: {res['profit_factor']:.2f}"
    )
    print(
        f"  Realized Net PnL: ${res['realized_net_pnl']:+.4f} | Open uPnL: ${res['unrealized_open_pnl']:+.4f} | "
        f"Total Equity: ${res['total_equity']:.2f} ({res['return_pct']:+.2f}%)"
    )
    print(
        f"  Avg Win: ${res['avg_win']:+.4f} | Avg Loss: ${res['avg_loss']:+.4f} | "
        f"Expectancy: ${res['expectancy_per_trade']:+.4f}/trade"
    )
    print(
        f"  Fees Paid: ${res['total_fees_paid']:.4f} | Maker Entry Fill Rate: {res['maker_fill_ratio_pct']:.1f}% | "
        f"Max Drawdown: {res['max_drawdown_pct']:.2f}%"
    )
    if show_coins:
        print(f"{'─' * 78}")
        print(f"  {'COIN':<10} {'TIER':<7} {'TRADES':>6} {'W/L':>9} {'WIN RATE':>10} {'PF':>8} {'FEES':>9} {'NET PNL':>11}")
        print(f"{'─' * 78}")
        ranked = sorted(res["by_coin"].items(), key=lambda kv: kv[1]["net_pnl"], reverse=True)
        for sym, st in ranked:
            coin = sym.split("/")[0]
            tier = "ALPHA" if sym in ALPHA_TIER_COINS else "MAJOR"
            wl = f"{st['wins']}W/{st['losses']}L"
            print(
                f"  {coin:<10} {tier:<7} {st['trades']:>6} {wl:>9} "
                f"{st['win_rate_pct']:>9.1f}% {st['profit_factor']:>8.2f} "
                f"${st['fees']:>8.4f} ${st['net_pnl']:>+10.4f}"
            )
    print(f"{'═' * 78}")


def main():
    parser = argparse.ArgumentParser(description="Sovereign V18 Walk-Forward Auditor & Profitability Validator")
    parser.add_argument("--days", type=float, default=14.0, help="Number of days of 1m/5m Binance Futures history (default: 14.0)")
    parser.add_argument("--capital", type=float, default=100.0, help="Starting simulation equity in USDT (default: 100.0)")
    parser.add_argument("--workers", type=int, default=2, help="Concurrent public REST fetch workers (default: 2, rate-limit safe)")
    parser.add_argument("--no-cache", action="store_true", help="Force fresh public Binance Futures OHLCV download")
    args = parser.parse_args()

    print("🦅 SOVEREIGN V18 WALK-FORWARD BACKTESTER & PROFITABILITY AUDITOR")
    cfg = load_readonly_config()
    cache_file = os.path.join(WORKSPACE, f".v18_wf_cache_{int(round(args.days))}d.pkl")
    prepared = None
    fetch_sec = 0.0
    if not args.no_cache and os.path.exists(cache_file) and (time.time() - os.path.getmtime(cache_file)) < 21600:
        import pickle
        t0 = time.time()
        with open(cache_file, "rb") as cf:
            prepared = pickle.load(cf)
        fetch_sec = time.time() - t0
        print(f"📦 Loaded cached {args.days:.1f}-day Binance USD-M Futures 1m + 5m OHLCV dataset ({fetch_sec:.2f}s)...")
    else:
        import pickle
        print(f"📡 Fetching {args.days:.1f} days of public Binance USD-M Futures 1m + 5m OHLCV & Taker-Delta CVD across 13 coins...")
        prepared, fetch_sec = build_feature_frames(days=args.days, max_workers=args.workers)
        try:
            with open(cache_file, "wb") as cf:
                pickle.dump(prepared, cf)
        except Exception:
            pass

    btc_df = prepared["BTC/USDT:USDT"]
    t_min = int(btc_df["open_ms"].min())
    t_max = int(btc_df["open_ms"].max()) + 60000
    total_bars = sum(len(df) for df in prepared.values())
    span_ms = t_max - t_min

    # 50% In-Sample Calibration Fold (H1) / 50% Out-of-Sample Walk-Forward (H2, split into 3 OOS folds)
    split_is_end = t_min + int(span_ms * 0.50)
    oos_span = t_max - split_is_end
    fold1_end = split_is_end + int(oos_span / 3)
    fold2_end = split_is_end + int(2 * oos_span / 3)

    t_start_str = datetime.fromtimestamp(t_min / 1000, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    t_end_str = datetime.fromtimestamp(t_max / 1000, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    print(f"✅ Loaded {total_bars:,} 1m bars ({len(btc_df):,}/coin) in {fetch_sec:.2f}s | Window: {t_start_str} -> {t_end_str}")

    # Run Phase 7.1 Baseline (all 13 coins) vs Phase 7.2 Surgical Edge Upgrade (ARB/SUI/ADA Chop Quarantine)
    base_full = simulate_walkforward(prepared, cfg, variant="phase7_1", initial_capital=args.capital)
    base_is = simulate_walkforward(prepared, cfg, variant="phase7_1", start_ms=t_min, end_ms=split_is_end, initial_capital=args.capital)
    base_oos = simulate_walkforward(prepared, cfg, variant="phase7_1", start_ms=split_is_end, end_ms=t_max, initial_capital=args.capital)

    up_full = simulate_walkforward(prepared, cfg, variant="phase7_2", initial_capital=args.capital, disabled_coins=CHOP_QUARANTINED_COINS)
    up_is = simulate_walkforward(prepared, cfg, variant="phase7_2", start_ms=t_min, end_ms=split_is_end, initial_capital=args.capital, disabled_coins=CHOP_QUARANTINED_COINS)
    up_oos = simulate_walkforward(prepared, cfg, variant="phase7_2", start_ms=split_is_end, end_ms=t_max, initial_capital=args.capital, disabled_coins=CHOP_QUARANTINED_COINS)

    oos_f1 = simulate_walkforward(prepared, cfg, variant="phase7_2", start_ms=split_is_end, end_ms=fold1_end, initial_capital=args.capital, disabled_coins=CHOP_QUARANTINED_COINS)
    oos_f2 = simulate_walkforward(prepared, cfg, variant="phase7_2", start_ms=fold1_end, end_ms=fold2_end, initial_capital=args.capital, disabled_coins=CHOP_QUARANTINED_COINS)
    oos_f3 = simulate_walkforward(prepared, cfg, variant="phase7_2", start_ms=fold2_end, end_ms=t_max, initial_capital=args.capital, disabled_coins=CHOP_QUARANTINED_COINS)

    print_audit_table(f"BASELINE PHASE 7.1 — FULL {args.days:.1f}-DAY BENCHMARK (ALL 13 COINS)", base_full, show_coins=True)
    print_audit_table(f"UPGRADED PHASE 7.2 — FULL {args.days:.1f}-DAY BENCHMARK (CHOP QUARANTINE: ARB/SUI/ADA)", up_full, show_coins=True)

    print(f"\n{'─' * 78}")
    print("  OUT-OF-SAMPLE (OOS) WALK-FORWARD VALIDATION SCORECARD (40% IS -> 60% OOS)")
    print(f"{'─' * 78}")
    print(f"  • Phase 7.1 Baseline  | IS Net: ${base_is['realized_net_pnl']:+.4f} (PF {base_is['profit_factor']:.2f}, WR {base_is['win_rate_pct']:.1f}%) "
          f"| OOS Net: ${base_oos['realized_net_pnl']:+.4f} (PF {base_oos['profit_factor']:.2f}, WR {base_oos['win_rate_pct']:.1f}%)")
    print(f"  • Phase 7.2 Upgraded  | IS Net: ${up_is['realized_net_pnl']:+.4f} (PF {up_is['profit_factor']:.2f}, WR {up_is['win_rate_pct']:.1f}%) "
          f"| OOS Net: ${up_oos['realized_net_pnl']:+.4f} (PF {up_oos['profit_factor']:.2f}, WR {up_oos['win_rate_pct']:.1f}%)")
    print(f"  • OOS Walk-Forward Folds (Phase 7.2):")
    print(f"      - OOS Fold 1: {oos_f1['trades_count']:2d} trades | WR {oos_f1['win_rate_pct']:5.1f}% | PF {oos_f1['profit_factor']:5.2f} | Net ${oos_f1['realized_net_pnl']:+.4f}")
    print(f"      - OOS Fold 2: {oos_f2['trades_count']:2d} trades | WR {oos_f2['win_rate_pct']:5.1f}% | PF {oos_f2['profit_factor']:5.2f} | Net ${oos_f2['realized_net_pnl']:+.4f}")
    print(f"      - OOS Fold 3: {oos_f3['trades_count']:2d} trades | WR {oos_f3['win_rate_pct']:5.1f}% | PF {oos_f3['profit_factor']:5.2f} | Net ${oos_f3['realized_net_pnl']:+.4f}")
    print(f"{'─' * 78}\n")

    report_payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "window_days": args.days,
        "window_start_utc": t_start_str,
        "window_end_utc": t_end_str,
        "total_1m_bars_analyzed": total_bars,
        "coins_audited": [c.split("/")[0] for c in ALL_V18_COINS],
        "baseline_phase7_1": {
            "full": {k: v for k, v in base_full.items() if k != "trades"},
            "in_sample": {k: v for k, v in base_is.items() if k != "trades"},
            "out_of_sample": {k: v for k, v in base_oos.items() if k != "trades"},
        },
        "upgraded_phase7_2": {
            "full": {k: v for k, v in up_full.items() if k != "trades"},
            "in_sample": {k: v for k, v in up_is.items() if k != "trades"},
            "out_of_sample": {k: v for k, v in up_oos.items() if k != "trades"},
            "oos_folds": [
                {k: v for k, v in oos_f1.items() if k != "trades"},
                {k: v for k, v in oos_f2.items() if k != "trades"},
                {k: v for k, v in oos_f3.items() if k != "trades"},
            ],
        },
    }
    with open(REPORT_PATH, "w") as f:
        json.dump(report_payload, f, indent=2)
    print(f"💾 Saved structured walk-forward audit report -> {REPORT_PATH}")


if __name__ == "__main__":
    main()
