import pandas as pd
import numpy as np
import time
import json
import os
import ccxt
import warnings
from datetime import datetime
from dotenv import load_dotenv
from proxy_manager import ProxyManager

warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────────────────────
# TIERED ASSET ALLOCATION (Phase 5 Institutional Pruned Universe)
# Purged slow laggards AXS & LPT; prioritized high-liquidity BTC/ETH first.
# ─────────────────────────────────────────────────────────────
ALPHA_TIER_COINS = [
    "WCT/USDT:USDT", "INIT/USDT:USDT", "KAIA/USDT:USDT",
]

MAJOR_TIER_COINS = [
    "BTC/USDT:USDT",  "ETH/USDT:USDT",  "SOL/USDT:USDT",  "AVAX/USDT:USDT",
    "LINK/USDT:USDT", "SUI/USDT:USDT",  "NEAR/USDT:USDT", "ADA/USDT:USDT",
    "ARB/USDT:USDT",  "DOT/USDT:USDT",  "DOGE/USDT:USDT", "BNB/USDT:USDT",
    "OP/USDT:USDT",
]

TOP_PERFORMING_COINS = ALPHA_TIER_COINS + MAJOR_TIER_COINS

# Phase 8.2 Live-Validated Elite-4 Majors (Option A):
# 63-trade live Tokyo forensic audit proved focusing 15m pullback strictly on the
# 4 proven live winners (OP, DOGE, LINK, SOL) while raising ADX >= 25.0 & ATR% >= 0.22
# eliminates holiday/weekend chop losses from DOT, BNB, and ETH while keeping BTC as macro compass.
CORE_7_MAJORS = {
    "SOL/USDT:USDT", "LINK/USDT:USDT",
    "DOGE/USDT:USDT", "OP/USDT:USDT",
}
CHOP_QUARANTINED_COINS = {
    "ARB/USDT:USDT", "SUI/USDT:USDT", "ADA/USDT:USDT",
    "WCT/USDT:USDT", "INIT/USDT:USDT", "KAIA/USDT:USDT",
}

PNL_LOG_FILE      = "v18_pnl_log.json"
POSITIONS_FILE    = "v18_active_positions.json"
COMMANDS_FILE     = "v18_commands.json"
SESSION_FILE      = "v18_session_equity.json"
REGIME_STATE_FILE = "v18_regime_state.json"
STABLE_EXCLUDED_BASES = {
    "BTC", "USDC", "FDUSD", "TUSD", "BUSD", "USDP", "DAI",
    "USDT", "PAXG", "EUR", "GBP", "AEUR", "USTC", "MAGMA",
}
PHASE11_STRATS = ("1H_LIQ_SWEEP", "1H_SQUEEZE_BO", "1H_RS_MOMENTUM")


class OrderFlowScalperV18:
    def __init__(self, initial_capital=100):
        self.initial_capital = initial_capital
        self.capital = initial_capital
        self.positions = {}
        self.trades = []

        self.config_file = "v18_config.json"
        self.load_config()

        # ── Persistent State ──────────────────────────────────
        self._cache = {}
        self._cache_ttl = 20
        self.active_sim_positions = {}
        self.pending_maker_orders = {}
        self.sim_history = []
        self.session_wins = 0
        self.session_losses = 0
        self.session_pnl = 0.0
        self.total_fees_paid = 0.0
        self.last_signal_log_ts = {}  # Prevent duplicate signal spam

        # Load previous P&L & active positions so restarts don't lose progress
        self._load_pnl_state()
        self._load_active_positions()

        # ── Daily Loss Circuit Breaker Baseline ───────────────
        self.max_daily_loss_pct = self.config.get("max_daily_loss_pct", 5.0)
        self.session_start_equity = self._load_or_init_daily_equity()
        self.circuit_breaker_tripped = False

        # ── Phase 10/11 Dynamic Regime & 3-Loss Safety Brake ──
        self.dynamic_hot_coins = []
        self.dynamic_hot_details = {}
        self.rs_momentum_coins = []
        self.rs_momentum_details = {}
        self.btc_4h_dir = 0
        self.last_hot_refresh_ts = 0.0
        self.consec_losses_global = 0
        self.global_pause_until = 0.0
        self._load_regime_state()

        # ── Dynamic AI Parameters per Coin Tier ───────────────
        self.dynamic_params = {
            "vol_spike":       self.config.get('vol_spike_multiplier', 2.6),
            "major_vol_spike": self.config.get('major_vol_spike_multiplier', 3.5),
            "cvd_req":         self.config.get('extreme_cvd_threshold', 0.25),
            "obi_req":         self.config.get('obi_threshold', 0.20),
        }

        # ── Auto-Blacklist Sentinel & Macro BTC Regime Tracking ─
        self.symbol_stats = {}
        self.btc_5m_change_pct = 0.0
        self.btc_15m_change_pct = 0.0
        self._init_symbol_stats()

        load_dotenv()
        self.api_key    = os.getenv("BINANCE_API_KEY")
        self.api_secret = os.getenv("BINANCE_SECRET")
        self.is_live    = bool(self.config.get("live_mode", False))

        if self.is_live:
            print("\n" + "!" * 60)
            print("!!! WARNING: V18 GOLDEN ERA LIVE TRADING MODE IS ACTIVE !!!")
            print("!" * 60 + "\n")

        market_config = {
            'enableRateLimit': True,
            'timeout': 5000,
            'options': {
                'defaultType': 'future',
                'adjustForTimeDifference': True,
                'recvWindow': 10000,
                'fetchCurrencies': False
            }
        }
        proxy = os.getenv("BINANCE_PROXY")
        if proxy:
            market_config['proxies'] = {'http': proxy, 'https': proxy}
            print(f"🌐 [V18] Proxy armed: {proxy[:15]}...")

        # Keep market_exch strictly public (no SAPI private calls on load_markets!)
        self.market_exch = ccxt.binanceusdm(market_config)

        live_config = {
            'enableRateLimit': True,
            'timeout': 5000,
            'options': {
                'defaultType': 'future',
                'adjustForTimeDifference': True,
                'recvWindow': 10000,
                'fetchCurrencies': False
            }
        }
        if proxy:
            live_config['proxies'] = {'http': proxy, 'https': proxy}
        if self.api_key and self.api_secret:
            live_config.update({'apiKey': self.api_key, 'secret': self.api_secret})

        self.exchange  = ccxt.binanceusdm(live_config)
        self.proxy_mgr = ProxyManager(skip_init=True)
        if self.is_live:
            self.sync_live_wallet_balance()

    def sync_live_wallet_balance(self):
        """Sync self.capital with actual Binance USD-M Futures total wallet balance when in live_mode."""
        if not self.is_live or not self.api_key or not self.api_secret:
            return self.capital
        try:
            bal = self.exchange.fetch_balance()
            usdt_total = float(bal.get("USDT", {}).get("total", 0) or bal.get("total", {}).get("USDT", 0) or 0)
            if usdt_total > 0:
                self.capital = usdt_total
                print(f"💳 [LIVE WALLET SYNC] Actual Binance Futures USDT Equity: ${self.capital:.2f}")
        except Exception as e:
            print(f"⚠️ [LIVE WALLET SYNC] Could not fetch live balance: {e}")
        return self.capital

    def update_btc_macro(self):
        """Pre-scan BTC 5m and 15m momentum (cached 8s) so altcoins never evaluate stale BTC state."""
        try:
            cache_key = "btc_macro"
            now = time.time()
            if cache_key in self._cache and (now - self._cache[cache_key]['time']) < 8:
                val = self._cache[cache_key]['val']
                self.btc_5m_change_pct = val["c5"]
                self.btc_15m_change_pct = val["c15"]
                return val

            ohlcv = self.market_exch.fetch_ohlcv("BTC/USDT:USDT", '1m', limit=18)
            if not ohlcv or len(ohlcv) < 16:
                return {"c5": self.btc_5m_change_pct, "c15": self.btc_15m_change_pct}

            closes = [float(c[4]) for c in ohlcv]
            curr = closes[-1]
            c5 = ((curr - closes[-6]) / closes[-6]) * 100.0 if closes[-6] > 0 else 0.0
            c15 = ((curr - closes[-16]) / closes[-16]) * 100.0 if closes[-16] > 0 else 0.0
            self.btc_5m_change_pct = c5
            self.btc_15m_change_pct = c15
            val = {"c5": c5, "c15": c15}
            self._cache[cache_key] = {'val': val, 'time': now}
            return val
        except Exception:
            return {"c5": self.btc_5m_change_pct, "c15": self.btc_15m_change_pct}

    def _is_funding_rate_safe(self, symbol, side):
        """Safeguard #4: Block opening a position right into an extreme perpetual funding fee spike (> 0.15%)."""
        try:
            cache_key = f"fund_{symbol}"
            now = time.time()
            if cache_key in self._cache and (now - self._cache[cache_key]['time']) < 120:
                fr_data = self._cache[cache_key]['val']
            else:
                fr_data = self.market_exch.fetch_funding_rate(symbol)
                self._cache[cache_key] = {'val': fr_data, 'time': now}
            rate = float(fr_data.get('fundingRate') or 0.0)  # e.g. 0.0015 = 0.15%
            # Longs pay positive funding; Shorts pay negative funding
            if side == "BUY" and rate > 0.0015:
                print(f"🛡️ [FUNDING GUARD] Blocked BUY on {symbol}: extreme positive funding ({rate*100:+.3f}% > +0.15%)")
                return False
            if side == "SELL" and rate < -0.0015:
                print(f"🛡️ [FUNDING GUARD] Blocked SELL on {symbol}: extreme negative funding ({rate*100:+.3f}% < -0.15%)")
                return False
            return True
        except Exception:
            return True

    # ── Config ────────────────────────────────────────────────
    def load_config(self):
        default_config = {
            "risk_per_trade_pct": 10.0,
            "major_tier_risk_pct": 4.0,
            "max_open_positions": 3,
            "leverage": 5,
            "vol_spike_multiplier": 2.6,
            "major_vol_spike_multiplier": 3.5,
            "extreme_cvd_threshold": 0.25,
            "obi_threshold": 0.20,
            "take_profit_pct": 0.9,
            "stop_loss_pct": 0.45,
            "atr_sl_multiplier": 1.2,
            "atr_tp_multiplier": 2.4,
            "trailing_stop_enabled": True,
            "trailing_trigger_pct": 0.5,
            "trailing_distance_pct": 0.25,
            "breakeven_trigger_pct": 0.4,
            "round_trip_fee_pct": 0.08,
            "midday_chop_filter_enabled": True,
            "auto_blacklist_losses": 4,
            "min_coin_win_rate_pct": 33.0,
            "max_daily_loss_pct": 5.0,
            "ai_learning_enabled": True,
            "vol_spike_min": 1.8,
            "vol_spike_max": 5.0,
            "compounding_enabled": True,
            "live_mode": False
        }
        if os.path.exists(self.config_file):
            try:
                with open(self.config_file, 'r') as f:
                    self.config = {**default_config, **json.load(f)}
            except Exception as e:
                print(f"⚠️ [V18] Config Error: {e}")
                self.config = default_config
        else:
            self.config = default_config
            with open(self.config_file, 'w') as f:
                json.dump(default_config, f, indent=4)
        return self.config

    # ── Daily Equity & Circuit Breaker ────────────────────────
    def _load_or_init_daily_equity(self):
        today = datetime.now().strftime("%Y-%m-%d")
        if os.path.exists(SESSION_FILE):
            try:
                with open(SESSION_FILE, "r") as f:
                    d = json.load(f)
                if d.get("date") == today and d.get("start_equity", 0) > 0:
                    return float(d["start_equity"])
            except Exception:
                pass
        with open(SESSION_FILE, "w") as f:
            json.dump({"date": today, "start_equity": self.capital, "peak_equity": self.capital}, f)
        return self.capital

    def check_daily_circuit_breaker(self):
        """Enforce Golden Era 5% Daily Loss Circuit Breaker with automatic daily reset."""
        today = datetime.now().strftime("%Y-%m-%d")
        try:
            if os.path.exists(SESSION_FILE):
                with open(SESSION_FILE, "r") as f:
                    d = json.load(f)
                if d.get("date") != today:
                    self.session_start_equity = self.capital
                    self.circuit_breaker_tripped = False
                    with open(SESSION_FILE, "w") as f:
                        json.dump({"date": today, "start_equity": self.capital, "peak_equity": self.capital}, f)
                    return False
                peak = max(float(d.get("peak_equity", self.capital)), self.capital)
                if peak > float(d.get("peak_equity", 0)):
                    d["peak_equity"] = peak
                    with open(SESSION_FILE, "w") as f:
                        json.dump(d, f)
        except Exception:
            pass

        drawdown_pct = ((self.session_start_equity - self.capital) / max(self.session_start_equity, 1e-6)) * 100.0
        max_dd = self.config.get("max_daily_loss_pct", 5.0)
        if drawdown_pct >= max_dd:
            if not self.circuit_breaker_tripped:
                print(f"🚨 [CIRCUIT BREAKER] Daily drawdown {drawdown_pct:.2f}% >= {max_dd:.1f}% limit. Halting new entries today!")
                self.circuit_breaker_tripped = True
            return True
        self.circuit_breaker_tripped = False
        return False

    # ── Persistent P&L & Active Positions ─────────────────────
    def _load_pnl_state(self):
        if os.path.exists(PNL_LOG_FILE):
            try:
                with open(PNL_LOG_FILE, 'r') as f:
                    state = json.load(f)
                self.capital         = state.get("capital", self.initial_capital)
                self.session_wins    = state.get("total_wins", 0)
                self.session_losses  = state.get("total_losses", 0)
                self.session_pnl     = state.get("total_pnl", 0.0)
                self.total_fees_paid = state.get("total_fees_paid", 0.0)
                self.sim_history     = state.get("trades", [])
                print(f"📂 [V18] Restored state: Capital=${self.capital:.2f} "
                      f"| Trades={self.session_wins+self.session_losses} "
                      f"| WR={self._win_rate():.0f}%")
            except Exception as e:
                print(f"⚠️ [V18] PnL restore failed: {e}")

    def _save_pnl_state(self):
        state = {
            "capital":         self.capital,
            "initial_capital": self.initial_capital,
            "total_pnl":       round(self.session_pnl, 4),
            "total_fees_paid": round(self.total_fees_paid, 4),
            "total_wins":      self.session_wins,
            "total_losses":    self.session_losses,
            "win_rate":        round(self._win_rate(), 1),
            "last_updated":    datetime.now().isoformat(),
            "trades":          self.sim_history[-300:]
        }
        with open(PNL_LOG_FILE, 'w') as f:
            json.dump(state, f, indent=2)

    def _load_active_positions(self):
        if os.path.exists(POSITIONS_FILE):
            try:
                with open(POSITIONS_FILE, 'r') as f:
                    self.active_sim_positions = json.load(f)
            except Exception:
                self.active_sim_positions = {}

    def _save_active_positions(self):
        try:
            with open(POSITIONS_FILE, 'w') as f:
                json.dump(self.active_sim_positions, f, indent=2)
        except Exception as e:
            print(f"⚠️ [V18] Failed saving active positions: {e}")

    # ── Dashboard Interactive Command Queue ───────────────────
    def process_dashboard_commands(self, latest_prices=None):
        """Process manual TP/SL updates, manual trade entries, and position terminations from the UI."""
        if not os.path.exists(COMMANDS_FILE):
            return
        try:
            with open(COMMANDS_FILE, "r") as f:
                cmds = json.load(f)
            if not cmds:
                return
            # Clear file immediately
            with open(COMMANDS_FILE, "w") as f:
                json.dump([], f)
        except Exception:
            return

        for cmd in cmds:
            action = cmd.get("action")
            symbol = cmd.get("symbol")
            if not action or not symbol:
                continue

            if action == "CLOSE_POSITION":
                if self.is_live:
                    self.close_live_position(symbol)
                if symbol in self.active_sim_positions:
                    pos = self.active_sim_positions[symbol]
                    exit_p = (latest_prices or {}).get(symbol, pos.get("current_price", pos["entry_price"]))
                    entry = pos["entry_price"]
                    side = pos["side"]
                    pnl_pct = ((exit_p - entry) / entry) if side == "BUY" else ((entry - exit_p) / entry)
                    raw_pnl = (pos["qty"] * entry) * pnl_pct
                    res_label = "WIN" if raw_pnl > 0 else "LOSS"
                    print(f"🚨 [UI TERMINATE] Manually closing {symbol} @ {exit_p:.6g}")
                    self._close_sim_trade(symbol, pos, exit_p, res_label, raw_pnl, "MANUAL_CLOSE")

            elif action == "UPDATE_TPSL":
                new_tp = float(cmd.get("tp", 0))
                new_sl = float(cmd.get("sl", 0))
                if self.is_live:
                    side = cmd.get("side", "BUY")
                    self.update_live_tp_sl(symbol, side, new_tp, new_sl)
                if symbol in self.active_sim_positions:
                    if new_tp > 0:
                        self.active_sim_positions[symbol]["tp"] = new_tp
                    if new_sl > 0:
                        self.active_sim_positions[symbol]["sl"] = new_sl
                    self._save_active_positions()
                    print(f"🛰️ [UI ATOMIC UPDATE] {symbol} -> TP: {new_tp:.6g} | SL: {new_sl:.6g}")

            elif action == "OPEN_MANUAL":
                side = cmd.get("side", "BUY")
                price = float(cmd.get("price", 0))
                tp = float(cmd.get("tp", 0))
                sl = float(cmd.get("sl", 0))
                if price > 0:
                    sig_data = {
                        "symbol": symbol,
                        "signal": side,
                        "price": price,
                        "custom_tp": tp if tp > 0 else None,
                        "custom_sl": sl if sl > 0 else None,
                        "strategy": "MANUAL",
                        "reasons": ["👤 MANUAL COMMAND CONSOLE ENTRY"]
                    }
                    self.execute_scalp(sig_data)

    def _win_rate(self):
        total = self.session_wins + self.session_losses
        return (self.session_wins / total * 100) if total > 0 else 0.0

    def _init_symbol_stats(self):
        now_ts = time.time()
        for t in self.sim_history:
            sym = t.get("symbol")
            if not sym:
                continue
            if sym not in self.symbol_stats:
                self.symbol_stats[sym] = {"wins": 0, "losses": 0, "consecutive_losses": 0, "pnl": 0.0, "blacklisted_until": 0}
            stat = self.symbol_stats[sym]
            stat["pnl"] += float(t.get("pnl", 0.0))
            t_epoch = 0.0
            try:
                if t.get("timestamp"):
                    t_epoch = datetime.fromisoformat(t["timestamp"]).timestamp()
            except Exception:
                t_epoch = 0.0
            if t.get("result") == "WIN":
                stat["wins"] += 1
                stat["consecutive_losses"] = 0
                if t_epoch > 0 and (now_ts - t_epoch) < 2100:
                    cd = 2100 if "BANK" in str(t.get("reason", "")) else 1080
                    stat["blacklisted_until"] = max(stat.get("blacklisted_until", 0), t_epoch + cd)
            else:
                stat["losses"] += 1
                stat["consecutive_losses"] += 1
                if t_epoch > 0:
                    stat["last_loss_ts"] = max(stat.get("last_loss_ts", 0), t_epoch)
                    if (now_ts - t_epoch) < 1800:
                        stat["blacklisted_until"] = max(stat.get("blacklisted_until", 0), t_epoch + 1800)

    def is_blacklisted(self, symbol):
        """Smarter Sentinel:
        1. Immediate 3-hour quarantine after 2 consecutive losses on any coin (prevents overnight single-coin chop like PUMP 7 losses).
        2. 12-hour quarantine if net PnL is negative AND total trades >= 6 with WR < min_wr or >= 4 consecutive losses.
        """
        if symbol not in self.symbol_stats:
            return False
        stat = self.symbol_stats[symbol]
        if time.time() < stat.get("blacklisted_until", 0):
            return True

        # Only trigger a NEW streak quarantine if the last loss happened recently (within 3 hours)
        last_loss_ts = stat.get("last_loss_ts", 0)
        if stat.get("consecutive_losses", 0) >= 2 and (time.time() - last_loss_ts) < 10800:
            stat["blacklisted_until"] = last_loss_ts + 10800  # 3h cooldown from last loss
            if time.time() < stat["blacklisted_until"]:
                rem_min = int((stat["blacklisted_until"] - time.time()) / 60)
                print(f"🛡️ [STREAK QUARANTINE] {symbol} paused for {rem_min}m after {stat['consecutive_losses']} consecutive losses.")
                return True

        max_consec = self.config.get("auto_blacklist_losses", 4)
        min_wr     = self.config.get("min_coin_win_rate_pct", 33.0)
        tot        = stat["wins"] + stat["losses"]
        net_pnl    = stat.get("pnl", 0.0)

        if tot >= 6 and net_pnl < 0 and (time.time() - last_loss_ts) < 43200:
            wr = (stat["wins"] / tot) * 100
            if wr < min_wr or stat["consecutive_losses"] >= max_consec:
                stat["blacklisted_until"] = last_loss_ts + 43200  # 12h cooldown
                if time.time() < stat["blacklisted_until"]:
                    print(f"🚫 [SENTINEL] Blacklisting {symbol} for 12h (WR: {wr:.1f}%, Net PnL: ${net_pnl:+.2f}, Consec Loss: {stat['consecutive_losses']})")
                    return True
        return False

    def print_stats(self):
        total = self.session_wins + self.session_losses
        pnl_pct = ((self.capital - self.initial_capital) / self.initial_capital) * 100
        print(f"\n📊 [V18 GOLDEN ERA] Capital: ${self.capital:.2f} ({pnl_pct:+.1f}%) | Fees Paid: ${self.total_fees_paid:.2f} "
              f"| Trades: {total} | W: {self.session_wins} L: {self.session_losses} "
              f"| WR: {self._win_rate():.0f}% | Vol Req: {self.dynamic_params['vol_spike']:.2f}x\n")

    # ── Golden Era Order Flow + Order Book Imbalance (OBI) + Liquidity Vacuum ──
    def _get_orderbook_microstructure(self, symbol):
        """Ported from Golden Era V17 (_get_liquidity_depth & _detect_liquidity_vacuum)."""
        try:
            cache_key = f"ob_{symbol}"
            now = time.time()
            if cache_key in self._cache and (now - self._cache[cache_key]['time']) < 10:
                return self._cache[cache_key]['val']

            ob = self.market_exch.fetch_order_book(symbol, limit=20)
            bids = ob.get('bids', [])
            asks = ob.get('asks', [])
            if not bids or not asks:
                return {"obi": 0.0, "depth_usd": 0.0, "ask_vacuum": False, "bid_vacuum": False, "best_bid": 0.0, "best_ask": 0.0, "spread_pct": 0.0}

            best_bid = float(bids[0][0])
            best_ask = float(asks[0][0])
            spread_pct = ((best_ask - best_bid) / best_bid) if best_bid > 0 else 0.0

            bids_usd = sum(float(b[0]) * float(b[1]) for b in bids[:15])
            asks_usd = sum(float(a[0]) * float(a[1]) for a in asks[:15])
            total_usd = bids_usd + asks_usd + 1e-9
            obi = (bids_usd - asks_usd) / total_usd

            # True Top-5 Liquidity Vacuum: check if total USD depth of top 5 levels is < 42% of the opposite side's top 5 USD depth
            top5_bids_usd = sum(float(b[0]) * float(b[1]) for b in bids[:5]) + 1e-9
            top5_asks_usd = sum(float(a[0]) * float(a[1]) for a in asks[:5]) + 1e-9
            ask_vacuum = top5_asks_usd < (top5_bids_usd * 0.42)
            bid_vacuum = top5_bids_usd < (top5_asks_usd * 0.42)

            res = {
                "obi": obi,
                "depth_usd": total_usd,
                "ask_vacuum": ask_vacuum,
                "bid_vacuum": bid_vacuum,
                "best_bid": best_bid,
                "best_ask": best_ask,
                "spread_pct": spread_pct
            }
            self._cache[cache_key] = {'val': res, 'time': now}
            return res
        except Exception:
            return {"obi": 0.0, "depth_usd": 50000.0, "ask_vacuum": False, "bid_vacuum": False, "best_bid": 0.0, "best_ask": 0.0, "spread_pct": 0.0}

    def _get_trade_based_metrics(self, symbol):
        """Analyze last 500 trades for CVD and whale blocks."""
        try:
            cache_key = f"trades_{symbol}"
            now = time.time()
            if cache_key in self._cache and (now - self._cache[cache_key]['time']) < self._cache_ttl:
                return self._cache[cache_key]['val']

            trades = self.market_exch.fetch_trades(symbol, limit=500)
            buys  = sum(float(t['amount']) for t in trades if t['side'] == 'buy')
            sells = sum(float(t['amount']) for t in trades if t['side'] == 'sell')
            total = buys + sells + 1e-6
            cvd   = (buys - sells) / total

            whales      = [t for t in trades if (float(t['amount']) * float(t['price'])) >= 50_000]
            whale_buys  = sum(1 for w in whales if w['side'] == 'buy')
            whale_sells = sum(1 for w in whales if w['side'] == 'sell')

            res = {"cvd": cvd, "total_volume": total,
                   "whale_buys": whale_buys, "whale_sells": whale_sells}
            self._cache[cache_key] = {'val': res, 'time': now}
            return res
        except Exception:
            return {"cvd": 0.0, "total_volume": 0.0, "whale_buys": 0, "whale_sells": 0}

    def _get_htf_5m_trend(self, symbol):
        """Phase 2 Offensive Upgrade #1: Fetch 5-minute Higher-Timeframe (HTF) EMA9/EMA21 & 15m momentum (cached 60s).
        Ensures we only enter 1m signals when the 5-minute macro trend is actually moving in our direction!
        """
        try:
            cache_key = f"htf5m_{symbol}"
            now = time.time()
            if cache_key in self._cache and (now - self._cache[cache_key]['time']) < 60:
                return self._cache[cache_key]['val']

            ohlcv = self.market_exch.fetch_ohlcv(symbol, '5m', limit=55)
            if not ohlcv or len(ohlcv) < 25:
                return {
                    "bull": False, "bear": False, "bull_pullback": False, "bear_pullback": False,
                    "ema9": 0.0, "ema21": 0.0, "ema50": 0.0, "high_4h": 0.0, "low_4h": 0.0,
                    "range_1h_pct": 1.0, "er_1h": 0.30, "er_3h": 0.30, "rsi5m": 50.0
                }

            closes = pd.Series([float(c[4]) for c in ohlcv])
            highs  = pd.Series([float(c[2]) for c in ohlcv])
            lows   = pd.Series([float(c[3]) for c in ohlcv])
            ema9   = float(closes.ewm(span=9, adjust=False).mean().iloc[-1])
            ema21  = float(closes.ewm(span=21, adjust=False).mean().iloc[-1])
            ema50  = float(closes.ewm(span=50, adjust=False).mean().iloc[-1])
            last_c = float(closes.iloc[-1])
            prev3  = float(closes.iloc[-4])  # 15 minutes ago
            # 4-Hour (48 x 5m bars) Structural Resistance Ceiling & Support Floor (zero extra API cost!)
            high_4h = float(highs.iloc[-48:].max())
            low_4h  = float(lows.iloc[-48:].min())
            # 1-Hour (12 x 5m bars) high-low range % & Kaufman Efficiency Ratio (ER)
            h1_high = float(highs.iloc[-12:].max())
            h1_low  = float(lows.iloc[-12:].min())
            range_1h_pct = ((h1_high - h1_low) / max(last_c, 1e-9)) * 100.0
            net_move  = abs(last_c - float(closes.iloc[-13]))
            path_move = float(closes.diff().abs().iloc[-12:].sum()) + 1e-9
            er_1h     = net_move / path_move
            n_3h      = min(36, len(closes) - 1)
            er_3h     = abs(last_c - float(closes.iloc[-1 - n_3h])) / (float(closes.diff().abs().iloc[-n_3h:].sum()) + 1e-9)
            rsi5m_raw = float(self._calculate_rsi(closes, 14).iloc[-1])
            rsi5m     = 50.0 if pd.isna(rsi5m_raw) else rsi5m_raw

            # Phase 4 + 6.2: Strictly mutually-exclusive 5m impulse + 5m EMA21/EMA50 institutional pullback regimes!
            macro_allows_bull = (last_c >= ema50 * 0.990) or (ema9 > ema21 * 1.0015 and last_c > prev3 * 1.002)
            macro_allows_bear = (last_c <= ema50 * 1.010) or (ema9 < ema21 * 0.9985 and last_c < prev3 * 0.998)

            is_htf_bull = (ema9 > ema21 * 1.0003) and (last_c >= ema9 * 0.9998) and (last_c > prev3) and macro_allows_bull
            is_htf_bear = (not is_htf_bull) and (ema9 < ema21 * 0.9997) and (last_c <= ema9 * 1.0002) and (last_c < prev3) and macro_allows_bear

            # Institutional Pullback Regime: macro EMA21 vs EMA50 stack is trending while price retraces near EMA21
            is_bull_pullback = (
                (not is_htf_bear)
                and ((ema9 > ema21 * 1.0003 and ema21 >= ema50 * 0.9985) or (ema9 >= ema21 * 0.9995 and ema21 >= ema50 * 1.0012))
                and (last_c >= min(ema21, ema50) * 0.9980)
                and (34.0 <= rsi5m <= 66.0)
            )
            is_bear_pullback = (
                (not is_htf_bull)
                and ((ema9 < ema21 * 0.9997 and ema21 <= ema50 * 1.0015) or (ema9 <= ema21 * 1.0005 and ema21 <= ema50 * 0.9988))
                and (last_c <= max(ema21, ema50) * 1.0020)
                and (34.0 <= rsi5m <= 66.0)
            )

            res = {
                "bull": is_htf_bull,
                "bear": is_htf_bear,
                "bull_pullback": is_bull_pullback,
                "bear_pullback": is_bear_pullback,
                "ema9": ema9,
                "ema21": ema21,
                "ema50": ema50,
                "high_4h": high_4h,
                "low_4h": low_4h,
                "range_1h_pct": range_1h_pct,
                "er_1h": er_1h,
                "er_3h": er_3h,
                "rsi5m": rsi5m,
            }
            self._cache[cache_key] = {'val': res, 'time': now}
            return res
        except Exception:
            return {
                "bull": True, "bear": True, "bull_pullback": False, "bear_pullback": False,
                "ema9": 0.0, "ema21": 0.0, "ema50": 0.0, "high_4h": 0.0, "low_4h": 0.0,
                "range_1h_pct": 1.0, "er_1h": 0.30, "er_3h": 0.30, "rsi5m": 50.0
            }

    @staticmethod
    def _calculate_rsi(series, period=14):
        delta = series.diff()
        gain  = delta.clip(lower=0).ewm(alpha=1.0 / period, adjust=False).mean()
        loss  = (-delta.clip(upper=0)).ewm(alpha=1.0 / period, adjust=False).mean()
        rs    = gain / (loss + 1e-9)
        return 100.0 - (100.0 / (1.0 + rs))

    @staticmethod
    def _calculate_atr(df, period=14):
        high_low = df['High'] - df['Low']
        high_close = (df['High'] - df['Close'].shift()).abs()
        low_close = (df['Low'] - df['Close'].shift()).abs()
        tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        return tr.rolling(period).mean()

    def _load_regime_state(self):
        if os.path.exists(REGIME_STATE_FILE):
            try:
                with open(REGIME_STATE_FILE, "r") as f:
                    d = json.load(f)
                self.dynamic_hot_coins = list(d.get("dynamic_hot_coins", []))
                self.dynamic_hot_details = dict(d.get("dynamic_hot_details", {}))
                self.rs_momentum_coins = list(d.get("rs_momentum_coins", []))
                self.rs_momentum_details = dict(d.get("rs_momentum_details", {}))
                self.btc_4h_dir = int(d.get("btc_4h_dir", 0))
                self.consec_losses_global = int(d.get("consec_losses_global", 0))
                self.global_pause_until = float(d.get("global_pause_until", 0.0))
            except Exception as e:
                print(f"⚠️ [PHASE 11] Could not load regime state: {e}")

    def _save_regime_state(self):
        try:
            payload = {
                "dynamic_hot_coins": self.dynamic_hot_coins,
                "dynamic_hot_details": self.dynamic_hot_details,
                "rs_momentum_coins": self.rs_momentum_coins,
                "rs_momentum_details": self.rs_momentum_details,
                "btc_4h_dir": self.btc_4h_dir,
                "consec_losses_global": self.consec_losses_global,
                "global_pause_until": self.global_pause_until,
                "updated_at": datetime.now().isoformat(),
            }
            tmp_path = REGIME_STATE_FILE + ".tmp"
            with open(tmp_path, "w") as f:
                json.dump(payload, f, indent=2)
            os.replace(tmp_path, REGIME_STATE_FILE)
        except Exception as e:
            print(f"⚠️ [PHASE 11] Could not save regime state: {e}")

    def _is_crypto_symbol(self, symbol):
        markets = getattr(self.market_exch, "markets", None) or {}
        if symbol in markets:
            ut = (markets[symbol].get("info", {}).get("underlyingType") or "COIN").upper()
            return ut in ("COIN", "INDEX")
        return True

    def _fetch_1h_full_state(self, symbol):
        """Phase 11: Fetch strictly CLOSED 1H indicators for S7 (Sweep), S2 (Squeeze), S6 (RS Momentum)."""
        now = time.time()
        bar_bucket = int(now // 3600)
        cache_key = f"k1h_full_{symbol}"
        cached = self._cache.get(cache_key)
        if cached and cached.get("bucket") == bar_bucket:
            return cached["val"]
        try:
            kl = self.market_exch.fapiPublicGetKlines({
                "symbol": self._resolve_fapi_symbol(symbol), "interval": "1h", "limit": 85,
            })
            if not kl or len(kl) < 56:
                return None
            closed = kl[:-1]
            df = pd.DataFrame(closed, columns=[
                "open_ms", "Open", "High", "Low", "Close", "Volume",
                "close_ms", "QuoteVol", "Trades", "TakerBuyBase", "TakerBuyQuote", "Ignore"
            ])
            for col in ("Open", "High", "Low", "Close", "Volume", "TakerBuyBase"):
                df[col] = df[col].astype(float)
            c, h, l, o, v = df["Close"], df["High"], df["Low"], df["Open"], df["Volume"]
            ema9 = c.ewm(span=9, adjust=False).mean()
            ema20 = c.ewm(span=20, adjust=False).mean()
            ema21 = c.ewm(span=21, adjust=False).mean()
            tr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
            atr14 = tr.rolling(14).mean()
            rsi14 = self._calculate_rsi(c, 14)
            vma20 = v.rolling(20).mean()
            sma20 = c.rolling(20).mean()
            std20 = c.rolling(20).std()
            bb_up = sma20 + 2.0 * std20
            bb_lo = sma20 - 2.0 * std20
            kc_up = ema20 + 1.5 * atr14
            kc_lo = ema20 - 1.5 * atr14

            last_atr = float(atr14.iloc[-1])
            last_vma = float(vma20.iloc[-1])
            if pd.isna(last_atr) or pd.isna(last_vma) or last_atr <= 0 or last_vma <= 0:
                return None
            was_sq = bool(
                not pd.isna(bb_up.iloc[-2]) and not pd.isna(kc_up.iloc[-2])
                and float(bb_up.iloc[-2]) < float(kc_up.iloc[-2])
                and float(bb_lo.iloc[-2]) > float(kc_lo.iloc[-2])
            )
            last_v = float(v.iloc[-1])
            last_tb = float(df["TakerBuyBase"].iloc[-1])
            cvd_1h = max(-1.0, min(1.0, (2.0 * last_tb - last_v) / (last_v + 1e-6)))
            state = {
                "open": float(o.iloc[-1]), "high": float(h.iloc[-1]),
                "low": float(l.iloc[-1]), "close": float(c.iloc[-1]),
                "vol": last_v, "vol_ma20": last_vma,
                "ema9": float(ema9.iloc[-1]), "ema20": float(ema20.iloc[-1]), "ema21": float(ema21.iloc[-1]),
                "atr": last_atr, "atr_pct": (last_atr / max(float(c.iloc[-1]), 1e-9)) * 100.0,
                "rsi": float(rsi14.iloc[-1]), "cvd": cvd_1h,
                "bb_up": float(bb_up.iloc[-1]), "bb_lo": float(bb_lo.iloc[-1]),
                "was_squeeze": was_sq,
                "don_hi12": float(h.iloc[-13:-1].max()),
                "don_lo12": float(l.iloc[-13:-1].min()),
            }
            self._cache[cache_key] = {"bucket": bar_bucket, "val": state, "time": now}
            return state
        except Exception:
            return None

    def _resolve_fapi_symbol(self, symbol):
        markets = getattr(self.market_exch, "markets", None)
        if markets and symbol in markets:
            return self.market_exch.market_id(symbol)
        return f"{symbol.split('/')[0]}USDT"

    def _fetch_4h_regime(self, symbol):
        """Phase 10: Fetch strictly CLOSED 4H Chop/ER/EMA21/50 regime cached per 4H bar (zero lookahead)."""
        now = time.time()
        bar_bucket = int(now // 14400)
        cache_key = f"reg4h_{symbol}"
        cached = self._cache.get(cache_key)
        if cached and cached.get("bucket") == bar_bucket:
            return cached["val"]
        try:
            kl = self.market_exch.fapiPublicGetKlines({
                "symbol": self._resolve_fapi_symbol(symbol), "interval": "4h", "limit": 70,
            })
            if not kl or len(kl) < 56:
                return None
            closed = kl[:-1]
            df = pd.DataFrame(closed, columns=[
                "open_ms", "Open", "High", "Low", "Close", "Volume",
                "close_ms", "QuoteVol", "Trades", "TakerBuyBase", "TakerBuyQuote", "Ignore"
            ])
            for col in ("Open", "High", "Low", "Close", "Volume", "QuoteVol"):
                df[col] = df[col].astype(float)
            c, h, l = df["Close"], df["High"], df["Low"]
            ema21_4h = float(c.ewm(span=21, adjust=False).mean().iloc[-1])
            ema50_4h = float(c.ewm(span=50, adjust=False).mean().iloc[-1])
            tr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
            hi14 = float(h.tail(14).max())
            lo14 = float(l.tail(14).min())
            tr14 = float(tr.tail(14).sum())
            chop4h = float(100.0 * np.log10(tr14 / max(hi14 - lo14, 1e-9)) / np.log10(14))
            path10 = float(c.diff().abs().tail(10).sum())
            net10 = abs(float(c.iloc[-1]) - float(c.iloc[-11]))
            er4h = (net10 / path10) if path10 > 1e-9 else 0.0
            qv24 = float(df["QuoteVol"].tail(6).sum())
            ret24 = abs(float(c.iloc[-1]) / max(float(c.iloc[-7]), 1e-9) - 1.0) * 100.0
            reg = {
                "ema21_4h": ema21_4h,
                "ema50_4h": ema50_4h,
                "chop4h": round(chop4h, 2),
                "er4h": round(er4h, 4),
                "qv24": round(qv24, 0),
                "ret24": round(ret24, 2),
                "trend_dir": "UP" if ema21_4h > ema50_4h else "DOWN",
            }
            self._cache[cache_key] = {"bucket": bar_bucket, "val": reg, "time": now}
            return reg
        except Exception:
            return None

    def refresh_dynamic_hot_universe(self, force=False):
        """Phase 11: Every 30m, rank Crypto Hot-8 (for S7 Sweep & S2 Squeeze) AND All-Market RS-6 (for S6 Momentum)."""
        if not force and (time.time() - self.last_hot_refresh_ts) < 1800:
            return self.dynamic_hot_coins
        min_vol = float(self.config.get("phase11_min_vol_usd", self.config.get("dynamic_min_vol_usd", 100_000_000)))
        max_chop = float(self.config.get("regime_max_chop_4h", 44.0))
        min_er = float(self.config.get("regime_min_er_4h", 0.22))
        max_ret24 = float(self.config.get("regime_max_ret24_pct", 45.0))
        hot_limit = int(self.config.get("phase11_hot_crypto_limit", self.config.get("dynamic_hot_limit", 8)))
        s6_topn = int(self.config.get("phase11_s6_topn", 6))
        try:
            btc4 = self._fetch_4h_regime("BTC/USDT:USDT")
            self.btc_4h_dir = (1 if btc4["ema21_4h"] > btc4["ema50_4h"] else -1) if btc4 else 0

            tickers = self.market_exch.fetch_tickers()
            markets = getattr(self.market_exch, "markets", None) or {}
            cands = []
            rs_cands = []
            for sym, t in tickers.items():
                if not sym.endswith("/USDT:USDT"):
                    continue
                if markets and (sym not in markets or not markets[sym].get("active", True)):
                    continue
                base = sym.split("/")[0]
                if base in STABLE_EXCLUDED_BASES:
                    continue
                qv = float(t.get("quoteVolume") or 0.0)
                if qv < min_vol:
                    continue
                bid = float(t.get("bid") or 0.0)
                ask = float(t.get("ask") or 0.0)
                if bid > 0 and ask > 0:
                    mid = (ask + bid) * 0.5
                    if (ask - bid) / mid > 0.0008:
                        continue
                pct24 = float(t.get("percentage") or 0.0)
                if abs(pct24) <= 40.0:
                    rs_cands.append((sym, pct24, qv))
                if self._is_crypto_symbol(sym):
                    cands.append((sym, qv))

            cands.sort(key=lambda x: x[1], reverse=True)
            top_cands = cands[:32]

            scored = []
            details = {}
            for sym, _ in top_cands:
                reg = self._fetch_4h_regime(sym)
                if not reg:
                    continue
                if reg["qv24"] < min_vol or reg["chop4h"] > max_chop or reg["er4h"] < min_er or reg["ret24"] > max_ret24:
                    continue
                score = reg["er4h"] * (100.0 - reg["chop4h"])
                scored.append((sym, score))
                details[sym] = {**reg, "score": round(score, 3)}

            scored.sort(key=lambda x: x[1], reverse=True)
            self.dynamic_hot_coins = [s for s, _ in scored[:hot_limit]]
            self.dynamic_hot_details = {s: details[s] for s in self.dynamic_hot_coins}

            # S6 Relative-Strength Momentum Top-6 across ALL markets (Crypto + Stocks) in BTC 4H direction
            if self.btc_4h_dir != 0:
                rs_cands.sort(key=lambda x: x[1], reverse=(self.btc_4h_dir == 1))
                self.rs_momentum_coins = [s for s, _, _ in rs_cands[:s6_topn]]
                self.rs_momentum_details = {
                    s: {"ret24": round(p, 2), "qv24_m": round(q / 1e6, 1), "crypto": self._is_crypto_symbol(s)}
                    for s, p, q in rs_cands[:s6_topn]
                }
            else:
                self.rs_momentum_coins = []
                self.rs_momentum_details = {}

            self.last_hot_refresh_ts = time.time()
            self._save_regime_state()

            btc_lbl = "UP" if self.btc_4h_dir == 1 else ("DOWN" if self.btc_4h_dir == -1 else "FLAT")
            hot_str = " | ".join(
                f"{s.split('/')[0]}(CHOP:{details[s]['chop4h']:.0f},ER:{details[s]['er4h']:.2f},{details[s]['trend_dir']})"
                for s in self.dynamic_hot_coins
            ) or "NONE (Chop Shield)"
            rs_str = " | ".join(
                f"{s.split('/')[0]}({self.rs_momentum_details[s]['ret24']:+.1f}%)"
                for s in self.rs_momentum_coins
            ) or "NONE"
            print(f"🔥 [PHASE 11 SCANNER | BTC 4H: {btc_lbl}] Crypto Hot-{hot_limit}: {hot_str}")
            print(f"⚡ [PHASE 11 S6 RS-{s6_topn} (ALL MARKETS)] {rs_str}")
        except Exception as e:
            print(f"⚠️ [PHASE 11 SCANNER ERROR] {e}")
            self.last_hot_refresh_ts = time.time()
        return self.dynamic_hot_coins

    def _fetch_15m_state(self, symbol):
        """Phase 8/10: Fetch closed 15m klines (with real Taker-Buy CVD) cached once per 15m bar."""
        now = time.time()
        bar_bucket = int(now // 900)
        cache_key = f"k15m_{symbol}"
        cached = self._cache.get(cache_key)
        if cached and cached.get("bucket") == bar_bucket:
            return cached["val"]
        try:
            raw_sym = self._resolve_fapi_symbol(symbol)
            kl = self.market_exch.fapiPublicGetKlines({
                "symbol": raw_sym, "interval": "15m", "limit": 80,
            })
            if not kl or len(kl) < 60:
                return None
            # Strictly use COMPLETED 15m bars only (exclude live forming bar kl[-1]) -> Zero lookahead!
            closed = kl[:-1]
            df = pd.DataFrame(closed, columns=[
                "open_ms", "Open", "High", "Low", "Close", "Volume",
                "close_ms", "QuoteVol", "Trades", "TakerBuyBase", "TakerBuyQuote", "Ignore"
            ])
            for col in ["Open", "High", "Low", "Close", "Volume", "TakerBuyBase"]:
                df[col] = df[col].astype(float)
            c, h, l, o, v = df["Close"], df["High"], df["Low"], df["Open"], df["Volume"]
            ema21 = c.ewm(span=21, adjust=False).mean()
            ema50 = c.ewm(span=50, adjust=False).mean()
            tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
            atr14 = tr.rolling(14).mean()
            rsi14 = self._calculate_rsi(c, 14)

            up_m = h.diff()
            dn_m = -l.diff()
            p_dm = np.where((up_m > dn_m) & (up_m > 0), up_m, 0.0)
            m_dm = np.where((dn_m > up_m) & (dn_m > 0), dn_m, 0.0)
            atr_ewm = tr.ewm(alpha=1.0 / 14.0, adjust=False).mean().clip(lower=1e-9)
            p_di = 100.0 * pd.Series(p_dm, index=df.index).ewm(alpha=1.0 / 14.0, adjust=False).mean() / atr_ewm
            m_di = 100.0 * pd.Series(m_dm, index=df.index).ewm(alpha=1.0 / 14.0, adjust=False).mean() / atr_ewm
            dx = 100.0 * (p_di - m_di).abs() / (p_di + m_di + 1e-9)
            adx14 = dx.ewm(alpha=1.0 / 14.0, adjust=False).mean()

            last_c = float(c.iloc[-1])
            last_o = float(o.iloc[-1])
            last_h = float(h.iloc[-1])
            last_l = float(l.iloc[-1])
            last_v = float(v.iloc[-1])
            last_tb = float(df["TakerBuyBase"].iloc[-1])
            last_atr = float(atr14.iloc[-1]) if not pd.isna(atr14.iloc[-1]) else 0.0
            last_rsi = float(rsi14.iloc[-1]) if not pd.isna(rsi14.iloc[-1]) else 50.0
            last_adx = float(adx14.iloc[-1]) if not pd.isna(adx14.iloc[-1]) else 0.0
            cvd_15m = max(-1.0, min(1.0, (2.0 * last_tb - last_v) / (last_v + 1e-6)))
            close_pos = (last_c - last_l) / max(last_h - last_l, 1e-9)

            state = {
                "bar_open_ms": int(df["open_ms"].iloc[-1]),
                "open": last_o, "high": last_h, "low": last_l, "close": last_c,
                "ema21": float(ema21.iloc[-1]), "ema50": float(ema50.iloc[-1]),
                "atr": last_atr, "atr_pct": (last_atr / max(last_c, 1e-9)) * 100.0,
                "rsi": last_rsi, "adx": last_adx, "cvd": cvd_15m, "close_pos": close_pos,
            }
            self._cache[cache_key] = {"bucket": bar_bucket, "val": state, "time": now}
            return state
        except Exception:
            return None

    def analyze_15m_pullback(self, symbol):
        """
        Phase 10 Institutional Engine — Dynamic Hot-6 + 4H Regime Chop Shield + 15m Trend Pullback:
        60-day strict SL-first backtest across 28 liquid perpetuals (excluding MAGMA/HOME outliers):
        Nov OOS: 102T, 60% WR, PF 1.59, +21.07%, MaxDD 5.0%.
        Dec:      98T, 61% WR, PF 1.35, +10.91%, MaxDD 5.6% (Dec 20-29 chop: 18W/7L, +10.20%).
        Evaluates once per newly closed 15m candle (within first 90s of the new 15m bar).
        """
        if time.time() < self.global_pause_until:
            return None

        if self.config.get("enable_dynamic_hot6", True):
            if symbol not in self.dynamic_hot_coins:
                return None
        elif symbol not in CORE_7_MAJORS:
            return None

        # Only trigger fresh entries within the first 90s after a 15m bar closes
        if (time.time() % 900) > 90:
            return None

        bar_bucket = int(time.time() // 900)
        eval_key = f"p8_15m_eval_{symbol}"
        if self._cache.get(eval_key) == bar_bucket:
            return None

        reg4 = self._fetch_4h_regime(symbol)
        st = self._fetch_15m_state(symbol)
        self._cache[eval_key] = bar_bucket
        if not st or not reg4 or st["atr"] <= 0:
            return None

        # Layer 1: Closed 4H Regime Auto-Gate (Chop Shield)
        max_chop = float(self.config.get("regime_max_chop_4h", 44.0))
        min_er = float(self.config.get("regime_min_er_4h", 0.22))
        min_vol = float(self.config.get("dynamic_min_vol_usd", 100_000_000))
        max_ret24 = float(self.config.get("regime_max_ret24_pct", 45.0))
        if (
            reg4["chop4h"] > max_chop
            or reg4["er4h"] < min_er
            or reg4["qv24"] < min_vol
            or reg4["ret24"] > max_ret24
        ):
            return None

        if st["adx"] < 18.0 or st["atr_pct"] < 0.22:
            return None

        side = None
        if (
            st["ema21"] > st["ema50"]
            and reg4["ema21_4h"] > reg4["ema50_4h"]
            and st["low"] <= st["ema21"] * 1.002
            and st["close"] > st["open"]
            and st["close"] > st["ema21"]
            and st["close_pos"] >= 0.60
            and 38.0 <= st["rsi"] <= 62.0
            and st["cvd"] > 0.05
        ):
            side = "BUY"
        elif (
            st["ema21"] < st["ema50"]
            and reg4["ema21_4h"] < reg4["ema50_4h"]
            and st["high"] >= st["ema21"] * 0.998
            and st["close"] < st["open"]
            and st["close"] < st["ema21"]
            and st["close_pos"] <= 0.40
            and 38.0 <= st["rsi"] <= 62.0
            and st["cvd"] < -0.05
        ):
            side = "SELL"

        if not side:
            return None

        limit_p = st["close"] * (0.9999 if side == "BUY" else 1.0001)
        return {
            "symbol": symbol,
            "signal": side,
            "strategy": "15M_PULLBACK",
            "price": limit_p,
            "best_bid": limit_p,
            "best_ask": limit_p,
            "atr": st["atr"],
            "atr_15m": st["atr"],
            "obi": st["cvd"],
            "cvd": st["cvd"],
            "vol_mult": 2.5,
            "er_1h": round(reg4["er4h"], 3),
            "box_range_pct": round(st["atr_pct"] * 2.0, 2),
            "vwap_stretch_pct": 0.15,
            "rsi_1m": round(st["rsi"], 1),
            "maker_only": True,
            "maker_ttl": 300.0,
            "reasons": [
                f"Phase 10 Dynamic Hot-6 15m Pullback ({side})",
                f"4H CHOP {reg4['chop4h']:.1f} | 4H ER {reg4['er4h']:.2f} | 4H+15m EMA Aligned | ADX {st['adx']:.1f} | RSI {st['rsi']:.1f} | CVD {st['cvd']:+.2f}",
                f"Post-Only Maker Limit @ {limit_p:.6g} (5m window, 1.8/3.8 ATR SL/TP + 50% Partial @ +1.8 ATR)",
            ],
        }

    def _fetch_1h_state(self, symbol):
        """Fetch & cache (55s) closed 1H indicators for Phase 9 Donchian-20 + ADX>=22."""
        ckey = f"p9_1h_st_{symbol}"
        now = time.time()
        cached = self._cache.get(ckey)
        if cached and (now - cached[0]) < 55.0:
            return cached[1]
        try:
            raw = self.exchange.fetch_ohlcv(symbol, timeframe="1h", limit=85)
            if not raw or len(raw) < 60:
                return None
            df = pd.DataFrame(raw, columns=["ts", "open", "high", "low", "close", "vol"])
            for col in ("open", "high", "low", "close", "vol"):
                df[col] = df[col].astype(float)
            df["ema50"] = df["close"].ewm(span=50, adjust=False).mean()
            tr = pd.concat([
                df["high"] - df["low"],
                (df["high"] - df["close"].shift(1)).abs(),
                (df["low"] - df["close"].shift(1)).abs(),
            ], axis=1).max(axis=1)
            df["atr"] = tr.rolling(14).mean()
            up, dn = df["high"].diff(), -df["low"].diff()
            pdm = np.where((up > dn) & (up > 0), up, 0.0)
            mdm = np.where((dn > up) & (dn > 0), dn, 0.0)
            pdi = 100.0 * pd.Series(pdm).rolling(14).mean() / df["atr"].replace(0, np.nan)
            mdi = 100.0 * pd.Series(mdm).rolling(14).mean() / df["atr"].replace(0, np.nan)
            df["adx"] = (100.0 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)).rolling(14).mean()
            df["vol_ma20"] = df["vol"].rolling(20).mean()
            # Last CLOSED 1h candle is iloc[-2]; prior 20 closed candles are iloc[-22:-2]
            bar = df.iloc[-2]
            don_hi20 = float(df["high"].iloc[-22:-2].max())
            don_lo20 = float(df["low"].iloc[-22:-2].min())
            if pd.isna(bar["atr"]) or pd.isna(bar["adx"]) or pd.isna(bar["vol_ma20"]):
                return None
            st = {
                "close": float(bar["close"]),
                "ema50": float(bar["ema50"]),
                "atr": float(bar["atr"]),
                "atr_pct": (float(bar["atr"]) / max(float(bar["close"]), 1e-9)) * 100.0,
                "adx": float(bar["adx"]),
                "vol": float(bar["vol"]),
                "vol_ma20": float(bar["vol_ma20"]),
                "don_hi20": don_hi20,
                "don_lo20": don_lo20,
            }
            self._cache[ckey] = (now, st)
            return st
        except Exception:
            return None

    def analyze_1h_donchian(self, symbol):
        """
        Phase 9 All-Weather Institutional Engine — 1H Donchian-20 Breakout + ADX >= 22 (Elite-7):
        180-day (6-month) walk-forward champion: +20.87% net, 53.9% WR, PF 1.13, 15.37% MaxDD,
        +23.44% over 90d (3/3 winning months) even paying realistic Taker entry fees.
        Evaluates once per newly closed 1H candle (within first 180s of each new hour).
        """
        if symbol not in CORE_7_MAJORS:
            return None
        if (time.time() % 3600) > 180:
            return None

        bar_bucket = int(time.time() // 3600)
        eval_key = f"p9_1h_eval_{symbol}"
        if self._cache.get(eval_key) == bar_bucket:
            return None

        btc_st = self._fetch_1h_state("BTC/USDT:USDT")
        st = self._fetch_1h_state(symbol)
        self._cache[eval_key] = bar_bucket
        if not st or not btc_st or st["atr"] <= 0:
            return None

        if st["adx"] < 22.0 or st["vol"] < 1.25 * st["vol_ma20"]:
            return None

        side = None
        if btc_st["close"] > btc_st["ema50"] and st["close"] > st["don_hi20"]:
            side = "BUY"
        elif btc_st["close"] < btc_st["ema50"] and st["close"] < st["don_lo20"]:
            side = "SELL"

        if not side:
            return None

        px = st["close"]
        vol_ratio = st["vol"] / max(st["vol_ma20"], 1e-9)
        return {
            "symbol": symbol,
            "signal": side,
            "strategy": "1H_DONCHIAN_20",
            "price": px,
            "best_bid": px,
            "best_ask": px,
            "atr": st["atr"],
            "atr_15m": st["atr"],  # stores 1H ATR for unified position tracking
            "obi": 0.0,
            "cvd": 0.0,
            "vol_mult": round(vol_ratio, 2),
            "er_1h": 0.45,
            "box_range_pct": round(st["atr_pct"] * 2.0, 2),
            "vwap_stretch_pct": 0.10,
            "rsi_1m": 50.0,
            "maker_only": False,
            "reasons": [
                f"Phase 9 1H Donchian-20 Institutional Breakout ({side})",
                f"BTC 1H EMA50 Aligned | ADX {st['adx']:.1f} >= 22 | Vol {vol_ratio:.2f}x MA20 | 20h Breakout @ {px:.6g}",
                "2.0 ATR SL / 4.5 ATR Maker TP / 1.5 ATR Trailing Stop @ +2.0 ATR (72h max hold)",
            ],
        }

    def analyze_phase11_1h_portfolio(self, symbol):
        """
        Phase 11 Final 3-Engine 1H Portfolio (4-Month Backtest: +39.9% @ 1.2% risk, 14.4% MaxDD, 330T / 2.7/day):
          Priority 1 — S7 1H Liquidity Sweep Reclaim (Crypto Hot-8, 70% WR, PF 2.63)
          Priority 2 — S2 1H Bollinger-Keltner Squeeze Breakout (Crypto Hot-8, 69% WR, PF 2.16)
          Priority 3 — S6 1H Relative-Strength Momentum (All Markets Crypto+Stocks Top-6, 58% WR, PF 1.28)
        Evaluates strictly once per closed 1H candle (within first 180s).
        """
        if time.time() < self.global_pause_until:
            return None
        in_hot = (symbol in self.dynamic_hot_coins) and self._is_crypto_symbol(symbol)
        in_rs = symbol in self.rs_momentum_coins
        if not in_hot and not in_rs:
            return None
        if (time.time() % 3600) > 180:
            return None

        bar_bucket = int(time.time() // 3600)
        eval_key = f"p11_1h_eval_{symbol}"
        if self._cache.get(eval_key) == bar_bucket:
            return None
        self._cache[eval_key] = bar_bucket

        st = self._fetch_1h_full_state(symbol)
        if not st or st["atr"] <= 0:
            return None
        px = st["close"]
        vol_ratio = st["vol"] / max(st["vol_ma20"], 1e-9)

        # Priority 1 & 2 (Crypto Hot-8 with closed 4H regime)
        if in_hot:
            reg4 = self._fetch_4h_regime(symbol)
            if reg4 and reg4["chop4h"] <= float(self.config.get("regime_max_chop_4h", 44.0)) and reg4["er4h"] >= float(self.config.get("regime_min_er_4h", 0.22)):
                # Priority 1: S7 1H Liquidity Sweep Reclaim
                if vol_ratio >= 1.4:
                    side = None
                    if st["low"] < st["don_lo12"] and px > st["don_lo12"] and px > st["open"] and reg4["ema21_4h"] > reg4["ema50_4h"]:
                        side = "BUY"
                    elif st["high"] > st["don_hi12"] and px < st["don_hi12"] and px < st["open"] and reg4["ema21_4h"] < reg4["ema50_4h"]:
                        side = "SELL"
                    if side:
                        lim = px * (0.9999 if side == "BUY" else 1.0001)
                        return {
                            "symbol": symbol, "signal": side, "strategy": "1H_LIQ_SWEEP",
                            "price": lim, "best_bid": lim, "best_ask": lim,
                            "atr": st["atr"], "atr_15m": st["atr"], "obi": st["cvd"], "cvd": st["cvd"],
                            "vol_mult": round(vol_ratio, 2), "er_1h": round(reg4["er4h"], 3),
                            "box_range_pct": round(st["atr_pct"] * 2.0, 2), "vwap_stretch_pct": 0.15, "rsi_1m": round(st["rsi"], 1),
                            "maker_only": True, "maker_ttl": 300.0,
                            "sl_mult": 1.6, "sl_min": 0.007, "tp_mult": 3.4, "tp_min": 0.015, "p50_mult": 1.6, "max_hold_sec": 48 * 3600,
                            "reasons": [
                                f"Phase 11 S7 1H Liquidity Sweep Reclaim ({side})",
                                f"12h Sweep Reclaimed | Vol {vol_ratio:.2f}x | 4H CHOP {reg4['chop4h']:.1f} | ER {reg4['er4h']:.2f}",
                                "1.6 ATR SL / 50% Partial @ +1.6 ATR -> BE+0.15 ATR / 3.4 ATR TP (48h hold)",
                            ],
                        }
                # Priority 2: S2 1H Bollinger-Keltner Squeeze Breakout
                if st["was_squeeze"] and vol_ratio >= 1.4:
                    side = None
                    if px > st["bb_up"] and reg4["ema21_4h"] > reg4["ema50_4h"] and st["cvd"] > 0.10:
                        side = "BUY"
                    elif px < st["bb_lo"] and reg4["ema21_4h"] < reg4["ema50_4h"] and st["cvd"] < -0.10:
                        side = "SELL"
                    if side:
                        return {
                            "symbol": symbol, "signal": side, "strategy": "1H_SQUEEZE_BO",
                            "price": px, "best_bid": px, "best_ask": px,
                            "atr": st["atr"], "atr_15m": st["atr"], "obi": st["cvd"], "cvd": st["cvd"],
                            "vol_mult": round(vol_ratio, 2), "er_1h": round(reg4["er4h"], 3),
                            "box_range_pct": round(st["atr_pct"] * 2.0, 2), "vwap_stretch_pct": 0.15, "rsi_1m": round(st["rsi"], 1),
                            "maker_only": False,
                            "sl_mult": 2.0, "sl_min": 0.008, "tp_mult": 4.5, "tp_min": 0.020, "p50_mult": 2.0, "max_hold_sec": 72 * 3600,
                            "reasons": [
                                f"Phase 11 S2 1H Squeeze Breakout ({side})",
                                f"BB/KC Squeeze Expanded | Vol {vol_ratio:.2f}x | CVD {st['cvd']:+.2f} | 4H CHOP {reg4['chop4h']:.1f}",
                                "2.0 ATR SL / 50% Partial @ +2.0 ATR -> BE+0.15 ATR / 4.5 ATR TP (72h hold)",
                            ],
                        }

        # Priority 3: S6 1H Relative-Strength Momentum (ALL Markets — Crypto + Stocks Top-6)
        if in_rs and self.btc_4h_dir != 0:
            side = None
            if (
                self.btc_4h_dir == 1
                and st["ema9"] > st["ema21"]
                and st["low"] <= st["ema9"] * 1.003
                and px > st["open"]
                and px > st["ema9"]
                and 45.0 <= st["rsi"] <= 68.0
            ):
                side = "BUY"
            elif (
                self.btc_4h_dir == -1
                and st["ema9"] < st["ema21"]
                and st["high"] >= st["ema9"] * 0.997
                and px < st["open"]
                and px < st["ema9"]
                and 32.0 <= st["rsi"] <= 55.0
            ):
                side = "SELL"
            if side:
                lim = px * (0.9999 if side == "BUY" else 1.0001)
                det = self.rs_momentum_details.get(symbol, {})
                return {
                    "symbol": symbol, "signal": side, "strategy": "1H_RS_MOMENTUM",
                    "price": lim, "best_bid": lim, "best_ask": lim,
                    "atr": st["atr"], "atr_15m": st["atr"], "obi": st["cvd"], "cvd": st["cvd"],
                    "vol_mult": round(vol_ratio, 2), "er_1h": 0.45,
                    "box_range_pct": round(st["atr_pct"] * 2.0, 2), "vwap_stretch_pct": 0.15, "rsi_1m": round(st["rsi"], 1),
                    "maker_only": True, "maker_ttl": 300.0,
                    "sl_mult": 1.8, "sl_min": 0.008, "tp_mult": 4.0, "tp_min": 0.018, "p50_mult": 1.8, "max_hold_sec": 48 * 3600,
                    "reasons": [
                        f"Phase 11 S6 1H Rel-Strength Momentum ({side})",
                        f"BTC 4H {'UP' if self.btc_4h_dir==1 else 'DOWN'} | 24h {det.get('ret24', 0):+.1f}% | 1H EMA9/21 Pullback | RSI {st['rsi']:.1f}",
                        "1.8 ATR SL / 50% Partial @ +1.8 ATR -> BE+0.15 ATR / 4.0 ATR TP (48h hold)",
                    ],
                }
        return None

    def analyze_orderflow(self, df, symbol="UNKNOWN"):
        """
        V18 Golden Era Hybrid Signal Engine:
        Combines:
        1. Golden Era Trend & Rolling VWAP Filter (SMA20, SMA40, Rolling VWAP)
        2. 30-Minute High/Low Range Box + Liquidity Sweep & Anti-Trap Filter
        3. Order Flow (Volume Spike + CVD) + Live Order Book Imbalance (OBI)
        4. Dynamic ATR(14) Stop-Loss & Take-Profit sizing
        """
        if len(df) < 40:
            return {"symbol": symbol, "signal": "WAIT", "reasons": ["Initializing 40-bar data"]}

        if self.check_daily_circuit_breaker():
            return {"symbol": symbol, "signal": "WAIT", "reasons": ["Daily 5% Circuit Breaker Active"]}

        if time.time() < self.global_pause_until:
            return {"symbol": symbol, "signal": "WAIT", "reasons": [f"3-Loss Safety Brake ({int((self.global_pause_until - time.time())/60)}m left)"]}

        if self.is_blacklisted(symbol):
            return {"symbol": symbol, "signal": "WAIT", "reasons": ["Blacklisted by Sentinel"]}

        if symbol in CHOP_QUARANTINED_COINS and symbol not in self.dynamic_hot_coins and symbol not in self.rs_momentum_coins and not self.config.get("allow_quarantined_coins", False):
            return {"symbol": symbol, "signal": "WAIT", "reasons": ["Phase 8 Core-7 Quarantine (ARB/SUI/ADA/WCT/INIT/KAIA)"]}

        if symbol in self.active_sim_positions or symbol in self.pending_maker_orders:
            return {"symbol": symbol, "signal": "WAIT", "reasons": ["Position or Maker order already active"]}

        # Phase 11 Final 3-Engine 1H Portfolio (S7 Sweep + S2 Squeeze + S6 RS Momentum)
        if self.config.get("enable_phase11_1h_portfolio", False):
            p11_sig = self.analyze_phase11_1h_portfolio(symbol)
            if p11_sig:
                return p11_sig

        # Phase 9 Primary All-Weather Engine: 1H Donchian-20 Breakout + ADX >= 22 (Elite-7)
        if self.config.get("enable_1h_donchian", False):
            p9_sig = self.analyze_1h_donchian(symbol)
            if p9_sig:
                return p9_sig

        # Phase 8 Engine: Check 15m Institutional Trend Pullback on newly closed 15m bars
        if self.config.get("enable_15m_pullback", True):
            p8_sig = self.analyze_15m_pullback(symbol)
            if p8_sig:
                return p8_sig

        current_price = float(df['Close'].iloc[-1])
        if "BTC/" in symbol and len(df) >= 6:
            p_5m_ago = float(df['Close'].iloc[-6])
            if p_5m_ago > 0:
                self.btc_5m_change_pct = ((current_price - p_5m_ago) / p_5m_ago) * 100.0

        # 1. Indicators: Rolling VWAP(30), SMA20, SMA40, ATR(14), Vol_MA20
        df = df.copy()
        typical_price = (df['High'] + df['Low'] + df['Close']) / 3.0
        df['VWAP']    = (typical_price * df['Volume']).rolling(30).sum() / (df['Volume'].rolling(30).sum() + 1e-9)
        df['SMA20']   = df['Close'].rolling(20).mean()
        df['SMA40']   = df['Close'].rolling(40).mean()
        df['Vol_MA20']= df['Volume'].rolling(20).mean()
        df['ATR']     = self._calculate_atr(df, 14)

        vwap     = float(df['VWAP'].iloc[-1])
        sma20    = float(df['SMA20'].iloc[-1])
        sma40    = float(df['SMA40'].iloc[-1])
        atr      = float(df['ATR'].iloc[-1]) if not pd.isna(df['ATR'].iloc[-1]) else current_price * 0.004
        vol_ma   = float(df['Vol_MA20'].iloc[-2])  # Use completed 20 bars so newly-opened 1m candle isn't biased
        # Use max of current live candle volume OR last completed 1m candle volume (catches spikes even at second 02 of a new minute!)
        curr_vol = max(float(df['Volume'].iloc[-1]), float(df['Volume'].iloc[-2]))

        if vol_ma <= 0:
            return {"symbol": symbol, "signal": "WAIT", "reasons": ["Zero Volume"]}

        vol_multiple = curr_vol / vol_ma

        # 2. 30-Minute High/Low Box (Prior 30 bars of 1m candles, excluding current bar)
        box_30m_high = float(df['High'].iloc[-31:-1].max())
        box_30m_low  = float(df['Low'].iloc[-31:-1].min())
        box_height   = max(box_30m_high - box_30m_low, 1e-9)
        pos_in_box   = (current_price - box_30m_low) / box_height  # 0.0 = at 30m Low, 1.0 = at 30m High
        box_range_pct = (box_height / max(current_price, 1e-9)) * 100.0
        atr_pct       = (atr / max(current_price, 1e-9)) * 100.0

        # Pure Phase 8/9/11 Gate: preserve live Vol/Box radar telemetry while blocking legacy 1M_ORDERFLOW entries
        if (self.config.get("enable_phase11_1h_portfolio", False) or self.config.get("enable_1h_donchian", False) or self.config.get("enable_15m_pullback", True)) and not self.config.get("enable_1m_fallback", False):
            active_lbl = (
                "Phase 11 3-Engine 1H Portfolio"
                if self.config.get("enable_phase11_1h_portfolio", False)
                else ("Phase 9 Pure 1H_DONCHIAN_20" if self.config.get("enable_1h_donchian", False) else "Phase 8 Pure 15M_PULLBACK")
            )
            return {
                "symbol": symbol,
                "signal": "WAIT",
                "vol_mult": round(vol_multiple, 2),
                "pos_in_box": round(pos_in_box * 100, 1),
                "reasons": [f"{active_lbl} (Vol: {vol_multiple:.1f}x | Box: {pos_in_box*100:.0f}%)"]
            }

        # Phase 5.3 Hard Micro-Box Immunity: Unconditionally block compressed 30m boxes (<0.55% Majors / <0.72% Alphas)
        # Eliminates 100% of micro-range stop-outs & 30m timeouts (e.g. SUI 0.39%, BTC 0.39%, ETH 0.53%)
        min_box_pct = 0.55 if symbol in MAJOR_TIER_COINS else 0.72
        min_atr_pct = 0.048 if symbol in MAJOR_TIER_COINS else 0.068
        if box_range_pct < min_box_pct or atr_pct < min_atr_pct:
            return {
                "symbol": symbol, "signal": "WAIT",
                "vol_mult": round(vol_multiple, 2), "pos_in_box": round(pos_in_box * 100, 1),
                "reasons": [f"Micro-Box Range Guard (30mBox: {box_range_pct:.2f}% < {min_box_pct:.2f}% or ATR: {atr_pct:.3f}%)"]
            }

        # Check for Golden Era PDL/PDH Liquidity Sweep (wicked near/outside 30m box & reclaimed, still in valid half of box)
        recent_low  = float(df['Low'].iloc[-3:].min())
        recent_high = float(df['High'].iloc[-3:].max())

        # Strict VWAP Alignment Rule (Learned from ETH 1665 < VWAP 1668.3 & BTC 59700 > VWAP 59624):
        # Never allow a PDL sweep Long below VWAP, and never allow a PDH sweep Short above VWAP!
        bullish_pdl_sweep = (
            (recent_low <= box_30m_low * 1.0015 or pos_in_box <= 0.25)
            and (pos_in_box <= 0.50)
            and (current_price > float(df['Open'].iloc[-1]))
            and (current_price >= vwap)
            and (sma20 >= sma40 * 0.998)
        )
        bearish_pdh_sweep = (
            (recent_high >= box_30m_high * 0.9985 or pos_in_box >= 0.75)
            and (pos_in_box >= 0.50)
            and (current_price < float(df['Open'].iloc[-1]))
            and (current_price <= vwap)
            and (sma20 <= sma40 * 1.002)
        )

        # 3. Tier & Time-of-Day Thresholds (5m HTF Trend + Volatility Floor now handles midday quality without inflating spike_req by 1.15x!)
        spike_req = self.dynamic_params["major_vol_spike"] if symbol in MAJOR_TIER_COINS else self.dynamic_params["vol_spike"]
        cvd_req   = self.dynamic_params["cvd_req"]
        obi_req   = self.dynamic_params["obi_req"]

        # If a confirmed 30m PDL/PDH sweep OR discount-zone 1m reversal candle occurs, slightly relax volume floor
        is_discount_turn_candidate = (
            (0.15 <= pos_in_box <= 0.58 and current_price > float(df['Open'].iloc[-1]) and current_price >= float(df['High'].iloc[-2]))
            or (0.42 <= pos_in_box <= 0.85 and current_price < float(df['Open'].iloc[-1]) and current_price <= float(df['Low'].iloc[-2]))
        )
        effective_spike_req = (
            spike_req * 0.75 if (bullish_pdl_sweep or bearish_pdh_sweep)
            else (max(1.85, spike_req * 0.86) if is_discount_turn_candidate else spike_req)
        )

        if vol_multiple < effective_spike_req:
            return {
                "symbol": symbol,
                "signal": "WAIT",
                "vol_mult": round(vol_multiple, 2),
                "req_vol": round(effective_spike_req, 2),
                "pos_in_box": round(pos_in_box * 100, 1),
                "reasons": [f"Vol: {vol_multiple:.1f}x < {effective_spike_req:.2f}x | BoxPos: {pos_in_box*100:.0f}%"]
            }

        # 4. Fetch Order Flow (CVD) & Live Order Book Imbalance (OBI) + Bid/Ask Spread Filter
        flow = self._get_trade_based_metrics(symbol)
        cvd  = flow.get("cvd", 0.0)
        ob   = self._get_orderbook_microstructure(symbol)
        obi  = ob.get("obi", 0.0)
        spread_pct = ob.get("spread_pct", 0.0)

        max_spread = 0.0006 if symbol in MAJOR_TIER_COINS else 0.0011
        if spread_pct > max_spread:
            return {
                "symbol": symbol, "signal": "WAIT",
                "vol_mult": round(vol_multiple, 2), "pos_in_box": round(pos_in_box * 100, 1),
                "reasons": [f"Spread too wide ({spread_pct*100:.3f}% > {max_spread*100:.2f}%)"]
            }

        # 5. Fetch 5-Minute Higher-Timeframe (HTF) Trend Alignment, 1h/3h Efficiency Ratio & Fast 15m Squeeze-Ignition ER
        htf = self._get_htf_5m_trend(symbol)
        er_1h = float(htf.get("er_1h", 0.30))
        er_3h = float(htf.get("er_3h", er_1h))
        net_15m  = abs(current_price - float(df['Close'].iloc[-16])) if len(df) >= 16 else 0.0
        path_15m = float(df['Close'].diff().abs().iloc[-15:].sum()) if len(df) >= 16 else 1.0
        er_15m   = net_15m / max(path_15m, 1e-9)
        is_squeeze_ignition = (er_15m >= 0.50) and (vol_multiple >= 2.6) and (box_range_pct >= min_box_pct)
        has_macro_pullback_trend = bool(htf.get("bull_pullback") or htf.get("bear_pullback")) and (er_3h >= 0.24)
        eff_er = max(er_1h, round(er_15m * 0.85, 3) if is_squeeze_ignition else 0.0, round(er_3h * 0.85, 3) if has_macro_pullback_trend else 0.0)

        if box_range_pct < min_box_pct and htf.get("range_1h_pct", 1.0) < 1.05 and vol_multiple < 3.0:
            return {
                "symbol": symbol, "signal": "WAIT",
                "vol_mult": round(vol_multiple, 2), "pos_in_box": round(pos_in_box * 100, 1),
                "reasons": [f"Narrow Box Chop Guard (30m:{box_range_pct:.2f}%, 1h:{htf.get('range_1h_pct', 0):.2f}%)"]
            }
        # Phase 6.2 Chop Shield: Blocks dead chop while allowing 3h macro trend pullbacks (where 1h ER dips during the bounce!)
        if eff_er < 0.22:
            return {
                "symbol": symbol, "signal": "WAIT",
                "vol_mult": round(vol_multiple, 2), "pos_in_box": round(pos_in_box * 100, 1),
                "reasons": [f"Whipsaw Chop Guard (EffER {eff_er:.2f} < 0.22 | 1h:{er_1h:.2f}, 3h:{er_3h:.2f}, 15m:{er_15m:.2f})"]
            }

        rsi_1m_raw = float(self._calculate_rsi(df['Close'], 14).iloc[-1])
        rsi_1m_val = 50.0 if pd.isna(rsi_1m_raw) else rsi_1m_raw
        rsi_5m_val = float(htf.get("rsi5m", 50.0))
        bar_rng    = max(float(df['High'].iloc[-1]) - float(df['Low'].iloc[-1]), 1e-9)
        close_pos  = (current_price - float(df['Low'].iloc[-1])) / bar_rng
        vwap_stretch_pct = (abs(current_price - vwap) / max(vwap, 1e-9)) * 100.0

        high_4h            = float(htf.get("high_4h", 0.0))
        low_4h             = float(htf.get("low_4h", 0.0))
        ema50_5m           = float(htf.get("ema50", 0.0))
        htf_bull_any       = bool(htf.get("bull") or htf.get("bull_pullback"))
        htf_bear_any       = bool(htf.get("bear") or htf.get("bear_pullback"))

        reasons = [
            f"Vol: {vol_multiple:.1f}x (Req: {effective_spike_req:.2f}x) | CVD: {cvd:+.2f} | OBI: {obi:+.2f} | 30mBox: {pos_in_box*100:.0f}% (Rng:{box_range_pct:.2f}%) | 5mTrend:{'BULL' if htf['bull'] else ('BULL-DIP' if htf.get('bull_pullback') else ('BEAR' if htf['bear'] else ('BEAR-RLY' if htf.get('bear_pullback') else 'FLAT')))} (ER:{eff_er:.2f}) | BTC5m: {self.btc_5m_change_pct:+.2f}%"
        ]

        is_alpha          = (symbol in ALPHA_TIER_COINS)
        breakout_er_req   = 0.45 if is_alpha else 0.36
        breakout_rng_req  = 0.82 if is_alpha else 0.68

        # ── LONG EVALUATION (Phase 7.1: 5m Trend Pullback Dip Reclaim vs Non-Stretched 4h Breakout) ─────
        bar_bull_mom = (current_price >= float(df['Open'].iloc[-1])) and (current_price >= float(df['Close'].iloc[-3]))
        is_bull_trend = (current_price >= vwap) and (current_price >= sma20) and (sma20 >= sma40 * 0.9985) and bar_bull_mom and htf["bull"]
        macro_bull_floor_ok = (ema50_5m <= 0) or (current_price >= ema50_5m * 0.9960)
        is_bull_dip_reclaim = (
            htf_bull_any
            and macro_bull_floor_ok
            and (0.15 <= pos_in_box <= 0.58)
            and (current_price > float(df['Open'].iloc[-1]))
            and (current_price >= float(df['High'].iloc[-2]))
            and (close_pos >= 0.58)
            and (28.0 <= rsi_1m_val <= 58.0)
            and (cvd >= 0.20 and obi >= 0.10)
        )
        btc_allows_long = (self.btc_5m_change_pct >= -0.05 and self.btc_15m_change_pct >= -0.25) if "BTC/" in symbol else (self.btc_5m_change_pct >= -0.08 and self.btc_15m_change_pct >= -0.25)
        is_high_er_breakout_long = (
            (eff_er >= breakout_er_req) and (box_range_pct >= breakout_rng_req)
            and htf["bull"] and (0.62 < pos_in_box <= 1.18)
            and (vwap_stretch_pct <= 0.50)
            and (cvd >= 0.28) and (obi >= 0.14)
            and (rsi_1m_val <= (61.0 if is_alpha else 63.0))
            and (self.btc_5m_change_pct >= (0.04 if is_alpha else -0.01))
        )
        not_bull_trap = (0.15 <= pos_in_box <= 0.62) or is_high_er_breakout_long
        long_cvd_req = max(cvd_req, 0.22)
        eff_long_stretch_cap = 0.75 if is_bull_dip_reclaim else 0.50
        long_quality = (28.0 <= rsi_1m_val <= 65.0) and (rsi_5m_val <= 70.0) and (vwap_stretch_pct <= eff_long_stretch_cap) and (close_pos >= 0.55)

        if (is_bull_trend or is_bull_dip_reclaim or (bullish_pdl_sweep and htf_bull_any)) and not_bull_trap and btc_allows_long and long_quality:
            fill_ask = ob.get("best_ask") if ob.get("best_ask", 0) > 0 else current_price
            maker_bid = ob.get("best_bid") if ob.get("best_bid", 0) > 0 else fill_ask
            headroom_pct = ((box_30m_high - fill_ask) / max(fill_ask, 1e-9)) * 100.0
            room_4h_high_pct = ((high_4h - fill_ask) / max(fill_ask, 1e-9)) * 100.0 if high_4h > 0 else 1.0
            is_blue_sky_4h   = (high_4h > 0) and (fill_ask >= high_4h * 0.9995) and (vwap_stretch_pct <= 0.50) and (eff_er >= 0.38) and (cvd >= 0.30) and (obi >= 0.15) and (rsi_1m_val <= 63.0)
            cleared_4h_ceiling = (pos_in_box <= 0.62) or (room_4h_high_pct >= 0.45) or is_blue_sky_4h
            vwap_ok = macro_bull_floor_ok if is_bull_dip_reclaim else (fill_ask >= vwap)
            has_long_room = (headroom_pct >= 0.34) or (is_high_er_breakout_long and cleared_4h_ceiling)
            if cleared_4h_ceiling and has_long_room and vwap_ok and ((cvd >= long_cvd_req and obi >= 0.10) or (obi >= 0.24 and cvd >= 0.16) or (is_bull_dip_reclaim and cvd >= 0.20 and obi >= 0.10) or (bullish_pdl_sweep and cvd >= 0.18 and obi >= 0.10)):
                tag = "5m+1m PDL Sweep + OrderFlow" if bullish_pdl_sweep else ("5m Trend Pullback Reclaim" if is_bull_dip_reclaim else ("4h Blue-Sky Breakout" if is_blue_sky_4h else ("High-ER Trend Breakout" if is_high_er_breakout_long else "5m+1m Golden Era Trend + OBI/CVD")))
                reasons.append(f"🔥 LONG [{tag}]: MakerBid={maker_bid:.5g} (Ask={fill_ask:.5g}) | VWAP={vwap:.5g} | Headroom={headroom_pct:.2f}% (4hRm:{room_4h_high_pct:.2f}%) | ER={eff_er:.2f} | RSI1m={rsi_1m_val:.0f}")
                return {
                    "symbol": symbol, "signal": "BUY", "reasons": reasons,
                    "price": fill_ask, "best_bid": maker_bid, "best_ask": fill_ask,
                    "atr": atr, "obi": obi, "cvd": cvd,
                    "vol_mult": round(vol_multiple, 2), "er_1h": round(eff_er, 3),
                    "box_range_pct": round(box_range_pct, 3),
                    "vwap_stretch_pct": round(vwap_stretch_pct, 3),
                    "rsi_1m": round(rsi_1m_val, 1)
                }

        # ── SHORT EVALUATION (Phase 7.1: 5m Trend Rally Rejection vs Non-Stretched 4h Breakdown) ────
        bar_bear_mom = (current_price <= float(df['Open'].iloc[-1])) and (current_price <= float(df['Close'].iloc[-3]))
        is_bear_trend = (current_price <= vwap * 0.9995) and (current_price <= sma20) and (sma20 <= sma40 * 1.0015) and bar_bear_mom and htf["bear"]
        macro_bear_ceil_ok = (ema50_5m <= 0) or (current_price <= ema50_5m * 1.0040)
        is_bear_rally_reject = (
            htf_bear_any
            and macro_bear_ceil_ok
            and (0.42 <= pos_in_box <= 0.85)
            and (current_price < float(df['Open'].iloc[-1]))
            and (current_price <= float(df['Low'].iloc[-2]))
            and (close_pos <= 0.42)
            and (42.0 <= rsi_1m_val <= 72.0)
            and (cvd <= -0.20 and obi <= -0.10)
        )
        btc_allows_short = (self.btc_5m_change_pct <= 0.05 and self.btc_15m_change_pct <= 0.25) if "BTC/" in symbol else (self.btc_5m_change_pct <= 0.08 and self.btc_15m_change_pct <= 0.25)
        is_high_er_breakdown_short = (
            (eff_er >= breakout_er_req) and (box_range_pct >= breakout_rng_req)
            and htf["bear"] and (-0.18 <= pos_in_box < 0.38)
            and (vwap_stretch_pct <= 0.50)
            and (cvd <= -0.28) and (obi <= -0.14)
            and (rsi_1m_val >= (39.0 if is_alpha else 37.0))
            and (self.btc_5m_change_pct <= (-0.04 if is_alpha else 0.01))
        )
        not_bear_trap = (0.38 <= pos_in_box <= 0.85) or is_high_er_breakdown_short
        short_cvd_req = max(cvd_req, 0.24)
        eff_short_stretch_cap = 0.75 if is_bear_rally_reject else 0.50
        short_quality = (35.0 <= rsi_1m_val <= 72.0) and (rsi_5m_val >= 28.0) and (vwap_stretch_pct <= eff_short_stretch_cap) and (close_pos <= 0.45)

        if (is_bear_trend or is_bear_rally_reject or (bearish_pdh_sweep and htf_bear_any)) and not_bear_trap and btc_allows_short and short_quality:
            fill_bid = ob.get("best_bid") if ob.get("best_bid", 0) > 0 else current_price
            maker_ask = ob.get("best_ask") if ob.get("best_ask", 0) > 0 else fill_bid
            downroom_pct = ((fill_bid - box_30m_low) / max(fill_bid, 1e-9)) * 100.0
            room_4h_low_pct = ((fill_bid - low_4h) / max(fill_bid, 1e-9)) * 100.0 if low_4h > 0 else 1.0
            # Phase 7.1 Anti-Capitulation Guard: Blocks shorting 4h lows when RSI1m < 37 or stretched > 0.50% below VWAP (blocks BTC $47,278 under VWAP $47,631!)
            is_blue_sky_4h_bear = (low_4h > 0) and (fill_bid <= low_4h * 1.0005) and (vwap_stretch_pct <= 0.50) and (eff_er >= 0.38) and (cvd <= -0.30) and (obi <= -0.15) and (rsi_1m_val >= 37.0)
            cleared_4h_floor = (pos_in_box >= 0.38) or (room_4h_low_pct >= 0.45) or is_blue_sky_4h_bear
            vwap_short_ok = macro_bear_ceil_ok if is_bear_rally_reject else (fill_bid <= vwap)
            has_short_room = (downroom_pct >= 0.34) or (is_high_er_breakdown_short and cleared_4h_floor)
            if cleared_4h_floor and has_short_room and vwap_short_ok and ((cvd <= -short_cvd_req and obi <= -0.10) or (obi <= -0.24 and cvd <= -0.16) or (is_bear_rally_reject and cvd <= -0.20 and obi <= -0.10) or (bearish_pdh_sweep and cvd <= -0.18 and obi <= -0.10)):
                tag = "30m PDH Fakeout Sweep + OrderFlow" if bearish_pdh_sweep else ("5m Trend Rally Rejection" if is_bear_rally_reject else ("4h Blue-Sky Breakdown" if is_blue_sky_4h_bear else ("High-ER Bear Breakdown" if is_high_er_breakdown_short else "Golden Era Bear Trend + OBI/CVD")))
                reasons.append(f"🩸 SHORT [{tag}]: MakerAsk={maker_ask:.5g} (Bid={fill_bid:.5g}) | VWAP={vwap:.5g} | Downroom={downroom_pct:.2f}% (4hRm:{room_4h_low_pct:.2f}%) | ER={eff_er:.2f} | RSI1m={rsi_1m_val:.0f}")
                return {
                    "symbol": symbol, "signal": "SELL", "reasons": reasons,
                    "price": fill_bid, "best_bid": fill_bid, "best_ask": maker_ask,
                    "atr": atr, "obi": obi, "cvd": cvd,
                    "vol_mult": round(vol_multiple, 2), "er_1h": round(eff_er, 3),
                    "box_range_pct": round(box_range_pct, 3),
                    "vwap_stretch_pct": round(vwap_stretch_pct, 3),
                    "rsi_1m": round(rsi_1m_val, 1)
                }

        return {
            "symbol": symbol, "signal": "WAIT", "reasons": reasons,
            "vol_mult": round(vol_multiple, 2), "cvd": round(cvd, 2), "obi": round(obi, 2),
            "pos_in_box": round(pos_in_box * 100, 1)
        }

    def process_pending_maker_order(self, symbol, current_price, bar_high=None, bar_low=None):
        """Phase 6 Realistic Post-Only Maker Fill Engine (Zero Sim Bias):
        Verifies resting Maker Bid/Ask is actually touched within 14s before granting 0.02% Maker fee."""
        if symbol not in self.pending_maker_orders:
            return
        ord_info = self.pending_maker_orders[symbol]
        sig      = ord_info["signal_data"]
        side     = sig["signal"]
        limit_p  = float(ord_info["limit_price"])
        eff_high = max(current_price, float(bar_high)) if bar_high is not None else current_price
        eff_low  = min(current_price, float(bar_low))  if bar_low  is not None else current_price

        filled = (eff_low <= limit_p) if side == "BUY" else (eff_high >= limit_p)
        if filled:
            del self.pending_maker_orders[symbol]
            sig_copy = dict(sig)
            sig_copy["price"] = limit_p
            sig_copy["entry_is_maker"] = True
            sig_copy["_from_pending_maker"] = True
            print(f"✅ [POST-ONLY MAKER FILLED] {side} {symbol} @ {limit_p:.6g} (0.02% Maker entry fee locked!)")
            self.execute_scalp(sig_copy)
            return

        if (time.time() - ord_info["created_at"]) >= ord_info.get("ttl", 14.0):
            del self.pending_maker_orders[symbol]
            if sig.get("maker_only", False) or self.config.get("strict_maker_only", True):
                print(f"🛡️ [POST-ONLY EXPIRED] {side} {symbol} @ {limit_p:.6g} untouched in {int(ord_info.get('ttl', 14))}s -> Maker-Only (zero Taker chase).")
                return
            drift_pct = abs(current_price - limit_p) / max(limit_p, 1e-9)
            max_drift = 0.0015 if ((float(sig.get("er_1h", 0.0)) >= 0.45) or (float(sig.get("vol_mult", 0.0)) >= 3.2)) else 0.0010
            if drift_pct <= max_drift:
                sig_copy = dict(sig)
                sig_copy["price"] = current_price
                sig_copy["entry_is_maker"] = False
                sig_copy["_from_pending_maker"] = True
                print(f"⚡ [MAKER->TAKER FALLBACK] {side} {symbol} @ {current_price:.6g} (moved +{drift_pct*100:.2f}% in favor, filled via Taker)")
                self.execute_scalp(sig_copy)
            else:
                print(f"🛡️ [POST-ONLY EXPIRED] {side} {symbol} @ {limit_p:.6g} untouched in 14s (ran +{drift_pct*100:.2f}% to {current_price:.6g}) -> skipped chasing.")

    # ── Trade Execution (Sim & Live Binance) ──────────────────
    def execute_scalp(self, signal_data):
        """V18 Execution with Post-Only Maker Queue, House-Money Principal Lock, and Live/Sim support."""
        symbol = signal_data['symbol']
        side   = signal_data['signal']
        price  = float(signal_data['price'])
        atr    = float(signal_data.get('atr', price * 0.004))

        if side not in ["BUY", "SELL"]:
            return
        if symbol in self.active_sim_positions:
            return
        if len(self.active_sim_positions) >= self.config.get("max_open_positions", 3):
            return

        # Forensic Guard #1 (Phase 5.2): Regime-Aware Directional Correlation Cap & 180s Same-Direction Stagger
        same_dir_count = sum(1 for p in self.active_sim_positions.values() if p.get("side") == side)
        sig_er = float(signal_data.get("er_1h", 0.30))
        max_same_dir = 2 if sig_er >= 0.38 else 1
        if same_dir_count >= max_same_dir:
            print(f"🛡️ [CORRELATION CAP] Blocked {side} on {symbol}: already holding {same_dir_count} open {side} position(s) (ER={sig_er:.2f}, max {max_same_dir}).")
            return
        if self.active_sim_positions and not signal_data.get("custom_tp"):
            newest_open_age = min(time.time() - float(p.get("time", 0)) for p in self.active_sim_positions.values())
            req_stagger = 180 if same_dir_count >= 1 else 120
            if newest_open_age < req_stagger:
                print(f"⏱️ [STAGGER GUARD] Skipping {symbol}: last position opened {int(newest_open_age)}s ago (< {req_stagger}s stagger cooldown).")
                return

        if not self._is_funding_rate_safe(symbol, side):
            return

        # Phase 6 & 8: Queue Realistic Post-Only Maker Order first in SIM mode (unless manual, breakout Taker, or returning from Maker fill)
        if not self.is_live and signal_data.get("maker_only", True) and not signal_data.get("custom_tp") and not signal_data.get("_from_pending_maker"):
            if symbol in self.pending_maker_orders:
                return
            maker_p = float(signal_data.get("best_bid") or price) if side == "BUY" else float(signal_data.get("best_ask") or price)
            maker_ttl = float(signal_data.get("maker_ttl", 14.0))
            self.pending_maker_orders[symbol] = {
                "signal_data": signal_data,
                "limit_price": maker_p,
                "created_at":  time.time(),
                "ttl":         maker_ttl
            }
            print(f"⏳ [POST-ONLY MAKER QUEUED] {side} {symbol} resting @ {maker_p:.6g} (targeting 0.02% Maker entry fee, {int(maker_ttl)}s window)")
            return

        is_p11 = signal_data.get("strategy") in PHASE11_STRATS
        is_1h_don = (signal_data.get("strategy") == "1H_DONCHIAN_20")
        is_15m_pb = (signal_data.get("strategy") == "15M_PULLBACK")
        leverage = self.config.get("leverage", 5)

        if is_p11:
            atr_1h = float(signal_data.get("atr_15m", atr))
            sl_dist = max(price * float(signal_data.get("sl_min", 0.008)), atr_1h * float(signal_data.get("sl_mult", 1.8)))
            tp_dist = max(price * float(signal_data.get("tp_min", 0.018)), atr_1h * float(signal_data.get("tp_mult", 4.0)))
            sl_pct = sl_dist / max(price, 1e-9)
            tp_pct = tp_dist / max(price, 1e-9)
            tp_idx = signal_data.get("custom_tp") or (price + tp_dist if side == "BUY" else price - tp_dist)
            sl_idx = signal_data.get("custom_sl") or (price - sl_dist if side == "BUY" else price + sl_dist)
            p11_risk_pct = float(self.config.get("phase11_risk_pct", 1.20)) / 100.0
            notional = min(self.capital * leverage, (self.capital * p11_risk_pct) / max(sl_pct, 1e-6))
            qty = notional / price
            is_aplus_major = False
        elif is_1h_don:
            atr_1h = float(signal_data.get("atr_15m", atr))
            sl_dist = max(price * 0.0080, atr_1h * 2.0)
            tp_dist = max(price * 0.0180, atr_1h * 4.5)
            sl_pct = sl_dist / max(price, 1e-9)
            tp_pct = tp_dist / max(price, 1e-9)
            tp_idx = signal_data.get("custom_tp") or (price + tp_dist if side == "BUY" else price - tp_dist)
            sl_idx = signal_data.get("custom_sl") or (price - sl_dist if side == "BUY" else price + sl_dist)
            don_risk_pct = float(self.config.get("donchian_1h_risk_pct", 0.60)) / 100.0
            notional = min(self.capital * leverage, (self.capital * don_risk_pct) / max(sl_pct, 1e-6))
            qty = notional / price
            is_aplus_major = False
        elif is_15m_pb:
            atr_15m = float(signal_data.get("atr_15m", atr))
            sl_dist = max(price * 0.0050, atr_15m * 1.8)
            tp_dist = max(price * 0.0110, atr_15m * 3.8)
            sl_pct = sl_dist / max(price, 1e-9)
            tp_pct = tp_dist / max(price, 1e-9)
            tp_idx = signal_data.get("custom_tp") or (price + tp_dist if side == "BUY" else price - tp_dist)
            sl_idx = signal_data.get("custom_sl") or (price - sl_dist if side == "BUY" else price + sl_dist)
            pb_risk_pct = float(self.config.get("pullback_15m_risk_pct", 0.80)) / 100.0
            notional = min(self.capital * leverage, (self.capital * pb_risk_pct) / max(sl_pct, 1e-6))
            qty = notional / price
            is_aplus_major = False
        else:
            # Dynamic ATR-based TP & SL (clamped by safe floor & ceiling so fees are always cleared)
            min_sl_pct = self.config.get('stop_loss_pct', 0.45) / 100.0
            min_tp_pct = self.config.get('take_profit_pct', 0.90) / 100.0
            atr_sl_mult = self.config.get('atr_sl_multiplier', 1.2)
            atr_tp_mult = self.config.get('atr_tp_multiplier', 2.4)

            sl_pct = min(0.015, max(min_sl_pct, (atr * atr_sl_mult) / price))
            tp_pct = min(0.030, max(min_tp_pct, (atr * atr_tp_mult) / price))

            if side == "BUY":
                tp_idx = signal_data.get("custom_tp") or (price * (1 + tp_pct))
                sl_idx = signal_data.get("custom_sl") or (price * (1 - sl_pct))
            else:
                tp_idx = signal_data.get("custom_tp") or (price * (1 - tp_pct))
                sl_idx = signal_data.get("custom_sl") or (price * (1 + sl_pct))

            # Phase 7.1: 12% A+ Conviction + House-Money Sizing ONLY on fresh/pullback waves (vwap_stretch <= 0.40%, RSI1m 38-62)
            sig_rng     = float(signal_data.get("box_range_pct", 0.0))
            sig_cvd     = float(signal_data.get("cvd", 0.0))
            sig_obi     = float(signal_data.get("obi", 0.0))
            sig_stretch = float(signal_data.get("vwap_stretch_pct", 0.50))
            sig_rsi     = float(signal_data.get("rsi_1m", 50.0))
            is_aplus_major = (
                (symbol in MAJOR_TIER_COINS)
                and not signal_data.get("custom_tp")
                and (sig_er >= 0.45)
                and (sig_rng >= 0.80)
                and (sig_stretch <= 0.40)
                and (38.0 <= sig_rsi <= 62.0)
                and (abs(sig_cvd) >= 0.32)
                and ((abs(sig_obi) >= 0.20) or (sig_er >= 0.55 and abs(sig_cvd) >= 0.40 and abs(sig_obi) >= 0.14))
            )
            if is_aplus_major:
                base_risk_pct = self.config.get("aplus_major_risk_pct", 12.0)
            elif symbol in MAJOR_TIER_COINS:
                base_risk_pct = self.config.get("major_tier_risk_pct", 8.0)
            else:
                base_risk_pct = self.config.get("risk_per_trade_pct", 4.5)

            # Principal-Lock Shield & House-Money Cushion Accelerator:
            profit_cushion = max(0.0, self.capital - self.initial_capital)
            if self.capital < self.initial_capital:
                base_risk_pct *= 0.85
            elif is_aplus_major and profit_cushion > 0:
                cushion_pct = (profit_cushion / max(self.initial_capital, 1.0)) * 100.0
                hm_boost = min(4.0, cushion_pct * 0.60)
                base_risk_pct = min(16.0, base_risk_pct + hm_boost)

            risk_pct = base_risk_pct / 100.0
            vol_scale = min(1.0, min_sl_pct / max(sl_pct, 1e-6))
            notional  = self.capital * risk_pct * leverage * vol_scale
            qty       = notional / price
        entry_is_maker = bool(signal_data.get("entry_is_maker", False))

        if self.is_live:
            maker_target = float(signal_data.get("best_bid") or price) if side == "BUY" else float(signal_data.get("best_ask") or price)
            live_res = self.execute_live_order(symbol, side, notional, price, tp_idx, sl_idx, leverage, maker_price=maker_target, allow_taker_fallback=is_aplus_major)
            if live_res.get("status") != "SUCCESS":
                return
            price          = float(live_res.get("entry_price", price))
            qty            = float(live_res.get("qty", qty))
            tp_idx         = float(live_res.get("tp", tp_idx))
            sl_idx         = float(live_res.get("sl", sl_idx))
            entry_is_maker = bool(live_res.get("entry_is_maker", False))
            notional       = qty * price

        self.active_sim_positions[symbol] = {
            "side":            side,
            "strategy":        signal_data.get("strategy", "1M_ORDERFLOW"),
            "atr_15m":         float(signal_data.get("atr_15m", 0.0)),
            "entry_price":     price,
            "current_price":   price,
            "qty":             qty,
            "orig_qty":        qty,
            "notional":        round(notional, 2),
            "leverage":        leverage,
            "tp":              tp_idx,
            "sl":              sl_idx,
            "peak_price":      price,
            "trailing_active": False,
            "breakeven_locked": False,
            "entry_is_maker":  entry_is_maker,
            "unrealized_pnl":  0.0,
            "time":            time.time(),
            "opened_at":       datetime.now().isoformat(),
            "is_live":         bool(self.is_live),
            "p50_mult":        float(signal_data.get("p50_mult", 1.8)),
            "max_hold_sec":    int(signal_data.get("max_hold_sec", 43200)),
        }
        self._save_active_positions()
        tier = signal_data.get("strategy", "1H") if is_p11 else ("15M-PB" if is_15m_pb else ("ALPHA" if symbol in ALPHA_TIER_COINS else ("MAJOR-A+" if is_aplus_major else "MAJOR")))
        mode_lbl = "LIVE" if self.is_live else "SIM"
        fee_lbl = "MAKER 0.02%" if entry_is_maker else "TAKER 0.04%"
        print(f"🟢 [{mode_lbl} ENTRY-{tier} | {fee_lbl}] {side} {symbol} @ {price:.6g} "
              f"| TP: {tp_idx:.6g} (+{tp_pct*100:.2f}%) | SL: {sl_idx:.6g} (-{sl_pct*100:.2f}%) | Notional: ${notional:.2f}")

    # ── Live Binance Futures Order Execution & Management ─────
    def execute_live_order(self, symbol, side, notional_usd, price, tp, sl, leverage=5, maker_price=None, allow_taker_fallback=True):
        if not self.is_live:
            return {"status": "ERROR", "msg": "Not in Live Mode"}
        try:
            self.exchange.load_markets()
            # Safeguard #2: Enforce ISOLATED Margin Mode so a position can never touch cross-account collateral
            try:
                self.exchange.set_margin_mode('isolated', symbol)
            except Exception as m_err:
                if "No need to change margin type" not in str(m_err):
                    print(f"ℹ️ [MARGIN MODE] {symbol}: {m_err}")

            self.exchange.set_leverage(int(leverage), symbol)
            raw_qty  = max(notional_usd, 11.0) / price
            qty      = float(self.exchange.amount_to_precision(symbol, raw_qty))
            tp_price = float(self.exchange.price_to_precision(symbol, tp))
            sl_price = float(self.exchange.price_to_precision(symbol, sl))
            entry_side = 'buy' if side == "BUY" else 'sell'
            close_side = 'sell' if side == "BUY" else 'buy'

            # Phase 6: Attempt Post-Only Maker (GTX) Limit Entry first (0.02% Maker fee vs 0.04% Taker fee)
            order = None
            entry_is_maker = False
            filled_qty = 0.0
            fill_price = price
            if maker_price and maker_price > 0:
                try:
                    m_p = float(self.exchange.price_to_precision(symbol, maker_price))
                    gtx_ord = self.exchange.create_order(
                        symbol=symbol, type='LIMIT', side=entry_side, amount=qty, price=m_p,
                        params={'timeInForce': 'GTX'}
                    )
                    ord_id = gtx_ord.get('id')
                    for _ in range(4):
                        time.sleep(2.0)
                        chk = self.exchange.fetch_order(ord_id, symbol)
                        st  = (chk.get('status') or '').lower()
                        filled_qty = float(chk.get('filled') or 0.0)
                        if st == 'closed' or filled_qty >= qty * 0.99:
                            order = chk
                            fill_price = float(chk.get('average') or chk.get('price') or m_p)
                            qty = filled_qty
                            entry_is_maker = True
                            break
                    if not entry_is_maker:
                        try:
                            self.exchange.cancel_order(ord_id, symbol)
                        except Exception:
                            pass
                        if filled_qty > 0:
                            order = gtx_ord
                            qty = filled_qty
                            fill_price = m_p
                            entry_is_maker = True
                except Exception as gtx_err:
                    print(f"ℹ️ [LIVE GTX POST-ONLY] {symbol} crossed book ({gtx_err}) -> checking fallback.")

            if not order:
                max_live_drift = 0.0015 if allow_taker_fallback else 0.0010
                try:
                    tkr = self.market_exch.fetch_ticker(symbol)
                    now_p = float(tkr.get("last") or price)
                except Exception:
                    now_p = price
                ref_p = float(maker_price or price)
                if abs(now_p - ref_p) / max(ref_p, 1e-9) > max_live_drift:
                    return {"status": "SKIPPED", "msg": "Post-Only Maker unfilled & price drifted beyond safe chase threshold"}
                order = self.exchange.create_order(
                    symbol=symbol, type='MARKET', side=entry_side, amount=qty
                )
                fill_price = float(order.get("average") or order.get("price") or price)
                entry_is_maker = False

            # Safeguard #3: Naked-Position Failsafe (3-attempt retry on STOP_MARKET; emergency market close if SL cannot be placed!)
            sl_placed = False
            for attempt in range(3):
                try:
                    self.exchange.create_order(
                        symbol, 'STOP_MARKET', close_side, qty,
                        params={'stopPrice': sl_price, 'reduceOnly': True, 'workingType': 'MARK_PRICE'}
                    )
                    sl_placed = True
                    break
                except Exception as sl_err:
                    print(f"⚠️ [LIVE SL RETRY {attempt+1}/3] {symbol}: {sl_err}")
                    time.sleep(0.4)

            if not sl_placed:
                print(f"🚨 [NAKED POSITION FAILSAFE] Failed to place STOP_MARKET on {symbol}! Executing emergency MARKET close immediately!")
                self.exchange.create_order(symbol, 'MARKET', close_side, qty, params={'reduceOnly': True})
                return {"status": "ERROR", "msg": "SL placement failed -> Emergency market close executed"}

            try:
                q_50 = float(self.exchange.amount_to_precision(symbol, qty * 0.50))
                q_25 = float(self.exchange.amount_to_precision(symbol, qty * 0.25))
                q_rem = float(self.exchange.amount_to_precision(symbol, max(0.0, qty - q_50 - q_25)))
                tp1_p = float(self.exchange.price_to_precision(symbol, fill_price * (1.0048 if side == "BUY" else 0.9952)))
                tp2_p = float(self.exchange.price_to_precision(symbol, fill_price * (1.0105 if side == "BUY" else 0.9895)))
                tp3_p = float(self.exchange.price_to_precision(symbol, fill_price * (1.2500 if side == "BUY" else 0.7500)))
                if q_50 > 0 and q_25 > 0 and q_rem > 0:
                    self.exchange.create_order(symbol, 'LIMIT', close_side, q_50, tp1_p, params={'reduceOnly': True, 'timeInForce': 'GTC'})
                    self.exchange.create_order(symbol, 'LIMIT', close_side, q_25, tp2_p, params={'reduceOnly': True, 'timeInForce': 'GTC'})
                    self.exchange.create_order(symbol, 'LIMIT', close_side, q_rem, tp3_p, params={'reduceOnly': True, 'timeInForce': 'GTC'})
                else:
                    self.exchange.create_order(symbol, 'LIMIT', close_side, qty, tp_price, params={'reduceOnly': True, 'timeInForce': 'GTC'})
            except Exception as tp_err:
                print(f"⚠️ [LIVE TP NOTE] {symbol} TP Limit order warning (SL is active & local engine will manage TP): {tp_err}")

            print(f"🚀 [LIVE EXECUTED] {side} {qty} {symbol} @ {fill_price:.6g} ({'MAKER' if entry_is_maker else 'TAKER'}) | SL: {sl_price}")
            return {
                "status": "SUCCESS",
                "id": order.get("id"),
                "entry_price": fill_price,
                "qty": qty,
                "tp": tp_price,
                "sl": sl_price,
                "entry_is_maker": entry_is_maker
            }
        except Exception as e:
            print(f"❌ [LIVE ORDER ERROR] {symbol}: {e}")
            return {"status": "ERROR", "msg": str(e)}

    def update_live_tp_sl(self, symbol, side, new_tp=None, new_sl=None):
        if not self.is_live:
            return {"status": "ERROR", "msg": "Bot is in SIM mode"}
        try:
            self.exchange.load_markets()
            orders = self.exchange.fetch_open_orders(symbol)
            for o in orders:
                o_type = (o.get('type') or '').upper()
                is_tp_sl_stop = o_type in ['STOP_MARKET', 'TAKE_PROFIT_MARKET', 'STOP', 'TAKE_PROFIT']
                is_reduce_limit = (o_type == 'LIMIT') and bool(o.get('reduceOnly') or o.get('info', {}).get('reduceOnly'))
                if is_tp_sl_stop or is_reduce_limit:
                    self.exchange.cancel_order(o['id'], symbol)

            positions = self.exchange.fapiPrivateV2GetPositionRisk()
            b_sym = symbol.replace("/USDT:USDT", "USDT").replace("/USDT", "USDT").replace("/", "")
            active = [p for p in positions if p.get('symbol') == b_sym and float(p.get('positionAmt', 0)) != 0]
            if not active:
                return {"status": "ERROR", "msg": f"No live position for {symbol}"}
            qty = abs(float(active[0]['positionAmt']))
            close_side = 'sell' if float(active[0]['positionAmt']) > 0 else 'buy'

            if new_sl and new_sl > 0:
                sl_p = float(self.exchange.price_to_precision(symbol, new_sl))
                self.exchange.create_order(symbol, 'STOP_MARKET', close_side, qty, params={'stopPrice': sl_p, 'reduceOnly': True, 'workingType': 'MARK_PRICE'})
            if new_tp and new_tp > 0:
                tp_p = float(self.exchange.price_to_precision(symbol, new_tp))
                self.exchange.create_order(symbol, 'LIMIT', close_side, qty, tp_p, params={'reduceOnly': True, 'timeInForce': 'GTC'})
            return {"status": "SUCCESS", "msg": f"Updated {symbol} TP/SL"}
        except Exception as e:
            return {"status": "ERROR", "msg": str(e)}

    def close_live_position(self, symbol):
        if not self.is_live:
            return {"status": "ERROR", "msg": "Bot is in SIM mode"}
        try:
            self.exchange.cancel_all_orders(symbol)
            positions = self.exchange.fapiPrivateV2GetPositionRisk()
            b_sym = symbol.replace("/USDT:USDT", "USDT").replace("/USDT", "USDT").replace("/", "")
            active = [p for p in positions if p.get('symbol') == b_sym and float(p.get('positionAmt', 0)) != 0]
            if not active:
                return {"status": "SUCCESS", "msg": "Already flat"}
            qty = abs(float(active[0]['positionAmt']))
            close_side = 'sell' if float(active[0]['positionAmt']) > 0 else 'buy'
            order = self.exchange.create_order(symbol, 'MARKET', close_side, qty, params={'reduceOnly': True})
            return {"status": "SUCCESS", "order": order}
        except Exception as e:
            return {"status": "ERROR", "msg": str(e)}

    # ── Sim Position Manager (Conservative SL-First + Resting Maker Partial + Trail) ──
    def manage_sim_positions(self, symbol, current_price, bar_high=None, bar_low=None):
        if symbol not in self.active_sim_positions:
            return

        pos     = self.active_sim_positions[symbol]
        side    = pos['side']
        is_buy  = (side == "BUY")
        sgn     = 1.0 if is_buy else -1.0
        entry   = float(pos['entry_price'])
        tp      = float(pos['tp'])
        sl      = float(pos['sl'])
        orig_sl = sl

        eff_high = max(current_price, float(bar_high)) if bar_high is not None else current_price
        eff_low  = min(current_price, float(bar_low))  if bar_low  is not None else current_price

        pos['current_price'] = current_price
        pnl_pct_signed = sgn * (current_price - entry) / entry
        pos['unrealized_pnl'] = round((pos['qty'] * entry) * pnl_pct_signed, 4)

        trailing_enabled = self.config.get("trailing_stop_enabled", True)
        trig_pct   = self.config.get("trailing_trigger_pct", 0.44) / 100.0
        trail_dist = self.config.get("trailing_distance_pct", 0.18) / 100.0
        be_trig    = self.config.get("breakeven_trigger_pct", 0.29) / 100.0
        taker_rt_fee      = self.config.get("round_trip_fee_pct", 0.08) / 100.0
        entry_fee_pct     = 0.0002 if pos.get("entry_is_maker") else (taker_rt_fee * 0.5)
        maker_exit_rt_fee = entry_fee_pct + 0.0002
        taker_exit_rt_fee = entry_fee_pct + (taker_rt_fee * 0.5)

        # Step A — Conservative SL-First Check (Zero Sim Bias): check existing SL before applying new ratchets
        sl_hit = (eff_low <= sl) if is_buy else (eff_high >= sl)
        if sl_hit:
            if self.is_live:
                self.close_live_position(symbol)
            raw_pnl = (pos['qty'] * entry) * (sgn * (sl - entry) / entry)
            is_freeroll = bool(pos.get("partial_50_banked"))
            is_be_win = is_freeroll or (bool(pos.get("breakeven_locked")) and ((sl > entry) if is_buy else (sl < entry))) or (pos.get("strategy") in (("15M_PULLBACK", "1H_DONCHIAN_20") + PHASE11_STRATS) and ((sl > entry) if is_buy else (sl < entry)))
            res_lbl = "WIN" if is_be_win else "LOSS"
            rsn_lbl = "TRAILING_STOP" if (pos.get("strategy") in (("15M_PULLBACK", "1H_DONCHIAN_20") + PHASE11_STRATS) and is_be_win) else ("FREEROLL_RETEST" if (is_freeroll and not pos.get("partial_70_banked")) else ("MACRO_RUNNER_LOCK" if pos.get("partial_70_banked") else ("BREAKEVEN_LOCK" if is_be_win else "STOP_LOSS")))
            self._close_sim_trade(symbol, pos, sl, res_lbl, raw_pnl, rsn_lbl, is_maker_exit=False)
            return

        # Manual (app / console) trades: the user's own TP/SL are authoritative.
        # No 50/25/25 ladder, no 30m timeout, tagged MANUAL so they never pollute Phase 8 statistics.
        if pos.get("strategy") == "MANUAL":
            tp_hit = (eff_high >= tp) if is_buy else (eff_low <= tp)
            if tp_hit:
                if self.is_live:
                    self.close_live_position(symbol)
                raw_pnl = (pos['qty'] * entry) * (sgn * (tp - entry) / entry)
                self._close_sim_trade(symbol, pos, tp, "WIN", raw_pnl, "MANUAL_TP", is_maker_exit=True)
                return
            self._save_active_positions()
            return

        # Phase 9 Dedicated 1H Donchian-20 Breakout Manager (Exact 180d Walk-Forward Parity)
        if pos.get("strategy") == "1H_DONCHIAN_20":
            tp_hit = (eff_high >= tp) if is_buy else (eff_low <= tp)
            if tp_hit:
                if self.is_live:
                    self.close_live_position(symbol)
                raw_pnl = (pos['qty'] * entry) * (sgn * (tp - entry) / entry)
                self._close_sim_trade(symbol, pos, tp, "WIN", raw_pnl, "TAKE_PROFIT_1H", is_maker_exit=True)
                return

            fav_price = eff_high if is_buy else eff_low
            pos['peak_price'] = max(pos.get('peak_price', entry), fav_price) if is_buy else min(pos.get('peak_price', entry), fav_price)
            atr_1h = float(pos.get("atr_15m", entry * 0.008))
            if atr_1h > 0 and sgn * (pos['peak_price'] - entry) >= 2.0 * atr_1h:
                pos['trailing_active'] = True
                new_sl = pos['peak_price'] - sgn * (1.5 * atr_1h)
                if (new_sl > sl) if is_buy else (new_sl < sl):
                    pos['sl'] = new_sl
                    sl = new_sl
                    if self.is_live and abs(pos['sl'] - orig_sl) / max(orig_sl, 1e-9) >= 0.0008:
                        if (time.time() - pos.get('last_exchange_sl_sync', 0)) >= 8.0:
                            pos['last_exchange_sl_sync'] = time.time()
                            self.update_live_tp_sl(symbol, side, new_tp=pos['tp'], new_sl=pos['sl'])

            if (time.time() - pos['time']) >= 259200:  # 72h max hold
                if self.is_live:
                    self.close_live_position(symbol)
                raw_pnl = (pos['qty'] * entry) * pnl_pct_signed
                self._close_sim_trade(symbol, pos, current_price, "WIN" if raw_pnl > 0 else "LOSS", raw_pnl, "TIME_72H_1H", is_maker_exit=False)
                return

            self._save_active_positions()
            return

        # Phase 10/11 Dedicated Partial-50% + Breakeven Runner Manager (Exact Backtest Parity)
        if pos.get("strategy") in (("15M_PULLBACK",) + PHASE11_STRATS):
            fav_price = eff_high if is_buy else eff_low
            pos['peak_price'] = max(pos.get('peak_price', entry), fav_price) if is_buy else min(pos.get('peak_price', entry), fav_price)
            atr_15m = float(pos.get("atr_15m", entry * 0.004))
            p50_mult = float(pos.get("p50_mult", 1.8))
            max_hold_sec = int(pos.get("max_hold_sec", 43200))
            is_1h_p11 = pos.get("strategy") in PHASE11_STRATS

            if atr_15m > 0 and not pos.get("partial_50_banked"):
                pt_price = entry + sgn * (p50_mult * atr_15m)
                pt_hit = (eff_high >= pt_price) if is_buy else (eff_low <= pt_price)
                if pt_hit:
                    orig_qty = float(pos.get("orig_qty", pos["qty"]))
                    chunk_qty = pos["qty"] * 0.50
                    if self.is_live:
                        try:
                            close_side = "sell" if is_buy else "buy"
                            close_qty = float(self.exchange.amount_to_precision(symbol, chunk_qty))
                            if close_qty > 0:
                                self.exchange.create_order(symbol, "MARKET", close_side, close_qty, params={"reduceOnly": True})
                        except Exception as pe:
                            print(f"⚠️ [LIVE PARTIAL ERROR] {symbol}: {pe}")
                    chunk_notional = chunk_qty * entry
                    chunk_raw_pnl = chunk_notional * (sgn * (pt_price - entry) / entry)
                    chunk_fee_usd = chunk_notional * maker_exit_rt_fee
                    chunk_net_pnl = chunk_raw_pnl - chunk_fee_usd
                    self.capital         += chunk_net_pnl
                    self.session_pnl     += chunk_net_pnl
                    self.total_fees_paid += chunk_fee_usd
                    pos["orig_qty"]           = orig_qty
                    pos["qty"]                = pos["qty"] - chunk_qty
                    pos["notional"]           = round(pos["qty"] * entry, 2)
                    pos["partial_50_banked"]  = True
                    pos["breakeven_locked"]   = True
                    pos["partial_banked_pnl"] = round(float(pos.get("partial_banked_pnl", 0.0)) + chunk_net_pnl, 4)
                    pos["partial_banked_fee"] = round(float(pos.get("partial_banked_fee", 0.0)) + chunk_fee_usd, 4)
                    be_sl = entry + sgn * (0.15 * atr_15m)
                    if (be_sl > sl) if is_buy else (be_sl < sl):
                        pos["sl"] = be_sl
                        sl = be_sl
                        if self.is_live:
                            self.update_live_tp_sl(symbol, side, new_tp=pos["tp"], new_sl=pos["sl"])
                    print(f"💰 [PARTIAL 50% @ +{p50_mult:.1f} ATR] {symbol} ({side}) @ {pt_price:.6g} -> Banked +${chunk_net_pnl:.3f} net! Runner SL moved to BE+0.15 ATR ({sl:.6g}).")
                    self._save_pnl_state()

            tp_hit = (eff_high >= tp) if is_buy else (eff_low <= tp)
            if tp_hit:
                if self.is_live:
                    self.close_live_position(symbol)
                raw_pnl = (pos['qty'] * entry) * (sgn * (tp - entry) / entry)
                self._close_sim_trade(symbol, pos, tp, "WIN", raw_pnl, "TAKE_PROFIT_1H" if is_1h_p11 else "TAKE_PROFIT_15M", is_maker_exit=True)
                return

            if (time.time() - pos['time']) >= max_hold_sec:
                if self.is_live:
                    self.close_live_position(symbol)
                raw_pnl = (pos['qty'] * entry) * pnl_pct_signed
                self._close_sim_trade(symbol, pos, current_price, "WIN" if raw_pnl > 0 else "LOSS", raw_pnl, "TIME_1H" if is_1h_p11 else "TIME_12H_15M", is_maker_exit=False)
                return

            self._save_active_positions()
            return

        # Step B — Phase 7 Institutional 50/25/25 Structural Free-Roll & Uncapped Macro Wave Runner
        fav_price = eff_high if is_buy else eff_low
        pos['peak_price'] = max(pos.get('peak_price', entry), fav_price) if is_buy else min(pos.get('peak_price', entry), fav_price)
        favorable_gain = sgn * (fav_price - entry) / entry

        min_profit_floor = entry * (1.0 + sgn * (taker_exit_rt_fee + 0.0005))

        # Phase 7 Pyramid Tier 1: Bank 50% @ +0.48% (Maker Limit) -> Keep remaining 50% at its original -0.42% structural stop (funded by Tier-1 cash!) & uncap TP to +25%!
        # Why: Breakout retests (e.g. INIT retesting +0.41% before crashing -28.2%!) shake out tightened stops, whereas 50% @ +0.48% ALREADY pays for a full -0.42% stop on the second half!
        if favorable_gain >= 0.0048 and not pos.get('partial_50_banked'):
            partial_fill_p = entry * (1.0 + sgn * 0.0048)
            orig_qty       = float(pos.get('orig_qty', pos['qty']))
            chunk_qty      = pos['qty'] * 0.50
            chunk_notional = chunk_qty * entry
            chunk_raw_pnl  = chunk_notional * 0.0048
            chunk_fee_usd  = chunk_notional * maker_exit_rt_fee
            chunk_net_pnl  = chunk_raw_pnl - chunk_fee_usd
            self.capital         += chunk_net_pnl
            self.session_pnl     += chunk_net_pnl
            self.total_fees_paid += chunk_fee_usd
            pos['orig_qty']           = orig_qty
            pos['qty']                = pos['qty'] - chunk_qty
            pos['notional']           = round(pos['qty'] * entry, 2)
            pos['partial_50_banked']  = True
            pos['partial_banked_pnl'] = round(float(pos.get('partial_banked_pnl', 0.0)) + chunk_net_pnl, 4)
            pos['partial_banked_fee'] = round(float(pos.get('partial_banked_fee', 0.0)) + chunk_fee_usd, 4)
            # Phase 8 Fee-True Free-Roll SL (-0.25% guarantees net profit > 0 after all fees while keeping 0.73% retest cushion)
            structural_freeroll_sl = entry * (1.0 - sgn * 0.0025)
            pos['sl'] = max(sl, structural_freeroll_sl) if is_buy else min(sl, structural_freeroll_sl)
            sl = pos['sl']
            runner_tp = entry * (1.0 + sgn * 0.2500)
            pos['tp'] = max(tp, runner_tp) if is_buy else min(tp, runner_tp)
            tp = pos['tp']
            pos['breakeven_locked'] = True
            print(f"💰 [50% TIER-1 BANKED] {symbol} ({side}) @ {partial_fill_p:.6g} -> Banked +${chunk_net_pnl:.3f} net cash! 50% Structural Free-Roll Runner uncapped to +25%!")
            self._save_pnl_state()

        # Phase 7 Pyramid Tier 2: Bank 25% (half of remaining 50%) @ +1.05% (Maker Limit) -> 75% cash banked! Cushion final 25% Moonbag Runner @ Entry - 0.08% until +2.50% macro wave launches!
        if favorable_gain >= 0.0105 and pos.get('partial_50_banked') and not pos.get('partial_70_banked'):
            p2_fill_p      = entry * (1.0 + sgn * 0.0105)
            p2_qty         = pos['qty'] * 0.50
            p2_notional    = p2_qty * entry
            p2_raw_pnl     = p2_notional * 0.0105
            p2_fee_usd     = p2_notional * maker_exit_rt_fee
            p2_net_pnl     = p2_raw_pnl - p2_fee_usd
            self.capital         += p2_net_pnl
            self.session_pnl     += p2_net_pnl
            self.total_fees_paid += p2_fee_usd
            pos['qty']                = pos['qty'] - p2_qty
            pos['notional']           = round(pos['qty'] * entry, 2)
            pos['partial_70_banked']  = True
            pos['partial_banked_pnl'] = round(float(pos.get('partial_banked_pnl', 0.0)) + p2_net_pnl, 4)
            pos['partial_banked_fee'] = round(float(pos.get('partial_banked_fee', 0.0)) + p2_fee_usd, 4)
            # Phase 8 Moonbag Floor: Lock final 25% Moonbag SL at Entry + 0.25% once Tier-2 (+1.05%) is banked
            moon_floor = entry * (1.0 + sgn * 0.0025)
            pos['sl'] = max(sl, moon_floor) if is_buy else min(sl, moon_floor)
            sl = pos['sl']
            print(f"🚀 [25% TIER-2 BANKED] {symbol} ({side}) @ {p2_fill_p:.6g} -> Banked +${p2_net_pnl:.3f} net cash (75% total banked)! Final 25% Moonbag Runner uncapped to +25%!")
            self._save_pnl_state()

        # Stage 3 Moonbag Macro Wave Trail: activates once wave clears +2.20% (after 75% is banked), trailing by 2.20% to ride -10% to -28% multi-hour waterfalls!
        if trailing_enabled and pos.get('partial_70_banked') and favorable_gain >= 0.0220:
            pos['trailing_active'] = True

        if pos.get('trailing_active'):
            if pos.get('tight_trail'):
                eff_trail = 0.0016
                floor_p   = min_profit_floor
            elif pos.get('partial_70_banked'):
                eff_trail = 0.0240 if favorable_gain >= 0.0500 else 0.0140
                floor_p   = entry * (1.0 + sgn * 0.0060)
            else:
                eff_trail = max(trail_dist, 0.0035)
                floor_p   = min_profit_floor
            trailing_stop_price = max(floor_p, pos['peak_price'] * (1.0 - eff_trail)) if is_buy else min(floor_p, pos['peak_price'] * (1.0 + eff_trail))
            if (trailing_stop_price > sl) if is_buy else (trailing_stop_price < sl):
                pos['sl'] = trailing_stop_price
                sl = trailing_stop_price
            trail_hit = (eff_low <= trailing_stop_price) if is_buy else (eff_high >= trailing_stop_price)
            if trail_hit:
                if self.is_live:
                    self.close_live_position(symbol)
                raw_pnl = (pos['qty'] * entry) * (sgn * (trailing_stop_price - entry) / entry)
                self._close_sim_trade(symbol, pos, trailing_stop_price, "WIN", raw_pnl, "TRAILING_STOP", is_maker_exit=False)
                return

        # Resting Limit TAKE_PROFIT & Smart Timeout Checks
        result = None
        reason_label = None
        exit_p = current_price
        is_maker_exit = False

        tp_hit = (eff_high >= tp) if is_buy else (eff_low <= tp)
        if tp_hit:
            result = "WIN"
            reason_label = "TAKE_PROFIT"
            exit_p = tp
            is_maker_exit = True

        # Smart Timeout: ONLY applies to unbanked stagnant trades! Risk-free Free-Roll Runners (partial_50_banked) are allowed up to 6h to catch multi-hour waves!
        age_sec = time.time() - pos['time']
        if not result and not pos.get('partial_50_banked') and age_sec > 1800:
            if pnl_pct_signed > (taker_rt_fee + 0.0015) and age_sec <= 3600:
                if not pos.get('tight_trail'):
                    pos['trailing_active'] = True
                    pos['breakeven_locked'] = True
                    pos['tight_trail'] = True
            elif -0.0015 <= pnl_pct_signed <= (taker_rt_fee + 0.0015) and age_sec <= 3600:
                if not pos.get('flat_extended'):
                    pos['flat_extended'] = True
                    tight_sl = entry * (1.0 - sgn * 0.0022)
                    if (tight_sl > pos['sl']) if is_buy else (tight_sl < pos['sl']):
                        pos['sl'] = tight_sl
            else:
                raw_pnl = (pos['qty'] * entry) * pnl_pct_signed
                fee_usd = (pos['qty'] * entry) * taker_rt_fee
                result = "WIN" if (raw_pnl - fee_usd) > 0 else "LOSS"
                reason_label = "TIMEOUT_30M"
        elif not result and pos.get('partial_50_banked') and age_sec > 21600:
            raw_pnl = (pos['qty'] * entry) * pnl_pct_signed
            result = "WIN"
            reason_label = "RUNNER_6H_CLOSE"

        # Safeguard #1: Sync moved SL to Binance if live
        if self.is_live and not result and abs(pos['sl'] - orig_sl) / max(orig_sl, 1e-9) >= 0.0008:
            last_sync = pos.get('last_exchange_sl_sync', 0)
            if (time.time() - last_sync) >= 8.0:
                pos['last_exchange_sl_sync'] = time.time()
                self.update_live_tp_sl(symbol, side, new_tp=pos['tp'], new_sl=pos['sl'])

        if result:
            if self.is_live:
                self.close_live_position(symbol)
            raw_pnl = (pos['qty'] * entry) * (sgn * (exit_p - entry) / entry)
            self._close_sim_trade(symbol, pos, exit_p, result, raw_pnl, reason_label, is_maker_exit=is_maker_exit)
        else:
            self._save_active_positions()

    def _close_sim_trade(self, symbol, pos, exit_price, result, raw_pnl, reason_label, is_maker_exit=False):
        """Finalize closed trade, deduct Maker/Taker round-trip fee, update capital & AI learning."""
        entry = float(pos['entry_price'])
        side  = pos['side']
        notional = float(pos['qty']) * entry

        taker_rt_fee = self.config.get("round_trip_fee_pct", 0.08) / 100.0
        entry_fee_pct = 0.0002 if pos.get("entry_is_maker") else (taker_rt_fee * 0.5)
        exit_fee_pct  = 0.0002 if is_maker_exit else (taker_rt_fee * 0.5)
        fee_pct = entry_fee_pct + exit_fee_pct
        fee_usd = notional * fee_pct
        rem_net_pnl = raw_pnl - fee_usd

        self.capital         += rem_net_pnl
        self.session_pnl     += rem_net_pnl
        self.total_fees_paid += fee_usd

        # Include any 50% partial profit & fee already banked on this trade
        partial_net = float(pos.get("partial_banked_pnl", 0.0))
        partial_fee = float(pos.get("partial_banked_fee", fee_usd if pos.get("partial_50_banked") else 0.0))
        net_pnl     = rem_net_pnl + partial_net
        total_fee   = fee_usd + partial_fee
        total_raw   = net_pnl + total_fee

        # Honest WIN/LOSS classification after fees!
        result = "WIN" if net_pnl > 0 else "LOSS"

        if symbol not in self.symbol_stats:
            self.symbol_stats[symbol] = {"wins": 0, "losses": 0, "consecutive_losses": 0, "pnl": 0.0, "blacklisted_until": 0}
        stat = self.symbol_stats[symbol]
        stat["pnl"] += net_pnl

        is_major = symbol in MAJOR_TIER_COINS
        if result == "WIN":
            self.session_wins += 1
            stat["wins"] += 1
            stat["consecutive_losses"] = 0
            if pos.get("strategy") != "MANUAL":
                self.consec_losses_global = 0
                self._save_regime_state()
            if pos.get("partial_50_banked"):
                stat["blacklisted_until"] = time.time() + 2100
                print(f"🛡️ [POST-WIN COOLDOWN] {symbol} resting 35m after banking +50% partial trend win (prevents chasing exhausted leg).")
            else:
                stat["blacklisted_until"] = time.time() + 1080
                print(f"🛡️ [POST-SCRATCH COOLDOWN] {symbol} resting 18m after breakeven lock (prevents re-entering exhausted box edge).")
            self.dynamic_params["vol_spike"] = max(
                self.config.get("vol_spike_min", 2.15),
                self.dynamic_params["vol_spike"] * 0.98
            )
            if is_major:
                self.dynamic_params["major_vol_spike"] = max(2.20, self.dynamic_params["major_vol_spike"] * 0.985)
            print(f"🏆 [SIM WIN-{reason_label}] {symbol} @ {exit_price:.6g} "
                  f"(Entry: {entry:.6g}) Net: +${net_pnl:.3f} (Fee: -${fee_usd:.3f})")
        else:
            self.session_losses += 1
            stat["losses"] += 1
            stat["consecutive_losses"] += 1
            stat["last_loss_ts"] = time.time()
            stat["blacklisted_until"] = max(stat.get("blacklisted_until", 0), time.time() + 1800)
            if pos.get("strategy") != "MANUAL":
                self.consec_losses_global += 1
                brake_n = int(self.config.get("consec_loss_brake_count", 3))
                pause_h = float(self.config.get("consec_loss_pause_hours", 12))
                if brake_n > 0 and self.consec_losses_global >= brake_n:
                    self.global_pause_until = time.time() + pause_h * 3600.0
                    self.consec_losses_global = 0
                    print(f"🛑 [3-LOSS SAFETY BRAKE] {brake_n} consecutive losses -> Auto-pausing fresh entries for {pause_h:.0f}h!")
                self._save_regime_state()
            print(f"🛡️ [POST-LOSS COOLDOWN] {symbol} resting 30m so a fresh 30m box forms before re-evaluation.")
            self.dynamic_params["vol_spike"] = min(
                self.config.get("vol_spike_max", 5.0),
                self.dynamic_params["vol_spike"] * 1.06
            )
            if is_major:
                self.dynamic_params["major_vol_spike"] = min(3.50, self.dynamic_params["major_vol_spike"] * 1.05)
            print(f"🩸 [SIM LOSS-{reason_label}] {symbol} @ {exit_price:.6g} "
                  f"(Entry: {entry:.6g}) Net: -${abs(net_pnl):.3f} (Fee: -${fee_usd:.3f})")

        print(f"🧠 [AI LEARNING] Vol Threshold → {self.dynamic_params['vol_spike']:.2f}x (Major: {self.dynamic_params['major_vol_spike']:.2f}x)")
        print(f"💰 [SIM WALLET]  ${self.capital:.2f} | WR: {self._win_rate():.0f}%\n")

        self.sim_history.append({
            "symbol":    symbol,
            "side":      side,
            "entry":     round(entry, 6),
            "exit":      round(exit_price, 6),
            "result":    result,
            "reason":    reason_label + ("+70%BANK" if pos.get("partial_70_banked") else ("+40%BANK" if pos.get("partial_50_banked") else "")),
            "raw_pnl":   round(total_raw, 4),
            "fee":       round(total_fee, 4),
            "pnl":       round(net_pnl, 4),
            "strategy":  pos.get("strategy", "1M_ORDERFLOW"),
            "timestamp": datetime.now().isoformat()
        })
        self._save_pnl_state()

        if symbol in self.active_sim_positions:
            del self.active_sim_positions[symbol]
        self._save_active_positions()
