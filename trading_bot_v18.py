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
# TIERED ASSET ALLOCATION (Backtest-Pruned Golden Era Winners)
# Dropped chronic chop bleeders: PAXG, DOGE, BNB, SLP, XRP
# ─────────────────────────────────────────────────────────────
ALPHA_TIER_COINS = [
    "PUMP/USDT:USDT", "NOM/USDT:USDT", "GPS/USDT:USDT", "MORPHO/USDT:USDT",
    "ENSO/USDT:USDT", "KAIA/USDT:USDT", "SOMI/USDT:USDT", "INIT/USDT:USDT",
    "MEME/USDT:USDT", "SENT/USDT:USDT", "WCT/USDT:USDT",
]

MAJOR_TIER_COINS = [
    "SOL/USDT:USDT",  "SUI/USDT:USDT",  "AVAX/USDT:USDT", "LINK/USDT:USDT",
    "ETH/USDT:USDT",  "BTC/USDT:USDT",  "AXS/USDT:USDT",  "LPT/USDT:USDT",
]

TOP_PERFORMING_COINS = ALPHA_TIER_COINS + MAJOR_TIER_COINS

PNL_LOG_FILE      = "v18_pnl_log.json"
POSITIONS_FILE    = "v18_active_positions.json"
COMMANDS_FILE     = "v18_commands.json"
SESSION_FILE      = "v18_session_equity.json"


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
                        "reasons": ["👤 MANUAL COMMAND CONSOLE ENTRY"]
                    }
                    self.execute_scalp(sig_data)

    def _win_rate(self):
        total = self.session_wins + self.session_losses
        return (self.session_wins / total * 100) if total > 0 else 0.0

    def _init_symbol_stats(self):
        for t in self.sim_history:
            sym = t.get("symbol")
            if not sym:
                continue
            if sym not in self.symbol_stats:
                self.symbol_stats[sym] = {"wins": 0, "losses": 0, "consecutive_losses": 0, "pnl": 0.0, "blacklisted_until": 0}
            self.symbol_stats[sym]["pnl"] += float(t.get("pnl", 0.0))
            if t.get("result") == "WIN":
                self.symbol_stats[sym]["wins"] += 1
                self.symbol_stats[sym]["consecutive_losses"] = 0
            else:
                self.symbol_stats[sym]["losses"] += 1
                self.symbol_stats[sym]["consecutive_losses"] += 1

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

    @staticmethod
    def _calculate_atr(df, period=14):
        high_low = df['High'] - df['Low']
        high_close = (df['High'] - df['Close'].shift()).abs()
        low_close = (df['Low'] - df['Close'].shift()).abs()
        tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        return tr.rolling(period).mean()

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

        if self.is_blacklisted(symbol):
            return {"symbol": symbol, "signal": "WAIT", "reasons": ["Blacklisted by Sentinel"]}

        if symbol in self.active_sim_positions:
            return {"symbol": symbol, "signal": "WAIT", "reasons": ["Position already open"]}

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

        # 3. Tier & Time-of-Day Thresholds
        spike_req = self.dynamic_params["major_vol_spike"] if symbol in MAJOR_TIER_COINS else self.dynamic_params["vol_spike"]
        cvd_req   = self.dynamic_params["cvd_req"]
        obi_req   = self.dynamic_params["obi_req"]

        # Mid-Day London Chop Filter (08:00 - 15:59 local time had 40% WR in backtest -> require 1.15x higher conviction)
        curr_hour = datetime.now().hour
        if self.config.get("midday_chop_filter_enabled", True) and (8 <= curr_hour < 16):
            spike_req *= 1.15
            cvd_req   *= 1.12

        # If a confirmed 30m PDL/PDH liquidity sweep occurred, relax volume requirement (Golden Era V17 edge)
        effective_spike_req = spike_req * 0.75 if (bullish_pdl_sweep or bearish_pdh_sweep) else spike_req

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

        if spread_pct > 0.0006:
            return {
                "symbol": symbol, "signal": "WAIT",
                "vol_mult": round(vol_multiple, 2), "pos_in_box": round(pos_in_box * 100, 1),
                "reasons": [f"Spread too wide ({spread_pct*100:.3f}% > 0.06%)"]
            }

        reasons = [
            f"Vol: {vol_multiple:.1f}x (Req: {effective_spike_req:.2f}x) | CVD: {cvd:+.2f} | OBI: {obi:+.2f} | 30mBox: {pos_in_box*100:.0f}% | BTC5m: {self.btc_5m_change_pct:+.2f}%"
        ]

        # ── LONG EVALUATION (Golden Era Rules — Upgraded with Sweet-Spot Box & Strict BTC5m) ─────
        # 1. Fixed Whale Boolean Bug & require positive OBI >= +0.10!
        # 2. Sweet-Spot 30m Box: standard Longs only in 18% - 72% of box (no buying 77-88% exhaustion tops like ETH/AXS!).
        #    True Top-5 Ask Vacuum allows up to 80% max. Never buy > 80% of 30m box!
        # 3. Strict BTC 5m macro alignment: BTC5m must be >= -0.02% for Altcoin Longs (fixes WCT/AXS entries during -0.08% BTC dips).
        is_bull_trend = (current_price >= vwap) and (current_price >= sma20 * 0.999) and (sma20 >= sma40 * 0.998)
        btc_allows_long = (self.btc_5m_change_pct >= -0.03) if "BTC/" in symbol else (self.btc_5m_change_pct >= -0.02)
        not_bull_trap = (0.15 <= pos_in_box <= 0.72) or (
            0.72 < pos_in_box <= 0.80 and ob["ask_vacuum"] and (obi >= max(obi_req, 0.30)) and (cvd >= 0.38)
        )

        if (is_bull_trend or bullish_pdl_sweep) and (current_price >= vwap) and not_bull_trap and btc_allows_long:
            if cvd >= cvd_req and obi >= 0.10 and (obi >= 0.16 or flow["whale_buys"] > flow["whale_sells"] or bullish_pdl_sweep):
                fill_ask = ob.get("best_ask") if ob.get("best_ask", 0) > 0 else current_price
                tag = "30m PDL Sweep + OrderFlow" if bullish_pdl_sweep else ("30m Breakout + Vacuum/Flow" if pos_in_box > 0.72 else "Golden Era MTF Trend + OBI/CVD")
                reasons.append(f"🔥 LONG [{tag}]: AskFill={fill_ask:.5g} | VWAP={vwap:.5g} | ATR={atr:.5g}")
                return {
                    "symbol": symbol, "signal": "BUY", "reasons": reasons,
                    "price": fill_ask, "atr": atr, "obi": obi, "cvd": cvd,
                    "vol_mult": round(vol_multiple, 2)
                }

        # ── SHORT EVALUATION (Golden Era Rules — Upgraded with Sweet-Spot Box & Strict BTC5m) ────
        # 1. Sweet-Spot 30m Box: standard Shorts only in 28% - 85% of box (no shorting 24% bottom like MORPHO!).
        #    True Top-5 Bid Vacuum allows down to 20% min. Never short < 20% of 30m box!
        # 2. Strict BTC 5m macro alignment: BTC5m must be <= +0.02% for Altcoin Shorts.
        is_bear_trend = (current_price <= vwap * 0.9995) and (current_price <= sma20) and (sma20 <= sma40 * 1.002)
        btc_allows_short = (self.btc_5m_change_pct <= 0.03) if "BTC/" in symbol else (self.btc_5m_change_pct <= 0.02)
        not_bear_trap = (0.28 <= pos_in_box <= 0.85) or (
            0.20 <= pos_in_box < 0.28 and ob["bid_vacuum"] and (obi <= -max(obi_req, 0.30)) and (cvd <= -0.38)
        )
        short_cvd_req = max(cvd_req * 1.25, 0.25)

        if (is_bear_trend or bearish_pdh_sweep) and (current_price <= vwap) and not_bear_trap and btc_allows_short:
            if cvd <= -short_cvd_req and obi <= -0.12 and (obi <= -0.18 or flow["whale_sells"] > flow["whale_buys"] or bearish_pdh_sweep):
                fill_bid = ob.get("best_bid") if ob.get("best_bid", 0) > 0 else current_price
                tag = "30m PDH Fakeout Sweep + OrderFlow" if bearish_pdh_sweep else ("30m Breakdown + Vacuum/Flow" if pos_in_box < 0.28 else "Golden Era Bear Trend + OBI/CVD")
                reasons.append(f"🩸 SHORT [{tag}]: BidFill={fill_bid:.5g} | VWAP={vwap:.5g} | ATR={atr:.5g}")
                return {
                    "symbol": symbol, "signal": "SELL", "reasons": reasons,
                    "price": fill_bid, "atr": atr, "obi": obi, "cvd": cvd,
                    "vol_mult": round(vol_multiple, 2)
                }

        return {
            "symbol": symbol, "signal": "WAIT", "reasons": reasons,
            "vol_mult": round(vol_multiple, 2), "cvd": round(cvd, 2), "obi": round(obi, 2),
            "pos_in_box": round(pos_in_box * 100, 1)
        }

    # ── Trade Execution (Sim & Live Binance) ──────────────────
    def execute_scalp(self, signal_data):
        """V18 Execution with Dynamic ATR Stops, Tiered Sizing, and Live/Sim support."""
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

        # Forensic Guard #1: Directional Correlation Cap & 120s Entry Stagger
        # Never allow 3 simultaneous positions in the same direction (e.g. 3 Longs wiped together at 14:47:15 on a 1m BTC dip).
        same_dir_count = sum(1 for p in self.active_sim_positions.values() if p.get("side") == side)
        if same_dir_count >= 2:
            print(f"🛡️ [CORRELATION CAP] Blocked {side} on {symbol}: already holding {same_dir_count} open {side} positions (max 2 per direction).")
            return
        # Require at least 120 seconds between opening new positions so 1 market spike never fills multiple slots at the same top
        if self.active_sim_positions and not signal_data.get("custom_tp"):
            newest_open_age = min(time.time() - float(p.get("time", 0)) for p in self.active_sim_positions.values())
            if newest_open_age < 120:
                print(f"⏱️ [STAGGER GUARD] Skipping {symbol}: last position opened {int(newest_open_age)}s ago (< 120s stagger cooldown).")
                return

        if not self._is_funding_rate_safe(symbol, side):
            return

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

        risk_pct = (self.config.get("major_tier_risk_pct", 4.0) if symbol in MAJOR_TIER_COINS
                    else self.config.get("risk_per_trade_pct", 10.0)) / 100.0
        leverage = self.config.get("leverage", 5)
        # Volatility-Normalized Sizing: if ATR widens SL beyond base 0.45%, scale notional down so max $ loss never exceeds ~$0.25!
        vol_scale = min(1.0, min_sl_pct / max(sl_pct, 1e-6))
        notional  = self.capital * risk_pct * leverage * vol_scale
        qty       = notional / price

        if self.is_live:
            live_res = self.execute_live_order(symbol, side, notional, price, tp_idx, sl_idx, leverage)
            if live_res.get("status") != "SUCCESS":
                return
            price  = float(live_res.get("entry_price", price))
            qty    = float(live_res.get("qty", qty))
            tp_idx = float(live_res.get("tp", tp_idx))
            sl_idx = float(live_res.get("sl", sl_idx))
            notional = qty * price

        self.active_sim_positions[symbol] = {
            "side":            side,
            "entry_price":     price,
            "current_price":   price,
            "qty":             qty,
            "notional":        round(notional, 2),
            "leverage":        leverage,
            "tp":              tp_idx,
            "sl":              sl_idx,
            "peak_price":      price,
            "trailing_active": False,
            "breakeven_locked": False,
            "unrealized_pnl":  0.0,
            "time":            time.time(),
            "opened_at":       datetime.now().isoformat(),
            "is_live":         bool(self.is_live)
        }
        self._save_active_positions()
        tier = "ALPHA" if symbol in ALPHA_TIER_COINS else "MAJOR"
        mode_lbl = "LIVE" if self.is_live else "SIM"
        print(f"🟢 [{mode_lbl} ENTRY-{tier}] {side} {symbol} @ {price:.6g} "
              f"| TP: {tp_idx:.6g} (+{tp_pct*100:.2f}%) | SL: {sl_idx:.6g} (-{sl_pct*100:.2f}%) | Notional: ${notional:.2f}")

    # ── Live Binance Futures Order Execution & Management ─────
    def execute_live_order(self, symbol, side, notional_usd, price, tp, sl, leverage=5):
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

            order = self.exchange.create_order(
                symbol=symbol, type='MARKET',
                side='buy' if side == "BUY" else 'sell', amount=qty
            )
            fill_price = float(order.get("average") or order.get("price") or price)
            close_side = 'sell' if side == "BUY" else 'buy'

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
                self.exchange.create_order(
                    symbol, 'TAKE_PROFIT_MARKET', close_side, qty,
                    params={'stopPrice': tp_price, 'reduceOnly': True, 'workingType': 'MARK_PRICE'}
                )
            except Exception as tp_err:
                print(f"⚠️ [LIVE TP NOTE] {symbol} TP order warning (SL is active & local engine will manage TP): {tp_err}")

            print(f"🚀 [LIVE EXECUTED] {side} {qty} {symbol} @ {fill_price:.6g} | TP: {tp_price} | SL: {sl_price}")
            return {
                "status": "SUCCESS",
                "id": order.get("id"),
                "entry_price": fill_price,
                "qty": qty,
                "tp": tp_price,
                "sl": sl_price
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
                if o['type'] in ['STOP_MARKET', 'TAKE_PROFIT_MARKET', 'STOP', 'TAKE_PROFIT']:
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
                self.exchange.create_order(symbol, 'STOP_MARKET', close_side, qty, params={'stopPrice': sl_p, 'reduceOnly': True})
            if new_tp and new_tp > 0:
                tp_p = float(self.exchange.price_to_precision(symbol, new_tp))
                self.exchange.create_order(symbol, 'TAKE_PROFIT_MARKET', close_side, qty, params={'stopPrice': tp_p, 'reduceOnly': True})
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

    # ── Sim Position Manager (Breakeven Lock + Trailing Profit Extension) ──
    def manage_sim_positions(self, symbol, current_price):
        if symbol not in self.active_sim_positions:
            return

        pos   = self.active_sim_positions[symbol]
        side  = pos['side']
        entry = float(pos['entry_price'])
        tp    = float(pos['tp'])
        sl    = float(pos['sl'])
        orig_sl = sl

        pos['current_price'] = current_price
        pnl_pct_signed = ((current_price - entry) / entry) if side == "BUY" else ((entry - current_price) / entry)
        pos['unrealized_pnl'] = round((pos['qty'] * entry) * pnl_pct_signed, 4)

        trailing_enabled = self.config.get("trailing_stop_enabled", True)
        trig_pct   = self.config.get("trailing_trigger_pct", 0.5) / 100.0
        trail_dist = self.config.get("trailing_distance_pct", 0.25) / 100.0
        be_trig    = self.config.get("breakeven_trigger_pct", 0.4) / 100.0
        fee_pct    = self.config.get("round_trip_fee_pct", 0.08) / 100.0

        if side == "BUY":
            pos['peak_price'] = max(pos.get('peak_price', entry), current_price)
            unrealized_gain = (current_price - entry) / entry
            fee_shield_floor = entry * (1 + fee_pct + 0.0003)  # Stage 1 (+0.18% gain): lock Entry + 0.11% (covers 0.08% fee + 0.03% net)
            min_profit_floor = entry * (1 + fee_pct + 0.0010)  # Stage 2 (+0.30% gain): lock Entry + 0.18% (+0.10% net profit)

            # Stage 1 Early Fee-Shield Lock at +0.18%
            if unrealized_gain >= 0.0018 and not pos.get('fee_shield_locked'):
                if fee_shield_floor > sl:
                    pos['sl'] = fee_shield_floor
                    sl = fee_shield_floor
                    pos['fee_shield_locked'] = True
                    pos['breakeven_locked'] = True

            # Stage 2 Golden Era Breakeven Lock (+0.30%)
            if unrealized_gain >= be_trig and not pos.get('stage2_be_locked'):
                if min_profit_floor > sl:
                    pos['sl'] = min_profit_floor
                    sl = min_profit_floor
                    pos['stage2_be_locked'] = True
                    pos['breakeven_locked'] = True

            # 2. Earlier Trailing Stop Activation (+0.32% with 0.12% tight trail to capture +0.20% to +0.35% scalps in cash!)
            if trailing_enabled and unrealized_gain >= trig_pct:
                pos['trailing_active'] = True

            if pos.get('trailing_active'):
                eff_trail = 0.0012 if pos.get('tight_trail') else trail_dist
                trailing_stop_price = max(min_profit_floor, pos['peak_price'] * (1 - eff_trail))
                if trailing_stop_price > sl:
                    pos['sl'] = trailing_stop_price
                    sl = trailing_stop_price
                if current_price <= trailing_stop_price:
                    if self.is_live:
                        self.close_live_position(symbol)
                    raw_pnl = (pos['qty'] * entry) * ((current_price - entry) / entry)
                    self._close_sim_trade(symbol, pos, current_price, "WIN", raw_pnl, "TRAILING_STOP")
                    return
        else:
            pos['peak_price'] = min(pos.get('peak_price', entry), current_price)
            unrealized_gain = (entry - current_price) / entry
            fee_shield_floor = entry * (1 - fee_pct - 0.0003)  # Stage 1 (+0.18% gain): lock Entry - 0.11% (covers 0.08% fee + 0.03% net)
            min_profit_floor = entry * (1 - fee_pct - 0.0010)  # Stage 2 (+0.30% gain): lock Entry - 0.18% (+0.10% net profit)

            if unrealized_gain >= 0.0018 and not pos.get('fee_shield_locked'):
                if fee_shield_floor < sl:
                    pos['sl'] = fee_shield_floor
                    sl = fee_shield_floor
                    pos['fee_shield_locked'] = True
                    pos['breakeven_locked'] = True

            if unrealized_gain >= be_trig and not pos.get('stage2_be_locked'):
                if min_profit_floor < sl:
                    pos['sl'] = min_profit_floor
                    sl = min_profit_floor
                    pos['stage2_be_locked'] = True
                    pos['breakeven_locked'] = True

            if trailing_enabled and unrealized_gain >= trig_pct:
                pos['trailing_active'] = True

            if pos.get('trailing_active'):
                eff_trail = 0.0012 if pos.get('tight_trail') else trail_dist
                trailing_stop_price = min(min_profit_floor, pos['peak_price'] * (1 + eff_trail))
                if trailing_stop_price < sl:
                    pos['sl'] = trailing_stop_price
                    sl = trailing_stop_price
                if current_price >= trailing_stop_price:
                    if self.is_live:
                        self.close_live_position(symbol)
                    raw_pnl = (pos['qty'] * entry) * ((entry - current_price) / entry)
                    self._close_sim_trade(symbol, pos, current_price, "WIN", raw_pnl, "TRAILING_STOP")
                    return

        # Standard TP / SL Checks
        result = None
        reason_label = None
        if side == "BUY":
            if current_price >= tp:
                result = "WIN"
                reason_label = "TAKE_PROFIT"
            elif current_price <= sl:
                result = "WIN" if pos.get("breakeven_locked") and current_price > entry else "LOSS"
                reason_label = "BREAKEVEN_LOCK" if result == "WIN" else "STOP_LOSS"
        else:
            if current_price <= tp:
                result = "WIN"
                reason_label = "TAKE_PROFIT"
            elif current_price >= sl:
                result = "WIN" if pos.get("breakeven_locked") and current_price < entry else "LOSS"
                reason_label = "BREAKEVEN_LOCK" if result == "WIN" else "STOP_LOSS"

        # Smart Timeout:
        # 1. At 30 mins (1800s), if trade is in strong profit (> fee + 0.15%), activate tight 0.15% trail up to 60m.
        # 2. If trade is hovering in the flat fee-scratch zone (-0.15% <= pnl <= +0.23%) at 30 mins, DO NOT market-dump and lock a guaranteed 0.08% fee loss!
        #    Instead, tighten SL to -0.22% and extend timeout to 60 mins (3600s) so it has room to reach Breakeven Lock or TP.
        age_sec = time.time() - pos['time']
        if not result and age_sec > 1800:
            if pnl_pct_signed > (fee_pct + 0.0015) and age_sec <= 3600:
                if not pos.get('tight_trail'):
                    pos['trailing_active'] = True
                    pos['breakeven_locked'] = True
                    pos['tight_trail'] = True
            elif -0.0015 <= pnl_pct_signed <= (fee_pct + 0.0015) and age_sec <= 3600:
                if not pos.get('flat_extended'):
                    pos['flat_extended'] = True
                    if side == "BUY":
                        tight_sl = entry * (1 - 0.0022)
                        if tight_sl > pos['sl']:
                            pos['sl'] = tight_sl
                    else:
                        tight_sl = entry * (1 + 0.0022)
                        if tight_sl < pos['sl']:
                            pos['sl'] = tight_sl
            else:
                raw_pnl = (pos['qty'] * entry) * pnl_pct_signed
                fee_usd = (pos['qty'] * entry) * fee_pct
                result = "WIN" if (raw_pnl - fee_usd) > 0 else "LOSS"
                reason_label = "TIMEOUT_30M"

        # Safeguard #1: If in live_mode and our Breakeven Lock, Trailing Stop, or 30m Flat-Tightening moved the SL significantly (> 0.08%), push updated SL to Binance!
        if self.is_live and not result and abs(pos['sl'] - orig_sl) / max(orig_sl, 1e-9) >= 0.0008:
            last_sync = pos.get('last_exchange_sl_sync', 0)
            if (time.time() - last_sync) >= 8.0:
                pos['last_exchange_sl_sync'] = time.time()
                self.update_live_tp_sl(symbol, side, new_tp=pos['tp'], new_sl=pos['sl'])

        if result:
            if self.is_live:
                self.close_live_position(symbol)
            raw_pnl = (pos['qty'] * entry) * pnl_pct_signed
            self._close_sim_trade(symbol, pos, current_price, result, raw_pnl, reason_label)
        else:
            self._save_active_positions()

    def _close_sim_trade(self, symbol, pos, exit_price, result, raw_pnl, reason_label):
        """Finalize closed trade, deduct real 0.08% Binance fee, update capital & AI learning."""
        entry = float(pos['entry_price'])
        side  = pos['side']
        notional = float(pos['qty']) * entry

        # Deduct realistic Binance Futures round-trip fee (0.08% of notional)
        fee_pct = self.config.get("round_trip_fee_pct", 0.08) / 100.0
        fee_usd = notional * fee_pct
        net_pnl = raw_pnl - fee_usd

        # Honest WIN/LOSS classification after fees!
        result = "WIN" if net_pnl > 0 else "LOSS"

        self.capital         += net_pnl
        self.session_pnl     += net_pnl
        self.total_fees_paid += fee_usd

        if symbol not in self.symbol_stats:
            self.symbol_stats[symbol] = {"wins": 0, "losses": 0, "consecutive_losses": 0, "pnl": 0.0, "blacklisted_until": 0}
        stat = self.symbol_stats[symbol]
        stat["pnl"] += net_pnl

        if result == "WIN":
            self.session_wins += 1
            stat["wins"] += 1
            stat["consecutive_losses"] = 0
            self.dynamic_params["vol_spike"] = max(
                self.config.get("vol_spike_min", 1.8),
                self.dynamic_params["vol_spike"] * 0.98
            )
            print(f"🏆 [SIM WIN-{reason_label}] {symbol} @ {exit_price:.6g} "
                  f"(Entry: {entry:.6g}) Net: +${net_pnl:.3f} (Fee: -${fee_usd:.3f})")
        else:
            self.session_losses += 1
            stat["losses"] += 1
            stat["consecutive_losses"] += 1
            stat["last_loss_ts"] = time.time()
            self.dynamic_params["vol_spike"] = min(
                self.config.get("vol_spike_max", 5.0),
                self.dynamic_params["vol_spike"] * 1.06
            )
            print(f"🩸 [SIM LOSS-{reason_label}] {symbol} @ {exit_price:.6g} "
                  f"(Entry: {entry:.6g}) Net: -${abs(net_pnl):.3f} (Fee: -${fee_usd:.3f})")

        print(f"🧠 [AI LEARNING] Vol Threshold → {self.dynamic_params['vol_spike']:.2f}x")
        print(f"💰 [SIM WALLET]  ${self.capital:.2f} | WR: {self._win_rate():.0f}%\n")

        self.sim_history.append({
            "symbol":    symbol,
            "side":      side,
            "entry":     round(entry, 6),
            "exit":      round(exit_price, 6),
            "result":    result,
            "reason":    reason_label,
            "raw_pnl":   round(raw_pnl, 4),
            "fee":       round(fee_usd, 4),
            "pnl":       round(net_pnl, 4),
            "timestamp": datetime.now().isoformat()
        })
        self._save_pnl_state()

        if symbol in self.active_sim_positions:
            del self.active_sim_positions[symbol]
        self._save_active_positions()
