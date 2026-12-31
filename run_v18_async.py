import asyncio
import time
import os
import psutil
import traceback
from datetime import datetime
from dotenv import load_dotenv
import pandas as pd

from trading_bot_v18 import OrderFlowScalperV18, TOP_PERFORMING_COINS

print("🚀 SOVEREIGN V18: GOLDEN ERA + ORDER FLOW HYBRID ENGINE")
print(f"📅 Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print(f"🎯 Scanning {len(TOP_PERFORMING_COINS)} backtest-proven coins across Alpha & Major tiers")


def fetch_ohlcv_sync(bot, symbol):
    """Blocking OHLCV fetch (50 bars for SMA40 + 30m Range Box + ATR14) — run via asyncio.to_thread."""
    ohlcv = bot.market_exch.fetch_ohlcv(symbol, '1m', limit=50)
    df = pd.DataFrame(ohlcv, columns=['Timestamp', 'Open', 'High', 'Low', 'Close', 'Volume'])
    df['Timestamp'] = pd.to_datetime(df['Timestamp'], unit='ms')
    return df


async def scan_symbol(bot, symbol, latest_prices, sem):
    """Async wrapper: fetch data, manage open position, and analyze one symbol."""
    async with sem:
        try:
            df = await asyncio.wait_for(asyncio.to_thread(fetch_ohlcv_sync, bot, symbol), timeout=8.0)
            if df.empty:
                return None

            current_price = float(df['Close'].iloc[-1])
            latest_prices[symbol] = current_price

            # Phase 6: Check any resting Post-Only Maker limit order first (zero sim bias!)
            last_bar_open_ts = df['Timestamp'].iloc[-1].timestamp()
            if symbol in bot.pending_maker_orders:
                p_ord_ts = float(bot.pending_maker_orders[symbol].get("created_at", 0))
                p_bh = float(df['High'].iloc[-1]) if last_bar_open_ts >= p_ord_ts else None
                p_bl = float(df['Low'].iloc[-1]) if last_bar_open_ts >= p_ord_ts else None
                bot.process_pending_maker_order(symbol, current_price, bar_high=p_bh, bar_low=p_bl)

            # High-speed Conservative SL-First + Intra-Bar High/Low Wick Management
            bar_h, bar_l = None, None
            if symbol in bot.active_sim_positions:
                pos_open_ts = float(bot.active_sim_positions[symbol].get("time", 0))
                if last_bar_open_ts >= pos_open_ts:
                    bar_h = float(df['High'].iloc[-1])
                    bar_l = float(df['Low'].iloc[-1])
            bot.manage_sim_positions(symbol, current_price, bar_high=bar_h, bar_low=bar_l)

            # Skip heavy orderbook/trades API calls if max open positions are already full or Maker order pending
            max_pos = bot.config.get("max_open_positions", 3)
            if (len(bot.active_sim_positions) + len(bot.pending_maker_orders)) >= max_pos or symbol in bot.active_sim_positions or symbol in bot.pending_maker_orders:
                return {"symbol": symbol, "signal": "WAIT", "vol_mult": 0.0, "pos_in_box": 50.0}

            # Analyze for new Golden Era + Order Flow signal
            res = await asyncio.wait_for(asyncio.to_thread(bot.analyze_orderflow, df, symbol), timeout=8.0)
            return res
        except Exception:
            return None


async def main():
    load_dotenv()
    bot = OrderFlowScalperV18()

    try:
        equity = bot.capital
        print(f"💰 V18 WALLET: ${equity:.2f} | Initial: ${bot.initial_capital:.2f}")
        # Pre-load markets once on main thread so 19 async worker threads don't race load_markets()
        await asyncio.to_thread(bot.market_exch.load_markets)
        print(f"✅ [V18] Loaded {len(bot.market_exch.markets)} Binance Futures markets.")
        if bot.config.get("enable_dynamic_hot6", True):
            await asyncio.to_thread(bot.refresh_dynamic_hot_universe, True)
    except Exception as e:
        print(f"⚠️ [V18] Market preload note: {e}")

    bot.print_stats()

    cycle          = 0
    failure_streak = 0
    stats_interval = 100
    latest_prices  = {}
    last_cfg_mtime = os.path.getmtime(bot.config_file) if os.path.exists(bot.config_file) else 0

    while True:
        cycle += 1
        try:
            start_time = time.time()

            # Hot-reload v18_config.json ONLY when modified on disk so in-memory AI learning isn't wiped!
            if cycle % 10 == 0 and os.path.exists(bot.config_file):
                curr_mtime = os.path.getmtime(bot.config_file)
                if curr_mtime != last_cfg_mtime:
                    last_cfg_mtime = curr_mtime
                    bot.load_config()
                    bot.is_live = bool(bot.config.get("live_mode", False))
                    bot.dynamic_params["vol_spike"] = bot.config.get("vol_spike_multiplier", bot.dynamic_params["vol_spike"])
                    bot.dynamic_params["major_vol_spike"] = bot.config.get("major_vol_spike_multiplier", bot.dynamic_params["major_vol_spike"])
                    bot.dynamic_params["cvd_req"] = bot.config.get("extreme_cvd_threshold", bot.dynamic_params["cvd_req"])
                    bot.dynamic_params["obi_req"] = bot.config.get("obi_threshold", bot.dynamic_params["obi_req"])
                if bot.is_live and cycle % 50 == 0:
                    await asyncio.to_thread(bot.sync_live_wallet_balance)

            # Phase 10: Refresh Dynamic Hot-6 trending coins every 30 minutes
            if bot.config.get("enable_dynamic_hot6", True) and (time.time() - bot.last_hot_refresh_ts) >= 1800:
                try:
                    await asyncio.wait_for(asyncio.to_thread(bot.refresh_dynamic_hot_universe, False), timeout=25.0)
                except Exception as he:
                    print(f"⚠️ [PHASE 10 HOT-6 REFRESH] {he}")

            # Pre-scan BTC 5m/15m macro momentum so all 13 coins evaluate current BTC regime
            try:
                await asyncio.wait_for(asyncio.to_thread(bot.update_btc_macro), timeout=5.0)
            except Exception:
                pass

            # Process any manual UI / Telegram commands (Open Trade, Atomic Update TP/SL, Terminate Position)
            bot.process_dashboard_commands(latest_prices)

            if cycle % 10 == 0:
                mem = psutil.virtual_memory().percent
                cb_tag = " | 🚨 CIRCUIT BREAKER" if bot.circuit_breaker_tripped else ""
                brake_tag = f" | 🛑 3-LOSS BRAKE ({int((bot.global_pause_until - time.time())/60)}m)" if time.time() < bot.global_pause_until else ""
                hot_tag = (
                    f" | 🔥 CryptoHot: {','.join(s.split('/')[0] for s in bot.dynamic_hot_coins[:4])}"
                    if bot.dynamic_hot_coins
                    else " | 🛡️ CHOP SHIELD"
                )
                rs_coins = getattr(bot, "rs_momentum_coins", [])
                rs_tag = f" | ⚡ RS-6: {','.join(s.split('/')[0] for s in rs_coins[:6])}" if rs_coins else ""
                print(f"⚡ [V18 LOOP {cycle}] Mem: {mem:.0f}% | "
                      f"Positions: {len(bot.active_sim_positions)}/{bot.config.get('max_open_positions', 3)} | "
                      f"Wallet: ${bot.capital:.2f}{hot_tag}{rs_tag}{brake_tag}{cb_tag}")

            if cycle % stats_interval == 0:
                bot.print_stats()

            # Scan all coins concurrently with Eco Thermal semaphore (4) & timeout guard so CPU stays cool (<3% CPU)
            sem = asyncio.Semaphore(4)
            scan_list = list(dict.fromkeys(
                list(TOP_PERFORMING_COINS)
                + list(bot.dynamic_hot_coins)
                + list(getattr(bot, "rs_momentum_coins", []))
                + list(bot.active_sim_positions.keys())
                + list(bot.pending_maker_orders.keys())
            ))
            tasks = [scan_symbol(bot, sym, latest_prices, sem) for sym in scan_list]
            results = await asyncio.gather(*tasks, return_exceptions=True)

            # Persist live prices for zero-latency dashboard access
            try:
                with open("v18_live_prices.json", "w") as pf:
                    import json as _json
                    _json.dump(latest_prices, pf)
            except Exception:
                pass

            valid_res = [r for r in results if r and not isinstance(r, Exception)]
            if cycle % 10 == 0 and valid_res:
                top_vol = sorted(valid_res, key=lambda x: x.get("vol_mult", 0), reverse=True)[:3]
                radar_str = " | ".join([f"{r['symbol'].split('/')[0]}: {r.get('vol_mult',0):.1f}x (Box:{r.get('pos_in_box',50):.0f}%)" for r in top_vol])
                print(f"   📡 [RADAR TOP 3] {radar_str}")

            for res in results:
                if not res or isinstance(res, Exception):
                    continue
                if res.get('signal') in ['BUY', 'SELL']:
                    if (len(bot.active_sim_positions) + len(bot.pending_maker_orders)) >= bot.config.get("max_open_positions", 3):
                        break
                    sym = res.get('symbol')
                    if sym in bot.active_sim_positions or sym in bot.pending_maker_orders:
                        continue
                    print(f"\n🚨 [V18 GOLDEN STRIKE] {res['signal']} Signal on {sym}")
                    for r in res.get('reasons', []):
                        print(f"  → {r}")
                    await asyncio.to_thread(bot.execute_scalp, res)
                    await asyncio.sleep(0.5)

            elapsed    = time.time() - start_time
            sleep_time = max(2.0, 6.0 - elapsed)
            await asyncio.sleep(sleep_time)

            failure_streak = 0

        except asyncio.CancelledError:
            print("🛑 V18 Cancelled.")
            break
        except Exception as main_err:
            print(f"💥 [V18 MAIN CRASH] {main_err}")
            traceback.print_exc()
            failure_streak += 1
            if failure_streak > 5:
                print("🛑 FATAL: 5 consecutive crashes. Emergency shutdown.")
                bot.print_stats()
                break
            await asyncio.sleep(10)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n🛑 V18 User Terminated.")
