import os
import sys
import json
import time
import httpx
import asyncio
import subprocess
from datetime import datetime
from dotenv import load_dotenv

WORKSPACE       = os.getenv("V18_WORKSPACE", os.path.dirname(os.path.abspath(__file__)))
PNL_FILE        = os.path.join(WORKSPACE, "v18_pnl_log.json")
POSITIONS_FILE  = os.path.join(WORKSPACE, "v18_active_positions.json")
COMMANDS_FILE   = os.path.join(WORKSPACE, "v18_commands.json")
CONFIG_FILE     = os.path.join(WORKSPACE, "v18_config.json")
MILESTONE_FILE  = os.path.join(WORKSPACE, "v18_milestone_state.json")
LOG_FILE        = os.path.join(WORKSPACE, "v18_fresh.log")
GUARDIAN_LOG    = os.path.join(WORKSPACE, "v18_guardian.log")

PHASE5_START_TS  = "2026-12-06T23:52:56"
PHASE52_PATCH_TS = "2026-12-07T23:55:00"
PHASE82_START_TS = "2026-12-27T18:49:09"
PHASE10_START_TS = "2026-12-29T16:25:00"
PHASE11_START_TS = "2026-12-31T15:31:30"

load_dotenv(os.path.join(WORKSPACE, ".env"))

TELEGRAM_TOKEN   = os.getenv("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")
GEMINI_API_KEY   = os.getenv("GEMINI_API_KEY")


def log_guardian(msg: str):
    import sys
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] 🛡️ [V18 GUARDIAN] {msg}"
    print(line, flush=True)
    if sys.stdout.isatty():
        try:
            with open(GUARDIAN_LOG, "a") as f:
                f.write(line + "\n")
        except Exception:
            pass


def load_json_safe(path, default):
    if os.path.exists(path):
        try:
            with open(path, "r") as f:
                return json.load(f)
        except Exception:
            pass
    return default


def push_bot_command(cmd_dict):
    cmds = load_json_safe(COMMANDS_FILE, [])
    if not isinstance(cmds, list):
        cmds = []
    cmds.append(cmd_dict)
    with open(COMMANDS_FILE, "w") as f:
        json.dump(cmds, f, indent=2)


class SovereignAutonomousGuardianV18:
    """
    24/7 Local Autonomous Daemon (Zero Antigravity Quota Required!):
    1. Polls Telegram for remote user commands (/status, /positions, /close, /buy, /sell, /risk, /tune, /help)
       and sends instant trade open/close alerts + 30-min reports directly to the user's phone.
    2. Runs a 30-minute Autonomous Self-Healing & Parameter Optimizer (using statistical math + GEMINI_API_KEY).
    3. Monitors run_v18_async.py and dashboard_v18.py every 60s and auto-restarts them if they crash or stall.
    """
    def __init__(self):
        self.tg_active = bool(TELEGRAM_TOKEN and TELEGRAM_CHAT_ID)
        self.last_update_id = 0
        init_trades = load_json_safe(PNL_FILE, {}).get("trades", [])
        self.last_known_trade_ts = str(init_trades[-1].get("timestamp", "")) if init_trades else ""
        self.known_open_symbols = set(load_json_safe(POSITIONS_FILE, {}).keys())
        self.last_30m_audit_ts = time.time()

    async def send_telegram(self, text: str):
        if not self.tg_active:
            return False
        url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
        payload = {"chat_id": TELEGRAM_CHAT_ID, "text": text, "parse_mode": "Markdown"}
        try:
            async with httpx.AsyncClient(verify=False, timeout=10.0) as client:
                r = await client.post(url, json=payload)
                return r.status_code == 200
        except Exception as e:
            log_guardian(f"Telegram send error: {e}")
            return False

    def is_engine_running(self) -> bool:
        if not os.path.exists(LOG_FILE):
            return False
        return (time.time() - os.path.getmtime(LOG_FILE)) <= 120

    def is_dashboard_running(self) -> bool:
        import socket
        try:
            with socket.create_connection(("127.0.0.1", 8506), timeout=2.0):
                return True
        except Exception:
            return False

    def is_engine_stalled(self) -> bool:
        if not os.path.exists(LOG_FILE):
            return False
        return (time.time() - os.path.getmtime(LOG_FILE)) > 120

    async def check_and_heal_processes(self):
        engine_ok = self.is_engine_running() and not self.is_engine_stalled()
        dash_ok   = self.is_dashboard_running()
        is_macos  = (sys.platform == "darwin")
        py_bin    = os.path.join(WORKSPACE, "venv", "bin", "python3")
        if not os.path.exists(py_bin):
            py_bin = sys.executable

        if not engine_ok:
            log_guardian("Engine offline or stalled! Auto-restarting run_v18_async.py...")
            restarted_via_systemd = False
            if not is_macos and os.getenv("V18_USE_SYSTEMD", "0") == "1":
                rc = os.system("systemctl is-enabled --quiet sovereign-v18.service 2>/dev/null && sudo -n systemctl restart sovereign-v18.service 2>/dev/null")
                restarted_via_systemd = (rc == 0)

            if not restarted_via_systemd:
                os.system("pkill -9 -f run_v18_async.py 2>/dev/null")
                time.sleep(1)
                if is_macos:
                    cmd = (
                        f"cd {WORKSPACE} && PYTHONUNBUFFERED=1 nohup "
                        f"/usr/bin/caffeinate -is /usr/sbin/taskpolicy -b "
                        f"{py_bin} -u {WORKSPACE}/run_v18_async.py >> {LOG_FILE} 2>&1 &"
                    )
                else:
                    cmd = (
                        f"cd {WORKSPACE} && PYTHONUNBUFFERED=1 nohup "
                        f"{py_bin} -u {WORKSPACE}/run_v18_async.py >> {LOG_FILE} 2>&1 &"
                    )
                os.system(cmd)
            await self.send_telegram("🛡️ *V18 GUARDIAN AUTO-HEAL*\nEngine process was restarted automatically.")

        streamlit_bin = os.path.join(WORKSPACE, "venv", "bin", "streamlit")
        if not dash_ok and os.getenv("V18_DISABLE_STREAMLIT", "0") != "1" and os.path.exists(streamlit_bin):
            log_guardian("Dashboard offline! Auto-restarting dashboard_v18.py on port 8506...")
            os.system("pkill -9 -f dashboard_v18.py 2>/dev/null")
            time.sleep(1)
            os.system(f"cd {WORKSPACE} && PYTHONUNBUFFERED=1 nohup {streamlit_bin} run {WORKSPACE}/dashboard_v18.py --server.port 8506 --server.address 0.0.0.0 --server.headless true >> {WORKSPACE}/dashboard_v18.log 2>&1 &")

        # Low-battery iPhone warning if unplugged and battery < 20%
        try:
            import psutil
            batt = psutil.sensors_battery()
            if batt and not batt.power_plugged and batt.percent <= 20:
                if (time.time() - getattr(self, "last_batt_warn", 0)) > 900:
                    self.last_batt_warn = time.time()
                    await self.send_telegram(f"🪫 *MAC BATTERY LOW ({batt.percent:.0f}%)*\nYour MacBook is unplugged and running with the lid closed. Please connect the power cord so the bot doesn't shut down!")
        except Exception:
            pass

    async def check_trade_events(self):
        """Send instant Telegram notifications whenever a trade opens or closes."""
        pos_map = load_json_safe(POSITIONS_FILE, {})
        curr_open = set(pos_map.keys())

        # Newly opened positions
        for sym in (curr_open - self.known_open_symbols):
            p = pos_map[sym]
            msg = (
                f"🟢 *V18 TRADE OPENED (SIM)*\n"
                f"━━━━━━━━━━━━━━━\n"
                f"• *Symbol:* `{sym}`\n"
                f"• *Side:* *{p.get('side')}*\n"
                f"• *Entry:* `${p.get('entry_price', 0):,.6g}`\n"
                f"• *TP Limit:* `${p.get('tp', 0):,.6g}`\n"
                f"• *SL Limit:* `${p.get('sl', 0):,.6g}`\n"
                f"• *Notional:* `${p.get('notional', 0):.2f}`"
            )
            await self.send_telegram(msg)
        self.known_open_symbols = curr_open

        # Newly closed trades (tracked by timestamp so 300-trade sliding window never masks new closes!)
        pnl_data = load_json_safe(PNL_FILE, {})
        trades   = pnl_data.get("trades", [])
        new_trades = [t for t in trades if str(t.get("timestamp", "")) > self.last_known_trade_ts]
        if new_trades:
            for t in new_trades:
                icon = "🏆" if t.get("result") == "WIN" else "🩸"
                msg = (
                    f"{icon} *V18 TRADE CLOSED: {t.get('result')}*\n"
                    f"━━━━━━━━━━━━━━━\n"
                    f"• *Symbol:* `{t.get('symbol')}` ({t.get('side')})\n"
                    f"• *Reason:* `{t.get('reason', t.get('result'))}`\n"
                    f"• *Entry → Exit:* `${t.get('entry'):,.6g}` → `${t.get('exit'):,.6g}`\n"
                    f"• *Net PnL (After Fee):* `${t.get('pnl', 0):+.4f}`\n"
                    f"• *Wallet:* `${pnl_data.get('capital', 100):.2f}` (WR: `{pnl_data.get('win_rate', 0):.1f}%`)"
                )
                await self.send_telegram(msg)
            self.last_known_trade_ts = str(new_trades[-1].get("timestamp", self.last_known_trade_ts))

        # Automatic 20-Trade Phase 5+ Baseline Milestone Scorecard (Zero Antigravity Tokens!)
        p5_trades = [t for t in trades if str(t.get("timestamp", "")) >= PHASE5_START_TS]
        ms_state = load_json_safe(MILESTONE_FILE, {})
        if len(p5_trades) >= 20 and not ms_state.get("phase5_20_trades_notified"):
            w_all = sum(1 for t in p5_trades if float(t.get("pnl", 0)) > 0)
            l_all = len(p5_trades) - w_all
            wr_all = (w_all / len(p5_trades)) * 100.0
            net_all = sum(float(t.get("pnl", 0)) for t in p5_trades)
            raw_all = sum(float(t.get("raw_pnl", 0)) for t in p5_trades)
            fee_all = sum(float(t.get("fee", 0)) for t in p5_trades)

            p52_trades = [t for t in p5_trades if str(t.get("timestamp", "")) >= PHASE52_PATCH_TS]
            w_52 = sum(1 for t in p52_trades if float(t.get("pnl", 0)) > 0)
            l_52 = len(p52_trades) - w_52
            net_52 = sum(float(t.get("pnl", 0)) for t in p52_trades)
            cap = float(pnl_data.get("capital", 100.0))

            ms_msg = (
                f"🏁 *V18 20-TRADE BASELINE COMPLETE!*\n"
                f"━━━━━━━━━━━━━━━\n"
                f"• *20-Trade Record:* `{w_all}W / {l_all}L` (`{wr_all:.1f}% WR`)\n"
                f"• *Phase 5.2 (Post-Patch):* `{w_52}W / {l_52}L` (`${net_52:+.4f}` net)\n"
                f"• *Gross Profit:* `${raw_all:+.4f}` | *Fees:* `${fee_all:.4f}`\n"
                f"• *Total Net PnL:* `${net_all:+.4f}`\n"
                f"• *Wallet Balance:* `${cap:.2f}`\n"
                f"━━━━━━━━━━━━━━━\n"
                f"Reply `/status` here or ask Antigravity in chat whenever you're ready for the next phase!"
            )
            sent_ok = await self.send_telegram(ms_msg)
            ms_state["phase5_20_trades_notified"] = True
            ms_state["completed_at"] = datetime.now().isoformat()
            ms_state["trade_count"] = len(p5_trades)
            ms_state["record"] = f"{w_all}W/{l_all}L ({wr_all:.1f}%)"
            ms_state["phase52_record"] = f"{w_52}W/{l_52}L (${net_52:+.4f})"
            ms_state["net_pnl"] = round(net_all, 4)
            ms_state["wallet"] = round(cap, 4)
            ms_state["telegram_sent"] = bool(sent_ok)
            with open(MILESTONE_FILE, "w") as f:
                json.dump(ms_state, f, indent=2)
            log_guardian(f"20-Trade Milestone Reached! {w_all}W/{l_all}L ({wr_all:.1f}% WR), Net ${net_all:+.4f}, Wallet ${cap:.2f}")

        # Phase 8 Graduation Scorecard: counts ONLY 15m engine trades (manual / legacy 1m trades excluded)
        p8_trades = [t for t in trades if t.get("strategy") == "15M_PULLBACK"]
        ms_state = load_json_safe(MILESTONE_FILE, {})
        if len(p8_trades) >= 20 and not ms_state.get("phase8_20_trades_notified"):
            pnls = [float(t.get("pnl", 0)) for t in p8_trades]
            gp = sum(x for x in pnls if x > 0)
            gl = abs(sum(x for x in pnls if x <= 0))
            pf = (gp / gl) if gl > 1e-9 else 99.9
            w8 = sum(1 for x in pnls if x > 0)
            net8 = sum(pnls)
            cap = float(pnl_data.get("capital", 100.0))
            verdict = "✅ PASSES graduation gate (PF >= 1.35)" if pf >= 1.35 and net8 > 0 else "⏳ Below gate (need PF >= 1.35 & net > 0) — keep SIM running"
            ms_msg = (
                f"🏁 *PHASE 8 — 20 LIVE SIM TRADES COMPLETE*\n"
                f"━━━━━━━━━━━━━━━\n"
                f"• *Record:* `{w8}W / {len(p8_trades) - w8}L` (`{w8 / len(p8_trades) * 100:.1f}% WR`)\n"
                f"• *Profit Factor:* `{pf:.2f}` | *Net:* `${net8:+.4f}`\n"
                f"• *Wallet:* `${cap:.2f}`\n"
                f"• {verdict}\n"
                f"━━━━━━━━━━━━━━━\n"
                f"Ask Antigravity for the go-live review when ready."
            )
            sent_ok = await self.send_telegram(ms_msg)
            ms_state["phase8_20_trades_notified"] = True
            ms_state["phase8_record"] = f"{w8}W/{len(p8_trades) - w8}L PF {pf:.2f} net ${net8:+.4f}"
            ms_state["phase8_completed_at"] = datetime.now().isoformat()
            ms_state["phase8_telegram_sent"] = bool(sent_ok)
            with open(MILESTONE_FILE, "w") as f:
                json.dump(ms_state, f, indent=2)
            log_guardian(f"Phase 8 20-Trade Milestone: {w8}W/{len(p8_trades) - w8}L PF {pf:.2f} Net ${net8:+.4f}")

        # Phase 8.2 Elite-4 + ADX>=25 5-Trade Checkpoint (excludes pre-deploy LINK entry at 7.8832116)
        p82_trades = [
            t for t in trades
            if t.get("strategy") == "15M_PULLBACK"
            and str(t.get("timestamp", "")) >= PHASE82_START_TS
            and not (t.get("symbol") == "LINK/USDT:USDT" and abs(float(t.get("entry", 0)) - 7.8832116) < 1e-4)
        ]
        if len(p82_trades) >= 5 and not ms_state.get("phase82_5_trades_notified"):
            pnls82 = [float(t.get("pnl", 0)) for t in p82_trades]
            gp82 = sum(x for x in pnls82 if x > 0)
            gl82 = abs(sum(x for x in pnls82 if x <= 0))
            pf82 = (gp82 / gl82) if gl82 > 1e-9 else 99.9
            w82 = sum(1 for x in pnls82 if x > 0)
            net82 = sum(pnls82)
            cap82 = float(pnl_data.get("capital", 100.0))
            verdict82 = "✅ PASSES 5-trade check (PF >= 1.30 & net > 0)" if pf82 >= 1.30 and net82 > 0 else "⏳ Below gate (need PF >= 1.30 & net > 0)"
            ms_msg82 = (
                f"🏁 *PHASE 8.2 (ELITE-4 + ADX>=25) — 5 SIM TRADES COMPLETE*\n"
                f"━━━━━━━━━━━━━━━\n"
                f"• *Record:* `{w82}W / {len(p82_trades) - w82}L` (`{w82 / len(p82_trades) * 100:.1f}% WR`)\n"
                f"• *Profit Factor:* `{pf82:.2f}` | *Net:* `${net82:+.4f}`\n"
                f"• *Wallet:* `${cap82:.2f}`\n"
                f"• {verdict82}\n"
                f"━━━━━━━━━━━━━━━\n"
                f"Come back to Antigravity for the 5-trade review!"
            )
            sent_ok82 = await self.send_telegram(ms_msg82)
            ms_state["phase82_5_trades_notified"] = True
            ms_state["phase82_record"] = f"{w82}W/{len(p82_trades) - w82}L PF {pf82:.2f} net ${net82:+.4f}"
            ms_state["phase82_completed_at"] = datetime.now().isoformat()
            ms_state["phase82_telegram_sent"] = bool(sent_ok82)
            with open(MILESTONE_FILE, "w") as f:
                json.dump(ms_state, f, indent=2)
            log_guardian(f"Phase 8.2 5-Trade Checkpoint: {w82}W/{len(p82_trades) - w82}L PF {pf82:.2f} Net ${net82:+.4f}")

        # Phase 10 Dynamic Hot-6 + 4H Chop Shield 10-Trade Checkpoint
        p10_trades = [
            t for t in trades
            if t.get("strategy") == "15M_PULLBACK"
            and str(t.get("timestamp", "")) >= PHASE10_START_TS
        ]
        if len(p10_trades) >= 10 and not ms_state.get("phase10_10_trades_notified"):
            pnls10 = [float(t.get("pnl", 0)) for t in p10_trades]
            gp10 = sum(x for x in pnls10 if x > 0)
            gl10 = abs(sum(x for x in pnls10 if x <= 0))
            pf10 = (gp10 / gl10) if gl10 > 1e-9 else 99.9
            w10 = sum(1 for x in pnls10 if x > 0)
            net10 = sum(pnls10)
            cap10 = float(pnl_data.get("capital", 100.0))
            verdict10 = "✅ PASSES 10-trade gate (PF >= 1.30 & net > 0)" if pf10 >= 1.30 and net10 > 0 else "⏳ Below gate (need PF >= 1.30 & net > 0)"
            ms_msg10 = (
                f"🏁 *PHASE 10 (HOT-6 + 4H CHOP SHIELD) — 10 SIM TRADES COMPLETE*\n"
                f"━━━━━━━━━━━━━━━\n"
                f"• *Record:* `{w10}W / {len(p10_trades) - w10}L` (`{w10 / len(p10_trades) * 100:.1f}% WR`)\n"
                f"• *Profit Factor:* `{pf10:.2f}` | *Net:* `${net10:+.4f}`\n"
                f"• *Wallet:* `${cap10:.2f}`\n"
                f"• {verdict10}\n"
                f"━━━━━━━━━━━━━━━\n"
                f"Come back to Antigravity for the Phase 10 go-live review!"
            )
            sent_ok10 = await self.send_telegram(ms_msg10)
            ms_state["phase10_10_trades_notified"] = True
            ms_state["phase10_record"] = f"{w10}W/{len(p10_trades) - w10}L PF {pf10:.2f} net ${net10:+.4f}"
            ms_state["phase10_completed_at"] = datetime.now().isoformat()
            ms_state["phase10_telegram_sent"] = bool(sent_ok10)
            with open(MILESTONE_FILE, "w") as f:
                json.dump(ms_state, f, indent=2)
            log_guardian(f"Phase 10 10-Trade Checkpoint: {w10}W/{len(p10_trades) - w10}L PF {pf10:.2f} Net ${net10:+.4f}")

        # Phase 11 3-Engine 1H Portfolio (S6 + S7 + S2) 10-Trade Checkpoint
        p11_trades = [
            t for t in trades
            if t.get("strategy") in ("1H_RS_MOMENTUM", "1H_LIQ_SWEEP", "1H_SQUEEZE_BO")
            and str(t.get("timestamp", "")) >= PHASE11_START_TS
        ]
        if len(p11_trades) >= 10 and not ms_state.get("phase11_10_trades_notified"):
            pnls11 = [float(t.get("pnl", 0)) for t in p11_trades]
            gp11 = sum(x for x in pnls11 if x > 0)
            gl11 = abs(sum(x for x in pnls11 if x <= 0))
            pf11 = (gp11 / gl11) if gl11 > 1e-9 else 99.9
            w11 = sum(1 for x in pnls11 if x > 0)
            net11 = sum(pnls11)
            cap11 = float(pnl_data.get("capital", 100.0))
            verdict11 = "✅ PASSES 10-trade gate (PF >= 1.25 & net > 0)" if pf11 >= 1.25 and net11 > 0 else "⏳ Below gate (need PF >= 1.25 & net > 0)"
            ms_msg11 = (
                f"🏁 *PHASE 11 (3-ENGINE 1H PORTFOLIO) — 10 SIM TRADES COMPLETE*\n"
                f"━━━━━━━━━━━━━━━\n"
                f"• *Record:* `{w11}W / {len(p11_trades) - w11}L` (`{w11 / len(p11_trades) * 100:.1f}% WR`)\n"
                f"• *Profit Factor:* `{pf11:.2f}` | *Net:* `${net11:+.4f}`\n"
                f"• *Wallet:* `${cap11:.2f}`\n"
                f"• {verdict11}\n"
                f"━━━━━━━━━━━━━━━\n"
                f"Come back to Antigravity for the Phase 11 go-live review!"
            )
            sent_ok11 = await self.send_telegram(ms_msg11)
            ms_state["phase11_10_trades_notified"] = True
            ms_state["phase11_record"] = f"{w11}W/{len(p11_trades) - w11}L PF {pf11:.2f} net ${net11:+.4f}"
            ms_state["phase11_completed_at"] = datetime.now().isoformat()
            ms_state["phase11_telegram_sent"] = bool(sent_ok11)
            with open(MILESTONE_FILE, "w") as f:
                json.dump(ms_state, f, indent=2)
            log_guardian(f"Phase 11 10-Trade Checkpoint: {w11}W/{len(p11_trades) - w11}L PF {pf11:.2f} Net ${net11:+.4f}")

    def format_status_report(self) -> str:
        pnl_data = load_json_safe(PNL_FILE, {})
        pos_map  = load_json_safe(POSITIONS_FILE, {})
        cfg      = load_json_safe(CONFIG_FILE, {})
        cap      = float(pnl_data.get("capital", 100.0))
        init_c   = float(pnl_data.get("initial_capital", 100.0))
        wr       = float(pnl_data.get("win_rate", 0.0))
        wins     = int(pnl_data.get("total_wins", 0))
        losses   = int(pnl_data.get("total_losses", 0))
        upnl     = sum(float(p.get("unrealized_pnl", 0.0)) for p in pos_map.values())
        eng_str  = "🟢 ACTIVE" if self.is_engine_running() else "🔴 OFFLINE"
        mode_str = "LIVE MODE" if cfg.get("live_mode", False) else "SIM MODE"
        host_lbl = "Mac" if sys.platform == "darwin" else "Cloud"
        batt_str = "⚡ Plugged In" if sys.platform == "darwin" else "☁️ 24/7 VPS"
        try:
            import psutil
            b = psutil.sensors_battery()
            if b:
                batt_str = f"{'⚡ AC' if b.power_plugged else '🔋 Battery'} ({b.percent:.0f}%)"
        except Exception:
            pass

        pos_lines = []
        for s, p in pos_map.items():
            pos_lines.append(f"  - `{s.split('/')[0]}` ({p.get('side')}): Entry `{p.get('entry_price'):,.5g}` | uPnL `${p.get('unrealized_pnl',0):+.3f}`")
        pos_block = "\n".join(pos_lines) if pos_lines else "  None (Scanning 13 Institutional coins)"

        return (
            f"🦅 *x.ANTIGRAVITY V18 STATUS*\n"
            f"━━━━━━━━━━━━━━━\n"
            f"• *Engine:* {eng_str} (`{mode_str}`) | *{host_lbl}:* {batt_str}\n"
            f"• *Wallet:* `${cap:.2f}` (`{((cap-init_c)/init_c*100):+.2f}%`)\n"
            f"• *Unrealized PnL:* `${upnl:+.3f}`\n"
            f"• *Win Rate:* `{wr:.1f}%` (`{wins}W / {losses}L`)\n"
            f"• *Vol Spike Req:* `{cfg.get('vol_spike_multiplier', 2.6)}x` | *Risk:* `{cfg.get('risk_per_trade_pct', 10)}%` ({cfg.get('leverage', 5)}x)\n"
            f"• *Open Positions ({len(pos_map)}/3):*\n{pos_block}\n"
            f"━━━━━━━━━━━━━━━\n"
            f"Commands: `/status`, `/positions`, `/close ALL`, `/close SOL`, `/buy SOL`, `/sell SOL`, `/risk 10`, `/tune`"
        )

    async def run_30m_autonomous_optimizer(self, manual_trigger=False):
        """
        Runs every 30 minutes completely locally (Zero Antigravity Quota!).
        Audits recent trades & scan telemetry, auto-tunes v18_config.json if needed,
        and logs + sends a concise Telegram summary.
        """
        pnl_data = load_json_safe(PNL_FILE, {})
        cfg      = load_json_safe(CONFIG_FILE, None)
        if not cfg or not isinstance(cfg, dict) or "enable_15m_pullback" not in cfg:
            log_guardian("30m Audit Skipped config write: v18_config.json busy or incomplete on read.")
            return
        trades   = pnl_data.get("trades", [])
        recent   = trades[-10:] if len(trades) >= 10 else trades

        recent_wins = sum(1 for t in recent if float(t.get("pnl", 0)) > 0)
        recent_wr   = (recent_wins / len(recent) * 100.0) if recent else 50.0
        recent_pnl  = sum(float(t.get("pnl", 0)) for t in recent)

        # Check how many trades happened in the last 60 minutes
        now_dt = datetime.now()
        trades_last_hour = 0
        for t in reversed(trades[-20:]):
            try:
                tdt = datetime.fromisoformat(t["timestamp"])
                if (now_dt - tdt).total_seconds() <= 3600:
                    trades_last_hour += 1
            except Exception:
                pass

        old_vol = float(cfg.get("vol_spike_multiplier", 2.6))
        new_vol = old_vol
        action_note = "Parameters optimal. Maintaining Golden Era thresholds."

        # Rule 1: If zero trades in last 60 minutes and Vol threshold is above 2.30x, relax toward 2.30x
        if trades_last_hour == 0 and old_vol > 2.30:
            new_vol = max(2.30, round(old_vol * 0.95, 2))
            cfg["vol_spike_multiplier"] = new_vol
            action_note = f"0 trades in last 60m -> Relaxed Vol Spike {old_vol}x → {new_vol}x"
        # Rule 2: If recent win rate dropped below 45% (and at least 1 trade happened in last hour), tighten up to max 2.75x
        elif trades_last_hour > 0 and len(recent) >= 5 and recent_wr < 45.0 and recent_pnl < 0:
            new_vol = min(2.75, round(old_vol * 1.05, 2))
            cfg["vol_spike_multiplier"] = new_vol
            action_note = f"Recent 10-trade WR ({recent_wr:.0f}%) dipped -> Tightened Vol Spike {old_vol}x → {new_vol}x"
        # Rule 3: Strong winning streak (WR >= 60%)
        elif len(recent) >= 5 and recent_wr >= 60.0:
            new_vol = max(2.20, round(old_vol * 0.97, 2))
            cfg["vol_spike_multiplier"] = new_vol
            action_note = f"Hot streak ({recent_wr:.0f}% WR) -> Optimized Vol Spike {old_vol}x → {new_vol}x"

        if new_vol != old_vol:
            tmp_cfg = CONFIG_FILE + ".tmp"
            with open(tmp_cfg, "w") as f:
                json.dump(cfg, f, indent=4)
            os.replace(tmp_cfg, CONFIG_FILE)

        # Zero-Antigravity-Quota Direct Gemini API Quantitative Critique (if GEMINI_API_KEY in .env)
        ai_note = ""
        if GEMINI_API_KEY and (manual_trigger or new_vol != old_vol or len(recent) >= 5):
            try:
                summary_str = ", ".join([f"{t.get('symbol','').split('/')[0]}({t.get('side')}):${t.get('pnl',0):+.3f}[{t.get('reason','')}]" for t in recent[-8:]])
                prompt = (
                    f"You are the local V18 Quant Risk Engine. Last 8 trades (net of 0.08% fee): {summary_str}. "
                    f"Recent WR: {recent_wr:.0f}%, VolSpikeReq: {new_vol}x. "
                    f"Give a 1-sentence tactical quantitative observation (under 25 words)."
                )
                g_url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-3.8-flash:generateContent?key={GEMINI_API_KEY}"
                async with httpx.AsyncClient(verify=False, timeout=10.0) as client:
                    gr = await client.post(g_url, json={"contents": [{"parts": [{"text": prompt}]}]})
                    if gr.status_code == 200:
                        ai_note = gr.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
            except Exception:
                pass

        log_guardian(f"30m Audit Complete: {action_note}" + (f" | AI: {ai_note}" if ai_note else ""))
        if manual_trigger or new_vol != old_vol:
            msg = (
                f"🧠 *V18 30-MIN AUTONOMOUS OPTIMIZER*\n"
                f"• *Action:* {action_note}\n"
                f"• *Wallet:* `${pnl_data.get('capital', 100):.2f}` | *Last 10 WR:* `{recent_wr:.0f}%`"
            )
            if ai_note:
                msg += f"\n• *Local Quant AI:* _{ai_note}_"
            await self.send_telegram(msg)

    async def poll_telegram_commands(self):
        """Poll Telegram getUpdates so user can send commands from their phone anytime."""
        if not self.tg_active:
            return
        url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/getUpdates"
        params = {"offset": self.last_update_id + 1, "timeout": 2}
        try:
            async with httpx.AsyncClient(verify=False, timeout=6.0) as client:
                r = await client.get(url, params=params)
                if r.status_code != 200:
                    return
                data = r.json()
                for upd in data.get("result", []):
                    self.last_update_id = upd["update_id"]
                    msg = upd.get("message", {})
                    text = (msg.get("text") or "").strip()
                    if not text:
                        continue
                    await self.handle_command(text)
        except Exception:
            pass

    async def handle_command(self, text: str):
        log_guardian(f"Received remote command: {text}")
        parts = text.strip().split()
        cmd   = parts[0].lower()

        if cmd in ["/start", "/help", "help"]:
            await self.send_telegram(self.format_status_report())

        elif cmd in ["/status", "status", "/positions", "positions"]:
            await self.send_telegram(self.format_status_report())

        elif cmd in ["/tune", "tune", "/audit"]:
            await self.run_30m_autonomous_optimizer(manual_trigger=True)

        elif cmd in ["/close", "close"] and len(parts) >= 2:
            target = parts[1].upper()
            pos_map = load_json_safe(POSITIONS_FILE, {})
            if target == "ALL":
                for s in list(pos_map.keys()):
                    push_bot_command({"action": "CLOSE_POSITION", "symbol": s})
                await self.send_telegram("🚨 Dispatched `CLOSE ALL` positions command to V18 engine!")
            else:
                full_sym = target if "/USDT" in target else f"{target}/USDT:USDT"
                push_bot_command({"action": "CLOSE_POSITION", "symbol": full_sym})
                await self.send_telegram(f"🚨 Dispatched `CLOSE` command for `{full_sym}`!")

        elif cmd in ["/buy", "/sell", "buy", "sell"] and len(parts) >= 2:
            side = "BUY" if "buy" in cmd else "SELL"
            coin = parts[1].upper().replace("/USDT:USDT", "").replace("USDT", "")
            full_sym = f"{coin}/USDT:USDT"
            prices = load_json_safe(os.path.join(WORKSPACE, "v18_live_prices.json"), {})
            ref_p = float(prices.get(full_sym, 0))
            if ref_p <= 0:
                await self.send_telegram(f"⚠️ Price for `{full_sym}` not in live cache yet. Wait 3s and retry.")
                return
            tp = round(ref_p * (1.009 if side == "BUY" else 0.991), 6)
            sl = round(ref_p * (0.9955 if side == "BUY" else 1.0045), 6)
            push_bot_command({"action": "OPEN_MANUAL", "symbol": full_sym, "side": side, "price": ref_p, "tp": tp, "sl": sl})
            await self.send_telegram(f"⚡ Dispatched manual *{side}* on `{full_sym}` @ `${ref_p:,.6g}` (TP: `{tp}`, SL: `{sl}`)!")

        elif cmd in ["/risk", "risk"] and len(parts) >= 2:
            try:
                new_r = float(parts[1])
                cfg = load_json_safe(CONFIG_FILE, {})
                cfg["risk_per_trade_pct"] = max(1.0, min(25.0, new_r))
                with open(CONFIG_FILE, "w") as f:
                    json.dump(cfg, f, indent=4)
                await self.send_telegram(f"💾 Updated Alpha Risk per trade to `{cfg['risk_per_trade_pct']}%`!")
            except Exception as e:
                await self.send_telegram(f"⚠️ Invalid risk value: {e}")

        elif cmd in ["/restart", "restart"]:
            os.system("pkill -9 -f run_v18_async.py 2>/dev/null")
            await self.check_and_heal_processes()

        else:
            # Natural-language AI Assistant on iPhone Telegram (uses direct GEMINI_API_KEY = 0 Antigravity credits!)
            status_summary = self.format_status_report()
            if GEMINI_API_KEY:
                try:
                    pnl_data = load_json_safe(PNL_FILE, {})
                    recent_t = pnl_data.get("trades", [])[-8:]
                    t_str = ", ".join([f"{t.get('symbol','').split('/')[0]}({t.get('side')}):${t.get('pnl',0):+.3f}[{t.get('reason','')}]" for t in recent_t])
                    prompt = (
                        f"You are x.ANTIGRAVITY V18 (powered by Gemini 3.8 Flash), the user's autonomous crypto futures trading bot talking to them on their iPhone via Telegram while their Mac lid is closed.\n"
                        f"Current Live Status:\n{status_summary}\n"
                        f"Last 8 Completed Trades (net of real 0.08% Binance fees): {t_str}\n"
                        f"User message from iPhone: {text}\n"
                        f"Reply directly, warmly, and concisely in 2-5 sentences with exact live numbers and actionable quant insight."
                    )
                    g_url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-3.8-flash:generateContent?key={GEMINI_API_KEY}"
                    async with httpx.AsyncClient(verify=False, timeout=10.0) as client:
                        gr = await client.post(g_url, json={"contents": [{"parts": [{"text": prompt}]}]})
                        if gr.status_code == 200:
                            reply = gr.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
                            await self.send_telegram(f"🤖 *x.ANTIGRAVITY AI (Gemini 3.8):*\n{reply}")
                            return
                except Exception as e:
                    log_guardian(f"AI Chat error: {e}")
            await self.send_telegram(status_summary)

    async def run_forever(self):
        log_guardian("Autonomous Guardian V18 Initialized (Zero Antigravity Quota Mode).")
        await self.send_telegram(
            "🦅 *x.ANTIGRAVITY V18 AUTONOMOUS GUARDIAN ONLINE*\n"
            "• 24/7 Local Self-Healing + 30-Min Optimizer active (uses 0% Antigravity quota).\n"
            "• Reply `/status` anytime from your phone to check or control the bot!"
        )
        cycle = 0
        while True:
            cycle += 1
            try:
                await self.poll_telegram_commands()
                await self.check_trade_events()

                if cycle % 12 == 0:  # Every ~60 seconds
                    await self.check_and_heal_processes()

                if (time.time() - self.last_30m_audit_ts) >= 1800:  # Every 30 minutes
                    self.last_30m_audit_ts = time.time()
                    await self.run_30m_autonomous_optimizer(manual_trigger=False)
            except Exception as e:
                log_guardian(f"Loop error: {e}")

            await asyncio.sleep(5)


if __name__ == "__main__":
    guardian = SovereignAutonomousGuardianV18()
    asyncio.run(guardian.run_forever())
