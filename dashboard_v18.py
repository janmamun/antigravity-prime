import streamlit as st
import streamlit.components.v1 as components
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import json, os, time, ccxt, subprocess
from datetime import datetime
from trading_bot_v18 import TOP_PERFORMING_COINS, ALPHA_TIER_COINS, MAJOR_TIER_COINS

# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="x.ANTIGRAVITY // SOVEREIGN V18 MISSION CONSOLE",
    layout="wide",
    page_icon="🦅",
    initial_sidebar_state="expanded"
)

WORKSPACE      = "/Users/mamunjan/.gemini/antigravity/scratch/new_workspace"
PNL_FILE       = os.path.join(WORKSPACE, "v18_pnl_log.json")
POSITIONS_FILE = os.path.join(WORKSPACE, "v18_active_positions.json")
COMMANDS_FILE  = os.path.join(WORKSPACE, "v18_commands.json")
CONFIG_FILE    = os.path.join(WORKSPACE, "v18_config.json")
SESSION_FILE   = os.path.join(WORKSPACE, "v18_session_equity.json")
LOG_FILE       = os.path.join(WORKSPACE, "v18_fresh.log")

# ─────────────────────────────────────────────────────────────────────────────
# DESIGN SYSTEM — x.ANTIGRAVITY OBSIDIAN BENTO + BLOOMBERG MISSION CONSOLE
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;800&family=JetBrains+Mono:wght@400;500;700&display=swap');

:root {
    --obsidian-deep: #06080b;
    --obsidian-card: rgba(14, 18, 24, 0.85);
    --obsidian-card2: #111722;
    --obsidian-border: rgba(255, 255, 255, 0.08);
    --accent-cyan: #00e5ff;
    --accent-purple: #9d50bb;
    --accent-emerald: #00ffa3;
    --accent-red: #ff4455;
    --accent-gold: #ffd166;
    --text-main: #f0f2f5;
    --text-dim: #94a3b8;
}

html, body, [data-testid="stAppViewContainer"], .stApp {
    background: var(--obsidian-deep) !important;
    font-family: 'Inter', sans-serif;
    color: var(--text-main);
}

#MainMenu, footer, [data-testid="stToolbar"],
[data-testid="stDecoration"], [data-testid="stHeader"] { display: none !important; }
[data-testid="stSidebar"] { background: #0b0e14 !important; border-right: 1px solid var(--obsidian-border); }

.bento-card {
    background: var(--obsidian-card);
    backdrop-filter: blur(12px);
    border: 1px solid var(--obsidian-border);
    border-radius: 12px;
    padding: 16px 20px;
    margin-bottom: 16px;
    transition: all 0.25s ease;
    box-shadow: 0 4px 20px rgba(0, 0, 0, 0.45);
}
.bento-card:hover {
    border-color: rgba(0, 229, 255, 0.3);
    box-shadow: 0 8px 30px rgba(0, 229, 255, 0.08);
}

.mission-header {
    background: rgba(255, 255, 255, 0.02);
    border: 1px solid var(--obsidian-border);
    border-radius: 14px;
    padding: 22px 26px;
    margin-bottom: 24px;
    display: flex;
    justify-content: space-between;
    align-items: center;
}

.metric-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
    letter-spacing: 0.14em;
    color: var(--text-dim);
    text-transform: uppercase;
    margin-bottom: 6px;
}
.metric-value-xl {
    font-size: 44px;
    font-weight: 800;
    letter-spacing: -0.04em;
    line-height: 1;
}
.metric-value-lg {
    font-size: 26px;
    font-weight: 700;
    letter-spacing: -0.02em;
}
.pill-tag {
    font-family: 'JetBrains Mono', monospace;
    font-size: 10px;
    font-weight: 700;
    padding: 5px 12px;
    border-radius: 6px;
    border: 1px solid var(--obsidian-border);
    background: rgba(255, 255, 255, 0.03);
}

.sec-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
    letter-spacing: 0.15em;
    color: var(--text-dim);
    text-transform: uppercase;
    margin-bottom: 12px;
    border-left: 3px solid var(--accent-cyan);
    padding-left: 10px;
}

.log-box {
    font-family: 'JetBrains Mono', monospace;
    font-size: 11.5px;
    background: #06090e;
    color: #00ffa3;
    padding: 14px;
    border-radius: 10px;
    height: 360px;
    overflow-y: scroll;
    border: 1px solid var(--obsidian-border);
    white-space: pre-wrap;
    line-height: 1.65;
}

.pulse {
    width: 9px; height: 9px; border-radius: 50%;
    background: var(--accent-emerald);
    display: inline-block;
    box-shadow: 0 0 10px var(--accent-emerald);
    animation: pulse 2s infinite;
}
.pulse-off { background: var(--text-dim); box-shadow: none; animation: none; }
@keyframes pulse { 0%,100%{opacity:.4} 50%{opacity:1} }

[data-testid="stButton"] > button {
    background: rgba(255,255,255,0.04) !important;
    border: 1px solid var(--obsidian-border) !important;
    border-radius: 8px !important;
    font-family: 'JetBrains Mono', monospace !important;
    color: var(--text-main) !important;
    font-size: 11.5px !important;
    letter-spacing: 0.08em !important;
    font-weight: 600 !important;
    transition: all 0.2s !important;
}
[data-testid="stButton"] > button:hover {
    border-color: var(--accent-cyan) !important;
    box-shadow: 0 0 16px rgba(0,229,255,0.22) !important;
    color: var(--accent-cyan) !important;
}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS & COMMAND QUEUE DISPATCHER
# ─────────────────────────────────────────────────────────────────────────────
def send_bot_command(cmd_dict):
    """Push an atomic command to v18_commands.json for the engine loop (or execute directly if offline)."""
    cmds = []
    if os.path.exists(COMMANDS_FILE):
        try:
            with open(COMMANDS_FILE, "r") as f:
                cmds = json.load(f)
        except Exception:
            cmds = []
    cmds.append(cmd_dict)
    with open(COMMANDS_FILE, "w") as f:
        json.dump(cmds, f, indent=2)

    # Also apply immediately to v18_active_positions.json so UI reflects change right away
    action = cmd_dict.get("action")
    symbol = cmd_dict.get("symbol")
    if action in ["UPDATE_TPSL", "CLOSE_POSITION"] and os.path.exists(POSITIONS_FILE):
        try:
            with open(POSITIONS_FILE, "r") as f:
                pos_map = json.load(f)
            if symbol in pos_map:
                if action == "UPDATE_TPSL":
                    if cmd_dict.get("tp", 0) > 0:
                        pos_map[symbol]["tp"] = float(cmd_dict["tp"])
                    if cmd_dict.get("sl", 0) > 0:
                        pos_map[symbol]["sl"] = float(cmd_dict["sl"])
                    with open(POSITIONS_FILE, "w") as f:
                        json.dump(pos_map, f, indent=2)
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


def load_log(lines=100):
    if os.path.exists(LOG_FILE):
        try:
            with open(LOG_FILE, "r") as f:
                return "".join(f.readlines()[-lines:])
        except Exception:
            pass
    return "Awaiting V18 Golden Era Streamer..."


def bot_running():
    if os.path.exists(LOG_FILE):
        try:
            if (time.time() - os.path.getmtime(LOG_FILE)) <= 90:
                return True
        except Exception:
            pass
    try:
        r = subprocess.run(["pgrep", "-f", "run_v18_async.py"], capture_output=True, text=True)
        return bool(r.stdout.strip())
    except Exception:
        return False


@st.cache_data(ttl=5)
def fetch_ohlcv(symbol: str, tf: str = "1m", limit: int = 90):
    try:
        from dotenv import load_dotenv
        load_dotenv(os.path.join(WORKSPACE, ".env"))
        cfg = {'enableRateLimit': True, 'timeout': 5000, 'options': {'defaultType': 'future'}}
        proxy = os.getenv("BINANCE_PROXY")
        if proxy:
            cfg['proxies'] = {'http': proxy, 'https': proxy}
        ex = ccxt.binanceusdm(cfg)
        ohlcv = ex.fetch_ohlcv(symbol, tf, limit=limit)
        df = pd.DataFrame(ohlcv, columns=['ts', 'open', 'high', 'low', 'close', 'vol'])
        df['ts'] = pd.to_datetime(df['ts'], unit='ms')
        return df
    except Exception:
        return pd.DataFrame()


@st.cache_data(ttl=3)
def fetch_current_price(symbol: str):
    # 1. Fast read from bot's live price cache if available
    lp_file = os.path.join(WORKSPACE, "v18_live_prices.json")
    if os.path.exists(lp_file):
        try:
            with open(lp_file, "r") as f:
                lp = json.load(f)
            if symbol in lp and float(lp[symbol]) > 0:
                return float(lp[symbol])
        except Exception:
            pass
    # 2. Fallback to direct CCXT fetch (with .env proxy support)
    try:
        from dotenv import load_dotenv
        load_dotenv(os.path.join(WORKSPACE, ".env"))
        cfg = {'enableRateLimit': True, 'timeout': 4000, 'options': {'defaultType': 'future'}}
        proxy = os.getenv("BINANCE_PROXY")
        if proxy:
            cfg['proxies'] = {'http': proxy, 'https': proxy}
        ex = ccxt.binanceusdm(cfg)
        ohlcv = ex.fetch_ohlcv(symbol, '1m', limit=2)
        if ohlcv:
            return float(ohlcv[-1][4])
    except Exception:
        pass
    return 0.0


def build_candle_chart(df, symbol, entry=None, tp=None, sl=None):
    if df.empty:
        return go.Figure()
    fig = go.Figure()

    # 30-Minute High/Low Box overlay
    if len(df) >= 30:
        box_h = float(df['high'].iloc[-31:-1].max())
        box_l = float(df['low'].iloc[-31:-1].min())
        fig.add_hrect(y0=box_l, y1=box_h, fillcolor="rgba(0, 229, 255, 0.05)",
                      line_width=1, line_dash="dot", line_color="rgba(0, 229, 255, 0.35)",
                      annotation_text="30m Range Box", annotation_position="top left")

    fig.add_trace(go.Candlestick(
        x=df['ts'], open=df['open'], high=df['high'], low=df['low'], close=df['close'],
        increasing_line_color="#00ffa3", increasing_fillcolor="#00ffa3",
        decreasing_line_color="#ff4455", decreasing_fillcolor="#ff4455",
        name="Price", line_width=1
    ))

    # Add Rolling VWAP(30) & SMA(20) overlay lines
    if len(df) >= 20:
        tp_series = (df['high'] + df['low'] + df['close']) / 3.0
        vwap_s = (tp_series * df['vol']).rolling(30, min_periods=5).sum() / (df['vol'].rolling(30, min_periods=5).sum() + 1e-9)
        sma20_s = df['close'].rolling(20, min_periods=5).mean()
        fig.add_trace(go.Scatter(x=df['ts'], y=vwap_s, mode='lines', line=dict(color='#00e5ff', width=1.6), name='VWAP(30)'))
        fig.add_trace(go.Scatter(x=df['ts'], y=sma20_s, mode='lines', line=dict(color='#9d50bb', width=1.3, dash='dot'), name='SMA(20)'))

    if entry:
        fig.add_hline(y=entry, line_dash="dash", line_color="#ffd166", line_width=1.5,
                      annotation_text=f" ENTRY {entry:,.6g}", annotation_position="right")
    if tp:
        fig.add_hline(y=tp, line_dash="dot", line_color="#00ffa3", line_width=1.5,
                      annotation_text=f" TP {tp:,.6g}", annotation_position="right")
    if sl:
        fig.add_hline(y=sl, line_dash="dot", line_color="#ff4455", line_width=1.5,
                      annotation_text=f" SL {sl:,.6g}", annotation_position="right")

    fig.update_layout(
        template="plotly_dark", paper_bgcolor="#0b0e14", plot_bgcolor="#0b0e14",
        margin=dict(l=10, r=80, t=25, b=20), height=360,
        xaxis=dict(showgrid=False, rangeslider_visible=False),
        yaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.04)", side="right"),
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0, font=dict(size=10))
    )
    return fig


def build_equity_curve(trades: list, initial: float):
    caps = [initial]
    running = initial
    for t in trades:
        running += float(t.get("pnl", 0))
        caps.append(running)
    x = list(range(len(caps)))
    c = "#00ffa3" if caps[-1] >= initial else "#ff4455"
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=x, y=caps, mode="lines",
        line=dict(color=c, width=2.2),
        fill="tozeroy",
        fillcolor=f"rgba({'0,255,163' if caps[-1]>=initial else '255,68,85'},0.07)",
        hovertemplate="Trade %{x}<br>Equity: $%{y:.2f}<extra></extra>"
    ))
    fig.add_hline(y=initial, line_dash="dash", line_color="rgba(255,255,255,0.2)", line_width=1)
    fig.update_layout(
        template="plotly_dark", paper_bgcolor="#0e1218", plot_bgcolor="#0e1218",
        margin=dict(l=10, r=20, t=10, b=10), height=155,
        xaxis=dict(showgrid=False, showticklabels=False),
        yaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.04)", side="right"),
        showlegend=False
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# LOAD LIVE STATE
# ─────────────────────────────────────────────────────────────────────────────
pnl_data       = load_json_safe(PNL_FILE, {"capital": 100.0, "initial_capital": 100.0, "total_pnl": 0.0, "total_wins": 0, "total_losses": 0, "win_rate": 0.0, "trades": []})
cfg            = load_json_safe(CONFIG_FILE, {})
open_positions = load_json_safe(POSITIONS_FILE, {})
session_eq     = load_json_safe(SESSION_FILE, {"start_equity": 100.0, "peak_equity": 100.0})
log_text       = load_log(100)
running        = bot_running()

trades     = pnl_data.get("trades", [])
capital    = float(pnl_data.get("capital", 100.0))
initial    = float(pnl_data.get("initial_capital", 100.0))
total_pnl  = float(pnl_data.get("total_pnl", 0.0))
fees_paid  = float(pnl_data.get("total_fees_paid", 0.0))
wins       = int(pnl_data.get("total_wins", 0))
losses     = int(pnl_data.get("total_losses", 0))
wr         = float(pnl_data.get("win_rate", 0.0))
total_tr   = wins + losses
unrealized_total = sum(float(p.get("unrealized_pnl", 0.0)) for p in open_positions.values())
live_equity = capital + unrealized_total
session_peak = max(float(session_eq.get("peak_equity", capital)), live_equity)
is_live_mode = bool(cfg.get("live_mode", False))

# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR: x.ANTIGRAVITY MISSION CONTROL & MANUAL TRADE LAUNCHER
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    pulse_cls = "pulse" if running else "pulse-off"
    st.markdown(f"""
        <div style="text-align:center; padding: 14px 0 20px; border-bottom: 1px solid var(--obsidian-border); margin-bottom: 20px;">
            <div style="font-size: 48px; filter: drop-shadow(0 0 15px rgba(0, 229, 255, 0.4));">🦅</div>
            <div style="font-weight: 800; font-size: 15px; margin-top: 10px; letter-spacing: 0.04em;">x.ANTIGRAVITY // V18</div>
            <div style="font-family:'JetBrains Mono'; font-size:10px; color:var(--text-dim); margin-top:3px;">GOLDEN ERA + ORDER FLOW</div>
            <div style="margin-top: 12px; display:flex; align-items:center; justify-content:center; gap:8px;">
                <div class="{pulse_cls}"></div>
                <span style="font-family:'JetBrains Mono'; font-size:11px; color:{'var(--accent-emerald)' if running else 'var(--text-dim)'};">
                    {'ENGINE ACTIVE' if running else 'ENGINE STANDBY'}
                </span>
            </div>
        </div>
    """, unsafe_allow_html=True)

    st.markdown("<div class='sec-label'>Engine Daemon Control</div>", unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        if st.button("▶ START", width="stretch"):
            os.system(f"cd {WORKSPACE} && PYTHONUNBUFFERED=1 nohup {WORKSPACE}/venv/bin/python3 -u {WORKSPACE}/run_v18_async.py >> {WORKSPACE}/v18_fresh.log 2>&1 &")
            st.toast("V18 Golden Era Engine Started!", icon="🚀")
            time.sleep(1)
            st.rerun()
    with c2:
        if st.button("■ STOP", width="stretch"):
            os.system("pkill -f run_v18_async.py")
            st.toast("V18 Engine Stopped.", icon="🛑")
            time.sleep(1)
            st.rerun()

    # ── MANUAL TRADE LAUNCHER (OPEN TRADE WITH TP & SL LIMITS) ───────────
    st.markdown("<br><div class='sec-label'>🚀 Manual Trade Launcher</div>", unsafe_allow_html=True)
    with st.expander("Open New Trade (With TP / SL)", expanded=True):
        m_sym = st.selectbox("Asset Pair", TOP_PERFORMING_COINS, key="manual_sym")
        m_side = st.radio("Direction", ["BUY", "SELL"], horizontal=True, key="manual_side")
        ref_price = fetch_current_price(m_sym)
        st.caption(f"Live Mark Price: **${ref_price:,.6g}**")

        default_tp = round(ref_price * (1.009 if m_side == "BUY" else 0.991), 6) if ref_price > 0 else 0.0
        default_sl = round(ref_price * (0.9955 if m_side == "BUY" else 1.0045), 6) if ref_price > 0 else 0.0

        m_tp = st.number_input("Take Profit (TP Limit)", value=float(default_tp), format="%.6f", key="manual_tp")
        m_sl = st.number_input("Stop Loss (SL Limit)", value=float(default_sl), format="%.6f", key="manual_sl")

        if st.button("⚡ EXECUTE TRADE NOW", width="stretch", key="manual_exec_btn"):
            if ref_price <= 0:
                st.error("Could not fetch live price.")
            else:
                send_bot_command({
                    "action": "OPEN_MANUAL",
                    "symbol": m_sym,
                    "side": m_side,
                    "price": ref_price,
                    "tp": m_tp,
                    "sl": m_sl,
                    "timestamp": datetime.now().isoformat()
                })
                st.success(f"Dispatched {m_side} {m_sym} @ {ref_price:.6g}")
                time.sleep(1)
                st.rerun()

    # ── RISK & STRATEGY PARAMETERS ───────────────────────────────────────
    st.markdown("<br><div class='sec-label'>Risk & Allocation Tuning</div>", unsafe_allow_html=True)
    new_risk = st.select_slider("ALPHA TIER RISK (%)", options=[2.0, 5.0, 8.0, 10.0, 15.0, 20.0],
                                value=float(cfg.get("risk_per_trade_pct", 10.0)), key="risk_slider")
    new_lev  = st.select_slider("LEVERAGE MULTIPLIER", options=[1, 2, 3, 5, 10],
                                value=int(cfg.get("leverage", 5)), key="lev_slider")
    if st.button("💾 SAVE RISK CONFIG", width="stretch"):
        cfg["risk_per_trade_pct"] = new_risk
        cfg["leverage"] = new_lev
        with open(CONFIG_FILE, "w") as f:
            json.dump(cfg, f, indent=4)
        st.success("Saved to v18_config.json!")

    st.markdown("<br>", unsafe_allow_html=True)
    if st.button("🚨 EMERGENCY PURGE ALL", width="stretch"):
        for sym in list(open_positions.keys()):
            send_bot_command({"action": "CLOSE_POSITION", "symbol": sym})
        st.warning("Purge command sent for all open positions!")
        time.sleep(1)
        st.rerun()


# ─────────────────────────────────────────────────────────────────────────────
# MISSION STATUS HEADER (FROM GITHUB x.ANTIGRAVITY UI)
# ─────────────────────────────────────────────────────────────────────────────
target_goal = 500.00
compounding_pct = min(100.0, max(2.0, ((live_equity - initial) / max(target_goal - initial, 1.0)) * 100.0))

st.markdown(f"""
<div class="mission-header">
    <div style="flex: 1.6;">
        <div class="metric-label">Operational Capital (Net of Fees)</div>
        <div style="display:flex; align-items:baseline; gap:14px;">
            <div class="metric-value-xl">${live_equity:,.2f}</div>
            <div class="pill-tag" style="color:var(--accent-cyan); border-color:var(--accent-cyan);">
                {'🔥 LIVE BINANCE' if is_live_mode else '🧪 SIMULATED (REAL PRICES + 0.08% FEES)'}
            </div>
        </div>
        <div style="display:flex; align-items:center; gap:12px; margin-top:12px;">
            <div style="background: rgba(255,255,255,0.06); height: 5px; border-radius: 3px; flex: 1; overflow: hidden;">
                <div style="background: linear-gradient(90deg, #9d50bb, #00e5ff, #00ffa3); width: {compounding_pct:.1f}%; height: 100%;"></div>
            </div>
            <div class="metric-label" style="font-size: 9px; margin-bottom: 0;">STAGE 1 GOAL: $500.00</div>
        </div>
    </div>
    <div style="flex: 1; text-align: center; border-left: 1px solid var(--obsidian-border);">
        <div class="metric-label">Session Peak</div>
        <div class="metric-value-lg" style="color:var(--accent-emerald);">${session_peak:,.2f}</div>
        <div style="font-size:11px; color:var(--text-dim); margin-top:4px;">5% Daily Circuit Guard Active</div>
    </div>
    <div style="flex: 1; text-align: center; border-left: 1px solid var(--obsidian-border);">
        <div class="metric-label">Realized + Unrealized PnL</div>
        <div class="metric-value-lg" style="color:{'var(--accent-emerald)' if (total_pnl+unrealized_total)>=0 else 'var(--accent-red)'};">
            {(total_pnl+unrealized_total):+,.2f} USD
        </div>
        <div style="font-size:11px; color:var(--text-dim); margin-top:4px;">Unrealized: {unrealized_total:+,.3f} USD</div>
    </div>
    <div style="flex: 1; text-align: center; border-left: 1px solid var(--obsidian-border);">
        <div class="metric-label">System Win Rate</div>
        <div class="metric-value-lg" style="color:var(--accent-cyan);">{wr:.1f}%</div>
        <div style="font-size:11px; color:var(--text-dim); margin-top:4px;">{wins}W / {losses}L ({total_tr} trades)</div>
    </div>
    <div style="flex: 0.9; text-align: right; border-left: 1px solid var(--obsidian-border); padding-left: 18px;">
        <div class="metric-label">Active Exposure</div>
        <div class="metric-value-lg" style="color:var(--accent-gold);">{len(open_positions)} / {cfg.get('max_open_positions', 3)}</div>
        <div style="font-size:11px; color:var(--text-dim); margin-top:4px;">{cfg.get('leverage', 5)}x Leverage</div>
    </div>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# ALWAYS-ON TOP WORKSPACE: LIVE TRADINGVIEW + BINANCE REAL-TIME WebSocket GRAPH
# (100% Client-Side Browser WebSockets — Zero Impact on Bot API or CPU!)
# ─────────────────────────────────────────────────────────────────────────────
all_syms = list(open_positions.keys()) + [s for s in TOP_PERFORMING_COINS if s not in open_positions]

ctrl1, ctrl2, ctrl3 = st.columns([2.2, 1.8, 3.0])
with ctrl1:
    active_chart_sym = st.selectbox("📡 LIVE TERMINAL SYMBOL", all_syms, key="top_live_sym")
with ctrl2:
    active_tf = st.radio("⏱️ TIMEFRAME", ["1m", "5m", "15m", "1h"], horizontal=True, key="top_live_tf")
with ctrl3:
    active_pos_info = open_positions.get(active_chart_sym, {})
    if active_pos_info:
        st.markdown(f"""
        <div class='bento-card' style='padding:10px 14px; margin-bottom:0; border-left:3px solid var(--accent-emerald);'>
            <div class='metric-label' style='margin-bottom:2px;'>ACTIVE POSITION ON {active_chart_sym}</div>
            <div style='font-family:JetBrains Mono; font-size:12px;'>
                <b style='color:var(--accent-gold);'>ENTRY: {active_pos_info.get('entry_price',0):,.6g}</b> &nbsp;|&nbsp;
                <b style='color:var(--accent-emerald);'>TP: {active_pos_info.get('tp',0):,.6g}</b> &nbsp;|&nbsp;
                <b style='color:var(--accent-red);'>SL: {active_pos_info.get('sl',0):,.6g}</b>
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class='bento-card' style='padding:10px 14px; margin-bottom:0;'>
            <div class='metric-label' style='margin-bottom:2px;'>ZERO-LATENCY BROWSER STREAM</div>
            <div style='font-family:JetBrains Mono; font-size:11px; color:var(--accent-cyan);'>
                ● TradingView Pro + Direct Binance Futures WebSocket (`wss://fstream.binance.com`) — 0% Bot Load
            </div>
        </div>
        """, unsafe_allow_html=True)

tv_clean_sym = active_chart_sym.split(":")[0].replace("/", "")
tv_interval  = "1" if active_tf == "1m" else ("5" if active_tf == "5m" else ("15" if active_tf == "15m" else "60"))
ws_sym_lower = tv_clean_sym.lower()
pos_entry_js = float(active_pos_info.get("entry_price", 0) or 0)
pos_tp_js    = float(active_pos_info.get("tp", 0) or 0)
pos_sl_js    = float(active_pos_info.get("sl", 0) or 0)

# Pre-load initial candles via Python so charts ALWAYS render immediately even if ISP blocks fapi.binance.com or s.tradingview.com in browser
df_top_candles = fetch_ohlcv(active_chart_sym, active_tf, limit=120)
initial_bars_js = "[]"
initial_last_p  = 0.0
initial_box_h   = 0.0
initial_box_l   = 0.0
if not df_top_candles.empty:
    bars_list = []
    for _, r in df_top_candles.iterrows():
        bars_list.append({
            "time": int(r['ts'].timestamp()),
            "open": float(r['open']),
            "high": float(r['high']),
            "low": float(r['low']),
            "close": float(r['close']),
            "vol": float(r['vol'])
        })
    initial_bars_js = json.dumps(bars_list)
    initial_last_p  = float(df_top_candles['close'].iloc[-1])
    if len(df_top_candles) >= 30:
        initial_box_h = float(df_top_candles['high'].iloc[-31:-1].max())
        initial_box_l = float(df_top_candles['low'].iloc[-31:-1].min())

tv_col, bin_col = st.columns([5.3, 4.7])

with tv_col:
    tv_mode = st.radio(
        "1. LEFT TERMINAL ENGINE",
        ["⚡ Local TradingView Pro Engine (VWAP + 30m Range Box — Never Blocked)", "🌐 TradingView Cloud Embed (s.tradingview.com)"],
        horizontal=True, label_visibility="collapsed", key="tv_engine_mode"
    )
    if "Cloud" in tv_mode:
        components.html(f"""
        <div style="border-radius:12px;overflow:hidden;border:1px solid rgba(255,255,255,0.08);background:#0b0e14;">
          <div id="tv_top_pro" style="height:450px;"></div>
          <script type="text/javascript" src="https://s3.tradingview.com/tv.js"></script>
          <script type="text/javascript">
            new TradingView.widget({{
              "autosize": true,
              "symbol": "BINANCE:{tv_clean_sym}.P",
              "interval": "{tv_interval}",
              "timezone": "Etc/UTC",
              "theme": "dark",
              "style": "1",
              "locale": "en",
              "toolbar_bg": "#0b0e14",
              "enable_publishing": false,
              "hide_top_toolbar": false,
              "hide_side_toolbar": false,
              "allow_symbol_change": true,
              "studies": ["VWAP@tv-basicstudies"],
              "container_id": "tv_top_pro"
            }});
          </script>
        </div>
        """, height=465)
    else:
        fig_left = build_candle_chart(
            df_top_candles, active_chart_sym,
            entry=pos_entry_js if pos_entry_js > 0 else None,
            tp=pos_tp_js if pos_tp_js > 0 else None,
            sl=pos_sl_js if pos_sl_js > 0 else None
        )
        fig_left.update_layout(height=450)
        st.plotly_chart(fig_left, width="stretch", config={"displayModeBar": True})

with bin_col:
    st.markdown("<div class='sec-label'>2. Binance Live WebSocket Klines + Order Book & Tape</div>", unsafe_allow_html=True)
    components.html(f"""
    <!DOCTYPE html>
    <html>
    <head>
      <script src="https://unpkg.com/lightweight-charts@4.1.1/dist/lightweight-charts.standalone.production.js"></script>
      <style>
        body {{ margin:0; padding:0; background:#0b0e14; color:#f0f2f5; font-family:'JetBrains Mono', monospace; overflow:hidden; }}
        .wrap {{ border:1px solid rgba(255,255,255,0.08); border-radius:12px; padding:10px; background:#0b0e14; height:440px; display:flex; flex-direction:column; }}
        .hdr {{ display:flex; justify-content:space-between; align-items:center; padding-bottom:8px; border-bottom:1px solid rgba(255,255,255,0.06); margin-bottom:6px; }}
        .sym {{ font-size:13px; font-weight:700; color:#00e5ff; }}
        .prc {{ font-size:16px; font-weight:800; color:#00ffa3; }}
        .obi-bar {{ height:6px; background:rgba(255,68,85,0.4); border-radius:3px; overflow:hidden; margin:4px 0 8px 0; }}
        .obi-fill {{ height:100%; background:#00ffa3; width:50%; transition:width 0.25s ease; }}
        #bchart {{ flex:1; width:100%; min-height:290px; }}
        .tape {{ height:72px; overflow:hidden; font-size:10.5px; border-top:1px solid rgba(255,255,255,0.06); padding-top:6px; display:grid; grid-template-columns: 1fr 1fr; gap:10px; }}
        .t-row {{ display:flex; justify-content:space-between; line-height:1.45; }}
      </style>
    </head>
    <body>
      <div class="wrap">
        <div class="hdr">
          <div>
            <span class="sym">BINANCE FUTURES WS // {tv_clean_sym} ({active_tf})</span>
            <div style="font-size:9.5px;color:#94a3b8;" id="ob_txt">Connecting to fstream.binance.com...</div>
          </div>
          <div class="prc" id="live_p">${initial_last_p:,.6g}</div>
        </div>
        <div class="obi-bar"><div class="obi-fill" id="obi_fill"></div></div>
        <div id="bchart"></div>
        <div class="tape">
          <div>
            <div style="font-size:9px;color:#94a3b8;margin-bottom:2px;">TOP BIDS / ASKS (LIVE DEPTH)</div>
            <div id="depth_box"></div>
          </div>
          <div>
            <div style="font-size:9px;color:#94a3b8;margin-bottom:2px;">LIVE AGGTRADE TAPE</div>
            <div id="tape_box"></div>
          </div>
        </div>
      </div>

      <script>
        const symUpper = "{tv_clean_sym}";
        const symLower = "{ws_sym_lower}";
        const tf = "{active_tf}";
        const entryPrice = {pos_entry_js};
        const tpPrice = {pos_tp_js};
        const slPrice = {pos_sl_js};
        const boxHigh = {initial_box_h};
        const boxLow  = {initial_box_l};
        const seedBars = {initial_bars_js};

        const container = document.getElementById('bchart');
        const chart = LightweightCharts.createChart(container, {{
          layout: {{ background: {{ type: 'solid', color: '#0b0e14' }}, textColor: '#94a3b8', fontSize: 10 }},
          grid: {{ vertLines: {{ color: 'rgba(255,255,255,0.03)' }}, horzLines: {{ color: 'rgba(255,255,255,0.03)' }} }},
          timeScale: {{ timeVisible: true, secondsVisible: false }},
          rightPriceScale: {{ borderColor: 'rgba(255,255,255,0.08)' }}
        }});

        const candleSeries = chart.addCandlestickSeries({{
          upColor: '#00ffa3', downColor: '#ff4455',
          borderUpColor: '#00ffa3', borderDownColor: '#ff4455',
          wickUpColor: '#00ffa3', wickDownColor: '#ff4455'
        }});

        // Load Python-seeded historical candles immediately (guaranteed to render even if browser REST fetch is blocked!)
        if (seedBars && seedBars.length > 0) {{
          candleSeries.setData(seedBars);
          chart.timeScale().fitContent();
        }}

        if (boxHigh > 0 && boxLow > 0) {{
          candleSeries.createPriceLine({{ price: boxHigh, color: 'rgba(0,229,255,0.45)', lineWidth: 1, lineStyle: 2, axisLabelVisible: true, title: '30m HIGH' }});
          candleSeries.createPriceLine({{ price: boxLow,  color: 'rgba(0,229,255,0.45)', lineWidth: 1, lineStyle: 2, axisLabelVisible: true, title: '30m LOW' }});
        }}
        if (entryPrice > 0) {{
          candleSeries.createPriceLine({{ price: entryPrice, color: '#ffd166', lineWidth: 2, lineStyle: 2, axisLabelVisible: true, title: 'ENTRY' }});
        }}
        if (tpPrice > 0) {{
          candleSeries.createPriceLine({{ price: tpPrice, color: '#00ffa3', lineWidth: 2, lineStyle: 1, axisLabelVisible: true, title: 'TP' }});
        }}
        if (slPrice > 0) {{
          candleSeries.createPriceLine({{ price: slPrice, color: '#ff4455', lineWidth: 2, lineStyle: 1, axisLabelVisible: true, title: 'SL' }});
        }}

        // Subscribe to real-time Binance Futures WebSocket multiplex stream (Klines + Depth5 + AggTrade)
        const ws = new WebSocket(`wss://fstream.binance.com/stream?streams=${{symLower}}@kline_${{tf}}/${{symLower}}@depth5@100ms/${{symLower}}@aggTrade`);
        const trades = [];

        ws.onmessage = (evt) => {{
          const msg = JSON.parse(evt.data);
          if (!msg || !msg.data) return;
          const stream = msg.stream;
          const d = msg.data;

          if (stream.includes('@kline_')) {{
            const k = d.k;
            const c = parseFloat(k.c);
            candleSeries.update({{
              time: Math.floor(k.t / 1000),
              open: parseFloat(k.o),
              high: parseFloat(k.h),
              low: parseFloat(k.l),
              close: c
            }});
            const el = document.getElementById('live_p');
            el.innerText = '$' + c;
            el.style.color = c >= parseFloat(k.o) ? '#00ffa3' : '#ff4455';
          }} else if (stream.includes('@depth5')) {{
            let bidVol = 0, askVol = 0;
            (d.b || []).forEach(b => bidVol += parseFloat(b[0]) * parseFloat(b[1]));
            (d.a || []).forEach(a => askVol += parseFloat(a[0]) * parseFloat(a[1]));
            const tot = bidVol + askVol + 1e-9;
            const bidPct = (bidVol / tot) * 100;
            const obi = ((bidVol - askVol) / tot).toFixed(2);
            document.getElementById('obi_fill').style.width = bidPct.toFixed(1) + '%';
            document.getElementById('ob_txt').innerText = `Live OBI: ${{obi}} | Bids: ${{bidPct.toFixed(0)}}% vs Asks: ${{(100-bidPct).toFixed(0)}}%`;
            const topBid = d.b && d.b[0] ? `${{parseFloat(d.b[0][0])}} (${{parseFloat(d.b[0][1]).toFixed(1)}})` : '--';
            const topAsk = d.a && d.a[0] ? `${{parseFloat(d.a[0][0])}} (${{parseFloat(d.a[0][1]).toFixed(1)}})` : '--';
            document.getElementById('depth_box').innerHTML =
              `<div class="t-row"><span style="color:#00ffa3">BID: ${{topBid}}</span></div>` +
              `<div class="t-row"><span style="color:#ff4455">ASK: ${{topAsk}}</span></div>`;
          }} else if (stream.includes('@aggTrade')) {{
            const p = parseFloat(d.p);
            const q = parseFloat(d.q);
            const isSell = d.m;
            trades.unshift(`<div class="t-row"><span style="color:${{isSell ? '#ff4455' : '#00ffa3'}}">${{isSell ? 'SELL' : 'BUY'}} ${{p}}</span><span>${{q.toFixed(2)}}</span></div>`);
            if (trades.length > 3) trades.pop();
            document.getElementById('tape_box').innerHTML = trades.join('');
          }}
        }};
      </script>
    </body>
    </html>
    """, height=475)

# ─────────────────────────────────────────────────────────────────────────────
# TABS: SOVEREIGN GRID (POSITION MANAGEMENT, TERMINAL CHART, HISTORY, INTELLIGENCE, COMMAND BRIDGE)
# ─────────────────────────────────────────────────────────────────────────────
tab_pos, tab_chart, tab_hist, tab_intel, tab_cmd = st.tabs([
    f"🔥 ACTIVE POSITION MANAGEMENT ({len(open_positions)})",
    "📈 30m RANGE BOX & BOT OVERLAY",
    f"📜 TRADE LEDGER ({total_tr})",
    "🧠 GOLDEN ERA INTELLIGENCE & COIN MATRIX",
    "📡 REMOTE COMMAND & GUARDIAN BRIDGE"
])

# ═════════════════════════════════════════════════════════════════════════════
# TAB 1: ACTIVE POSITION MANAGEMENT (WITH TRADINGVIEW EMBED, TP/SL LIMITS, ATOMIC UPDATE & TERMINATE)
# ═════════════════════════════════════════════════════════════════════════════
with tab_pos:
    st.markdown("<div class='sec-label'>Active Positions — Interactive TP/SL Control & One-Click Termination</div>", unsafe_allow_html=True)

    if open_positions:
        for i, (symbol, pos) in enumerate(list(open_positions.items())):
            side       = pos.get("side", "BUY")
            entry      = float(pos.get("entry_price", 0))
            curr_p     = float(pos.get("current_price", entry))
            tp_val     = float(pos.get("tp", 0))
            sl_val     = float(pos.get("sl", 0))
            qty        = float(pos.get("qty", 0))
            notional   = float(pos.get("notional", qty * entry))
            lev        = int(pos.get("leverage", cfg.get("leverage", 5)))
            upnl       = float(pos.get("unrealized_pnl", 0.0))
            margin     = max(notional / max(lev, 1), 1e-6)
            roi_pct    = (upnl / margin) * 100.0
            be_locked  = pos.get("breakeven_locked", False)
            trail_act  = pos.get("trailing_active", False)

            side_color = "var(--accent-emerald)" if side == "BUY" else "var(--accent-red)"
            pnl_color  = "var(--accent-emerald)" if upnl >= 0 else "var(--accent-red)"
            tv_symbol  = f"BINANCE:{symbol.replace('/USDT:USDT', 'USDT').replace('/', '')}.P"

            status_badges = []
            if be_locked:
                status_badges.append("🛡️ BREAKEVEN LOCKED")
            if trail_act:
                status_badges.append("🚀 TRAILING ACTIVE")
            badge_str = " · ".join(status_badges) if status_badges else "⚡ MONITORING TP/SL"

            st.markdown(f"""
            <div class='bento-card' style='padding: 0; border-left: 3px solid {side_color}; overflow: hidden; margin-bottom: 12px;'>
                <div style='padding: 14px 18px; border-bottom: 1px solid var(--obsidian-border); display: flex; justify-content: space-between; align-items: center;'>
                    <div>
                        <div class='metric-label' style='margin-bottom: 2px; font-size: 10px;'>{symbol} // {lev}x LEVERAGE // {badge_str}</div>
                        <div style='color:{side_color}; font-weight: 800; font-size: 18px;'>{side} POSITION &nbsp;<span style='font-size:12px; color:var(--text-dim); font-family:JetBrains Mono;'>Notional: ${notional:.2f}</span></div>
                    </div>
                    <div style='text-align: right;'>
                        <div class='metric-label' style='font-size: 10px;'>Unrealized PnL</div>
                        <div style='color: {pnl_color}; font-weight: 800; font-size: 18px;'>{upnl:+,.3f} USD ({roi_pct:+,.2f}% ROI)</div>
                    </div>
                </div>
                <div style='height: 240px;'>
                    <iframe
                        src="https://s.tradingview.com/widgetembed/?frameElementId=tv_{i}&symbol={tv_symbol}&interval=1&hidesidetoolbar=1&hidetoptoolbar=1&symboledit=0&saveimage=0&toolbarbg=0e1218&studies=[]&theme=dark&style=1&timezone=Etc%2FUTC"
                        width="100%" height="100%" frameborder="0" allowtransparency="true" scrolling="no" allowfullscreen>
                    </iframe>
                </div>
                <div style='padding: 12px 18px; display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; background: rgba(255,255,255,0.015);'>
                    <div><div class='metric-label' style='font-size: 9px;'>Entry Price</div><div style='font-size: 13px; color: var(--accent-gold); font-weight: 700; font-family:JetBrains Mono;'>{entry:,.6g}</div></div>
                    <div><div class='metric-label' style='font-size: 9px;'>Current Mark</div><div style='font-size: 13px; color: var(--accent-cyan); font-weight: 700; font-family:JetBrains Mono;'>{curr_p:,.6g}</div></div>
                    <div><div class='metric-label' style='font-size: 9px;'>Take Profit (TP)</div><div style='font-size: 13px; color: var(--accent-emerald); font-weight: 700; font-family:JetBrains Mono;'>{tp_val:,.6g}</div></div>
                    <div><div class='metric-label' style='font-size: 9px;'>Stop Loss (SL)</div><div style='font-size: 13px; color: var(--accent-red); font-weight: 700; font-family:JetBrains Mono;'>{sl_val:,.6g}</div></div>
                </div>
            </div>
            """, unsafe_allow_html=True)

            # INTERACTIVE CONTROLS ROW (TERMINATE / EDIT TP / EDIT SL / ATOMIC UPDATE)
            c1, c2, c3, c4 = st.columns([1.1, 1.2, 1.2, 1.2])
            with c1:
                st.markdown("<div style='height:26px;'></div>", unsafe_allow_html=True)
                if st.button(f"🚨 TERMINATE {symbol.split('/')[0]}", key=f"close_btn_{symbol}_{i}", width="stretch"):
                    send_bot_command({"action": "CLOSE_POSITION", "symbol": symbol})
                    st.success(f"Closing {symbol} at market!")
                    time.sleep(0.8)
                    st.rerun()
            with c2:
                new_tp = st.number_input("LIMIT TP", value=float(tp_val), key=f"tp_in_{symbol}_{i}", format="%.6f")
            with c3:
                new_sl = st.number_input("STOP SL", value=float(sl_val), key=f"sl_in_{symbol}_{i}", format="%.6f")
            with c4:
                st.markdown("<div style='height:26px;'></div>", unsafe_allow_html=True)
                if st.button("🛰️ ATOMIC UPDATE TP/SL", key=f"upd_btn_{symbol}_{i}", width="stretch"):
                    send_bot_command({
                        "action": "UPDATE_TPSL",
                        "symbol": symbol,
                        "side": side,
                        "tp": float(new_tp),
                        "sl": float(new_sl)
                    })
                    st.success(f"Updated TP/SL on {symbol}!")
                    time.sleep(0.6)
                    st.rerun()
            st.markdown("<hr style='border-color:rgba(255,255,255,0.05); margin: 18px 0;'>", unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class='bento-card' style='padding: 55px; text-align:center; color:var(--text-dim);'>
            <div style='font-size:32px; margin-bottom:10px;'>🛰️</div>
            <div style='font-family:JetBrains Mono; font-size:13px; color:var(--text-main);'>AWAITING GOLDEN ERA SIGNAL // NO OPEN POSITIONS</div>
            <div style='font-size:12px; margin-top:6px;'>Scanning 19 proven coins for MTF Trend + 30m Range Box Sweep/Breakout + Order Book Imbalance. Or open a position manually from the left sidebar!</div>
        </div>
        """, unsafe_allow_html=True)

    # Always show Equity Curve + Live Log Stream underneath active positions
    eq_col, stream_col = st.columns([5.5, 4.5])
    with eq_col:
        st.markdown("<div class='sec-label'>Compounding Equity Curve</div>", unsafe_allow_html=True)
        st.plotly_chart(build_equity_curve(trades, initial), width="stretch", config={"displayModeBar": False})
    with stream_col:
        st.markdown("<div class='sec-label'>Live Execution Streamer</div>", unsafe_allow_html=True)
        colored = []
        for line in log_text.splitlines()[-45:]:
            if "WIN" in line:
                colored.append(f'<span style="color:#00ffa3">{line}</span>')
            elif "LOSS" in line:
                colored.append(f'<span style="color:#ff4455">{line}</span>')
            elif "STRIKE" in line or "ENTRY" in line or "ATOMIC" in line or "TERMINATE" in line:
                colored.append(f'<span style="color:#ffd166">{line}</span>')
            else:
                colored.append(f'<span style="color:#94a3b8">{line}</span>')
        st.markdown(f"<div class='log-box' style='height:175px;'>{'<br>'.join(colored)}</div>", unsafe_allow_html=True)


# ═════════════════════════════════════════════════════════════════════════════
# TAB 2: LIVE TERMINAL & 30-MINUTE HIGH/LOW RANGE BOX
# ═════════════════════════════════════════════════════════════════════════════
with tab_chart:
    col_l, col_r = st.columns([6.8, 3.2])
    all_syms = list(open_positions.keys()) + [s for s in TOP_PERFORMING_COINS if s not in open_positions]

    with col_l:
        st.markdown("<div class='sec-label'>30-Minute Range Box + TP/SL Candlestick Visualizer</div>", unsafe_allow_html=True)
        c_sym, c_tf = st.columns([3, 2])
        with c_sym:
            chart_sym = st.selectbox("Select Symbol", all_syms, label_visibility="collapsed", key="chart_sym_sel")
        with c_tf:
            tf_sel = st.radio("Timeframe", ["1m", "5m", "15m", "1h"], horizontal=True, label_visibility="collapsed", key="tf_sel")

        df_candles = fetch_ohlcv(chart_sym, tf_sel, limit=90)
        pos_info   = open_positions.get(chart_sym, {})
        fig_c = build_candle_chart(
            df_candles, chart_sym,
            entry=pos_info.get("entry_price"),
            tp=pos_info.get("tp"),
            sl=pos_info.get("sl")
        )
        st.plotly_chart(fig_c, width="stretch", config={"displayModeBar": False})

        tv_sym = chart_sym.split(":")[0].replace("/", "")
        components.html(f"""
        <div style="border-radius:12px;overflow:hidden;border:1px solid rgba(255,255,255,0.08);">
          <div id="tv_main" style="height:420px;"></div>
          <script type="text/javascript" src="https://s3.tradingview.com/tv.js"></script>
          <script type="text/javascript">
            new TradingView.widget({{
              "autosize": true,
              "symbol": "BINANCE:{tv_sym}.P",
              "interval": "{'1' if tf_sel=='1m' else '5' if tf_sel=='5m' else '15' if tf_sel=='15m' else '60'}",
              "timezone": "Etc/UTC",
              "theme": "dark",
              "style": "1",
              "locale": "en",
              "toolbar_bg": "#0e1218",
              "enable_publishing": false,
              "hide_side_toolbar": false,
              "allow_symbol_change": true,
              "container_id": "tv_main"
            }});
          </script>
        </div>
        """, height=435)

    with col_r:
        st.markdown("<div class='sec-label'>Neural Execution Stream</div>", unsafe_allow_html=True)
        st.markdown(f"<div class='log-box' style='height:780px;'>{log_text}</div>", unsafe_allow_html=True)


# ═════════════════════════════════════════════════════════════════════════════
# TAB 3: TRADE LEDGER
# ═════════════════════════════════════════════════════════════════════════════
with tab_hist:
    st.markdown("<div class='sec-label'>Historical Execution Ledger (With Real Fee Attribution)</div>", unsafe_allow_html=True)
    if trades:
        df_t = pd.DataFrame(reversed(trades))
        st.dataframe(df_t, width="stretch", height=520)
    else:
        st.info("No completed trades recorded yet.")


# ═════════════════════════════════════════════════════════════════════════════
# TAB 4: GOLDEN ERA INTELLIGENCE & PER-COIN PERFORMANCE MATRIX
# ═════════════════════════════════════════════════════════════════════════════
with tab_intel:
    st.markdown("<div class='sec-label'>Active Golden Era Protections</div>", unsafe_allow_html=True)
    g1, g2, g3, g4 = st.columns(4)
    g1.markdown("<div class='bento-card'><div class='metric-label'>Trend & Fair Value</div><div style='font-weight:700; color:var(--accent-emerald);'>Rolling VWAP + SMA 20/40</div><div style='font-size:11px; color:var(--text-dim); margin-top:4px;'>Blocks counter-trend knife catching</div></div>", unsafe_allow_html=True)
    g2.markdown("<div class='bento-card'><div class='metric-label'>30m High/Low Box</div><div style='font-weight:700; color:var(--accent-cyan);'>PDH/PDL Sweep + Anti-Trap</div><div style='font-size:11px; color:var(--text-dim); margin-top:4px;'>Blocks top-of-box bull traps unless Ask Vacuum</div></div>", unsafe_allow_html=True)
    g3.markdown("<div class='bento-card'><div class='metric-label'>Microstructure Trigger</div><div style='font-weight:700; color:var(--accent-gold);'>CVD + Live Order Book OBI</div><div style='font-size:11px; color:var(--text-dim); margin-top:4px;'>Top 15 bid/ask USD wall imbalance</div></div>", unsafe_allow_html=True)
    g4.markdown("<div class='bento-card'><div class='metric-label'>Dynamic Risk Engine</div><div style='font-weight:700; color:var(--accent-purple);'>ATR(14) TP/SL + Breakeven Lock</div><div style='font-size:11px; color:var(--text-dim); margin-top:4px;'>+0.4% BE lock, +0.5% trail, 0.08% fee accounting</div></div>", unsafe_allow_html=True)

    if trades:
        st.markdown("<div class='sec-label' style='margin-top:16px;'>Per-Coin Profitability Matrix</div>", unsafe_allow_html=True)
        c_map = {}
        for t in trades:
            s = t.get("symbol", "UNKNOWN")
            c_map.setdefault(s, {"Asset": s, "Trades": 0, "Wins": 0, "Losses": 0, "Net PnL ($)": 0.0})
            c_map[s]["Trades"] += 1
            if t.get("result") == "WIN":
                c_map[s]["Wins"] += 1
            else:
                c_map[s]["Losses"] += 1
            c_map[s]["Net PnL ($)"] = round(c_map[s]["Net PnL ($)"] + float(t.get("pnl", 0)), 4)
        for s, d in c_map.items():
            d["Win Rate (%)"] = round((d["Wins"] / max(d["Trades"], 1)) * 100, 1)
        df_coins = pd.DataFrame(list(c_map.values())).sort_values("Net PnL ($)", ascending=False)
        st.dataframe(df_coins, width="stretch")


# ═════════════════════════════════════════════════════════════════════════════
# TAB 5: REMOTE COMMAND & GUARDIAN BRIDGE (ZERO ANTIGRAVITY QUOTA DAEMON)
# ═════════════════════════════════════════════════════════════════════════════
with tab_cmd:
    st.markdown("<div class='sec-label'>24/7 Local Autonomous Guardian & Telegram Command Console (Uses 0% Antigravity Quota)</div>", unsafe_allow_html=True)
    st.markdown("""
    <div class='bento-card'>
        <div style='font-size:13px; color:var(--text-main); line-height:1.6;'>
            <b>📱 Two-Way Telegram & Local Console Control:</b> Your <code>v18_autonomous_guardian.py</code> daemon runs 100% locally on your Mac (using zero Antigravity quota).
            You can send commands from your phone on Telegram or type them directly below:
            <br><span style='color:var(--accent-cyan); font-family:JetBrains Mono; font-size:11.5px;'>
            /status &nbsp;|&nbsp; /buy SOL &nbsp;|&nbsp; /sell PUMP &nbsp;|&nbsp; /close SOL &nbsp;|&nbsp; /close ALL &nbsp;|&nbsp; /risk 10 &nbsp;|&nbsp; /tune
            </span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    cmd_c1, cmd_c2 = st.columns([4, 1])
    with cmd_c1:
        cli_input = st.text_input("Direct Bot Command", placeholder="Type command e.g. /buy SOL or /close ALL or /tune", label_visibility="collapsed", key="cli_cmd_box")
    with cmd_c2:
        if st.button("📡 SEND COMMAND", width="stretch", key="send_cli_btn"):
            if cli_input.strip():
                import asyncio as _aio
                from v18_autonomous_guardian import SovereignAutonomousGuardianV18
                g_inst = SovereignAutonomousGuardianV18()
                _aio.run(g_inst.handle_command(cli_input.strip()))
                st.success(f"Executed: {cli_input.strip()}")
                time.sleep(0.6)
                st.rerun()

    st.markdown("<div class='sec-label' style='margin-top:14px;'>Guardian Autonomous Self-Healing & 30-Min Optimizer Log</div>", unsafe_allow_html=True)
    g_log_path = os.path.join(WORKSPACE, "v18_guardian.log")
    g_log_text = "Guardian initializing..."
    if os.path.exists(g_log_path):
        try:
            with open(g_log_path, "r") as gf:
                g_log_text = "".join(gf.readlines()[-50:])
        except Exception:
            pass
    st.markdown(f"<div class='log-box' style='height:260px;'>{g_log_text}</div>", unsafe_allow_html=True)

# Optional non-disruptive manual refresh trigger (keeps WebSockets alive without 5s reload flicker)
with st.sidebar:
    st.markdown("<br>", unsafe_allow_html=True)
    auto_poll = st.toggle("🔄 Auto-Sync Bot State (15s)", value=True, key="auto_poll_toggle")
    if st.button("🔄 Refresh Bot State Now", width="stretch"):
        st.rerun()

if auto_poll:
    time.sleep(15)
    st.rerun()
