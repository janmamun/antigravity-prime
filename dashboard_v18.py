import streamlit as st
import streamlit.components.v1 as components
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import json, os, time, ccxt, subprocess, psutil, html
from datetime import datetime
from trading_bot_v18 import TOP_PERFORMING_COINS, ALPHA_TIER_COINS, MAJOR_TIER_COINS

# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="x.ANTIGRAVITY // SOVEREIGN V18 QUANT TERMINAL",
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
LIVE_PRICES_F  = os.path.join(WORKSPACE, "v18_live_prices.json")

# ─────────────────────────────────────────────────────────────────────────────
# 2026 AWARD-WINNING DESIGN SYSTEM — LIQUID GLASS BENTO + CYBER-MINIMALISM
# Inspired by Hyperliquid Pro, Linear.app, Raycast, and Apple VisionOS
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&family=Inter:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600;700;800&display=swap');

:root {
    --void-bg: #05070B;
    --void-surface: rgba(12, 16, 24, 0.72);
    --void-surface-hover: rgba(18, 24, 36, 0.85);
    --glass-border: rgba(255, 255, 255, 0.08);
    --glass-highlight: rgba(255, 255, 255, 0.14);
    --neon-cyan: #00F0FF;
    --neon-emerald: #00FFA3;
    --neon-crimson: #FF3366;
    --neon-violet: #8B5CF6;
    --neon-gold: #F59E0B;
    --text-primary: #F8FAFC;
    --text-secondary: #94A3B8;
    --text-muted: #64748B;
}

/* Global Cosmic Void + Subtle Radial Mesh & Precision Grid */
html, body, [data-testid="stAppViewContainer"], .stApp {
    background-color: var(--void-bg) !important;
    background-image:
        radial-gradient(circle at 12% 8%, rgba(0, 240, 255, 0.065) 0%, transparent 38%),
        radial-gradient(circle at 88% 15%, rgba(139, 92, 246, 0.07) 0%, transparent 42%),
        radial-gradient(circle at 50% 92%, rgba(0, 255, 163, 0.04) 0%, transparent 45%),
        linear-gradient(rgba(255, 255, 255, 0.014) 1px, transparent 1px),
        linear-gradient(90deg, rgba(255, 255, 255, 0.014) 1px, transparent 1px) !important;
    background-size: 100% 100%, 100% 100%, 100% 100%, 36px 36px, 36px 36px !important;
    background-attachment: fixed !important;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    color: var(--text-primary);
}

/* Tighter padding & transparent header so sidebar expand toggle ALWAYS works! */
.block-container {
    padding-top: 1.4rem !important;
    padding-bottom: 2rem !important;
    max-width: 98% !important;
}
#MainMenu, footer, [data-testid="stToolbarActions"], [data-testid="stStatusWidget"], [data-testid="stDecoration"] {
    display: none !important;
}
[data-testid="stHeader"] {
    background: transparent !important;
    height: 2.5rem !important;
}
[data-testid="stExpandSidebarButton"] {
    visibility: visible !important;
    display: inline-flex !important;
    color: var(--neon-cyan) !important;
    background: rgba(14, 19, 30, 0.85) !important;
    border: 1px solid rgba(0, 240, 255, 0.35) !important;
    border-radius: 8px !important;
}

/* Custom Sleek Scrollbar */
::-webkit-scrollbar { width: 5px; height: 5px; }
::-webkit-scrollbar-track { background: #05070B; }
::-webkit-scrollbar-thumb { background: rgba(255,255,255,0.14); border-radius: 4px; }
::-webkit-scrollbar-thumb:hover { background: var(--neon-cyan); }

/* Sidebar Liquid Glass Styling */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, rgba(8, 11, 18, 0.96) 0%, rgba(5, 7, 11, 0.98) 100%) !important;
    border-right: 1px solid rgba(255, 255, 255, 0.08) !important;
    box-shadow: 10px 0 35px rgba(0, 0, 0, 0.65);
}

/* Animated Live Ticker Tape Banner */
.ticker-wrap {
    width: 100%;
    overflow: hidden;
    background: rgba(10, 14, 22, 0.82);
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    border: 1px solid var(--glass-border);
    border-radius: 10px;
    padding: 7px 14px;
    margin-bottom: 14px;
    display: flex;
    align-items: center;
    gap: 18px;
    box-shadow: 0 4px 20px rgba(0,0,0,0.4), inset 0 1px 0 rgba(255,255,255,0.05);
}
.ticker-badge {
    font-family: 'JetBrains Mono', monospace;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 0.12em;
    color: #05070B;
    background: linear-gradient(90deg, var(--neon-cyan), var(--neon-emerald));
    padding: 3px 9px;
    border-radius: 5px;
    white-space: nowrap;
    box-shadow: 0 0 14px rgba(0, 240, 255, 0.4);
}
.ticker-scroll {
    display: flex;
    gap: 22px;
    overflow-x: auto;
    white-space: nowrap;
    scrollbar-width: none;
    font-family: 'JetBrains Mono', monospace;
    font-size: 11.5px;
}
.ticker-scroll::-webkit-scrollbar { display: none; }
.t-item { display: inline-flex; align-items: center; gap: 6px; }
.t-sym { color: var(--text-secondary); font-weight: 600; }
.t-prc { color: var(--text-primary); font-weight: 700; font-variant-numeric: tabular-nums; }

/* Liquid Glass Bento Card 2.0 */
.bento-card {
    background: linear-gradient(145deg, rgba(16, 21, 32, 0.78) 0%, rgba(9, 12, 19, 0.88) 100%);
    backdrop-filter: blur(20px);
    -webkit-backdrop-filter: blur(20px);
    border: 1px solid var(--glass-border);
    border-top: 1px solid rgba(255, 255, 255, 0.12);
    border-radius: 16px;
    padding: 16px 20px;
    margin-bottom: 14px;
    transition: all 0.28s cubic-bezier(0.16, 1, 0.3, 1);
    box-shadow: 0 10px 30px -5px rgba(0, 0, 0, 0.55), inset 0 1px 0 0 rgba(255, 255, 255, 0.05);
    position: relative;
    overflow: hidden;
}
.bento-card:hover {
    border-color: rgba(0, 240, 255, 0.32);
    box-shadow: 0 14px 36px -5px rgba(0, 240, 255, 0.10), inset 0 1px 0 0 rgba(0, 240, 255, 0.2);
    transform: translateY(-1px);
}

/* Top Hero Bento Grid */
.hero-bento-grid {
    display: grid;
    grid-template-columns: 1.85fr 1fr 1.05fr 1fr 0.95fr;
    gap: 14px;
    margin-bottom: 18px;
}
@media (max-width: 1150px) {
    .hero-bento-grid { grid-template-columns: repeat(2, 1fr); }
}
.hero-tile {
    background: linear-gradient(155deg, rgba(17, 23, 35, 0.84) 0%, rgba(9, 12, 19, 0.92) 100%);
    backdrop-filter: blur(20px);
    border: 1px solid rgba(255, 255, 255, 0.075);
    border-top: 1px solid rgba(255, 255, 255, 0.14);
    border-radius: 16px;
    padding: 16px 18px;
    position: relative;
    overflow: hidden;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    box-shadow: 0 12px 32px rgba(0, 0, 0, 0.5);
    transition: all 0.25s ease;
}
.hero-tile:hover {
    border-color: rgba(0, 240, 255, 0.35);
    box-shadow: 0 12px 35px rgba(0, 240, 255, 0.1);
}
.hero-tile::before {
    content: "";
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
    background: linear-gradient(90deg, transparent, var(--neon-cyan), var(--neon-violet), transparent);
    opacity: 0.65;
}

/* Typography System */
.metric-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 10px;
    font-weight: 600;
    letter-spacing: 0.13em;
    color: var(--text-secondary);
    text-transform: uppercase;
    margin-bottom: 6px;
    display: flex;
    align-items: center;
    gap: 6px;
}
.metric-value-xl {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 38px;
    font-weight: 700;
    letter-spacing: -0.03em;
    line-height: 1.05;
    font-variant-numeric: tabular-nums;
    background: linear-gradient(180deg, #FFFFFF 0%, #CBD5E1 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.metric-value-lg {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 25px;
    font-weight: 700;
    letter-spacing: -0.02em;
    line-height: 1.15;
    font-variant-numeric: tabular-nums;
}
.pill-tag {
    font-family: 'JetBrains Mono', monospace;
    font-size: 9.5px;
    font-weight: 700;
    letter-spacing: 0.05em;
    padding: 3px 9px;
    border-radius: 999px;
    border: 1px solid rgba(0, 240, 255, 0.35);
    background: rgba(0, 240, 255, 0.08);
    color: var(--neon-cyan);
    display: inline-flex;
    align-items: center;
    gap: 5px;
    white-space: nowrap;
}

.sec-label {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 0.14em;
    color: #E2E8F0;
    text-transform: uppercase;
    margin-bottom: 12px;
    display: flex;
    align-items: center;
    gap: 8px;
}
.sec-label::before {
    content: "";
    display: inline-block;
    width: 8px;
    height: 8px;
    border-radius: 2px;
    background: linear-gradient(135deg, var(--neon-cyan), var(--neon-emerald));
    box-shadow: 0 0 10px var(--neon-cyan);
}

/* Futuristic Terminal Log Box */
.log-box {
    font-family: 'JetBrains Mono', monospace;
    font-size: 11.5px;
    background: linear-gradient(180deg, rgba(6, 9, 15, 0.95) 0%, rgba(4, 6, 10, 0.98) 100%);
    color: var(--neon-emerald);
    padding: 14px 16px;
    border-radius: 14px;
    height: 360px;
    overflow-y: scroll;
    border: 1px solid rgba(255, 255, 255, 0.08);
    box-shadow: inset 0 4px 20px rgba(0, 0, 0, 0.8);
    white-space: pre-wrap;
    line-height: 1.65;
}

/* Animated Status Beacon */
.pulse {
    width: 9px; height: 9px; border-radius: 50%;
    background: var(--neon-emerald);
    display: inline-block;
    box-shadow: 0 0 12px var(--neon-emerald);
    animation: pulse-ring 2s infinite;
}
.pulse-off { background: var(--text-muted); box-shadow: none; animation: none; }
@keyframes pulse-ring {
    0% { transform: scale(0.92); box-shadow: 0 0 0 0 rgba(0, 255, 163, 0.7); }
    70% { transform: scale(1); box-shadow: 0 0 0 8px rgba(0, 255, 163, 0); }
    100% { transform: scale(0.92); box-shadow: 0 0 0 0 rgba(0, 255, 163, 0); }
}

/* Futuristic Pill Tabs — Responsive Flex Wrap so it never clips at 1280px */
[data-testid="stTabs"] [data-baseweb="tab-list"] {
    background: rgba(11, 15, 23, 0.85);
    backdrop-filter: blur(14px);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 12px;
    padding: 5px 6px;
    gap: 5px;
    margin-bottom: 14px;
    display: flex;
    flex-wrap: wrap;
}
[data-testid="stTabs"] [data-baseweb="tab"] {
    border-radius: 8px !important;
    padding: 7px 13px !important;
    font-family: 'Space Grotesk', sans-serif !important;
    font-size: 11.5px !important;
    font-weight: 600 !important;
    letter-spacing: 0.05em !important;
    color: var(--text-secondary) !important;
    border: none !important;
    transition: all 0.2s ease !important;
    flex: 1 1 auto;
    justify-content: center;
}
[data-testid="stTabs"] [aria-selected="true"] {
    background: linear-gradient(135deg, rgba(0, 240, 255, 0.16) 0%, rgba(139, 92, 246, 0.16) 100%) !important;
    color: #FFFFFF !important;
    border: 1px solid rgba(0, 240, 255, 0.35) !important;
    box-shadow: 0 0 18px rgba(0, 240, 255, 0.15) !important;
}
[data-testid="stTabs"] [data-baseweb="tab-highlight"] { display: none !important; }

/* Buttons & Inputs */
[data-testid="stButton"] > button {
    background: linear-gradient(145deg, rgba(22, 29, 44, 0.85) 0%, rgba(13, 18, 28, 0.95) 100%) !important;
    border: 1px solid rgba(255, 255, 255, 0.1) !important;
    border-radius: 10px !important;
    font-family: 'JetBrains Mono', monospace !important;
    color: var(--text-primary) !important;
    font-size: 11.5px !important;
    letter-spacing: 0.07em !important;
    font-weight: 600 !important;
    padding: 0.45rem 0.9rem !important;
    transition: all 0.22s cubic-bezier(0.16, 1, 0.3, 1) !important;
    box-shadow: 0 4px 12px rgba(0, 0, 0, 0.35) !important;
}
[data-testid="stButton"] > button:hover {
    border-color: var(--neon-cyan) !important;
    box-shadow: 0 0 20px rgba(0, 240, 255, 0.25), inset 0 0 10px rgba(0, 240, 255, 0.08) !important;
    color: var(--neon-cyan) !important;
    transform: translateY(-1px) !important;
}

/* Position SL-to-TP Progress Track */
.range-track-wrap {
    padding: 10px 20px 14px;
    background: rgba(5, 7, 11, 0.45);
    border-top: 1px solid rgba(255, 255, 255, 0.05);
}
.range-track-labels {
    display: flex;
    justify-content: space-between;
    font-family: 'JetBrains Mono', monospace;
    font-size: 10px;
    margin-bottom: 5px;
}
.range-track-bar {
    height: 7px;
    border-radius: 999px;
    background: linear-gradient(90deg, rgba(255, 51, 102, 0.35) 0%, rgba(245, 158, 11, 0.35) 50%, rgba(0, 255, 163, 0.45) 100%);
    position: relative;
    overflow: visible;
}
.range-track-marker {
    position: absolute;
    top: -4px;
    width: 15px;
    height: 15px;
    border-radius: 50%;
    background: #FFFFFF;
    border: 3px solid var(--neon-cyan);
    box-shadow: 0 0 12px var(--neon-cyan);
    transform: translateX(-50%);
}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS & COMMAND QUEUE DISPATCHER
# ─────────────────────────────────────────────────────────────────────────────
def sanitize_log_html(text: str) -> str:
    """Escape HTML and replace $ with &#36; so Streamlit never parses $...$ as LaTeX math!"""
    return html.escape(text).replace("$", "&#36;")


def send_bot_command(cmd_dict):
    """Push an atomic command to v18_commands.json for the engine loop."""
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


def get_mac_battery_info():
    try:
        batt = psutil.sensors_battery()
        if batt is not None:
            pct = int(round(batt.percent))
            plugged = bool(batt.power_plugged)
            return pct, plugged
    except Exception:
        pass
    return 100, True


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


@st.cache_data(ttl=5)
def fetch_recent_trades(symbol: str, limit: int = 5):
    try:
        from dotenv import load_dotenv
        load_dotenv(os.path.join(WORKSPACE, ".env"))
        cfg = {'enableRateLimit': True, 'timeout': 4000, 'options': {'defaultType': 'future'}}
        proxy = os.getenv("BINANCE_PROXY")
        if proxy:
            cfg['proxies'] = {'http': proxy, 'https': proxy}
        ex = ccxt.binanceusdm(cfg)
        tr = ex.fetch_trades(symbol, limit=limit)
        out = []
        for t in reversed(tr[-limit:]):
            out.append({
                "side": str(t.get("side", "buy")).upper(),
                "price": float(t.get("price", 0)),
                "amount": float(t.get("amount", 0))
            })
        return out
    except Exception:
        return []


@st.cache_data(ttl=3)
def fetch_current_price(symbol: str):
    if os.path.exists(LIVE_PRICES_F):
        try:
            with open(LIVE_PRICES_F, "r") as f:
                lp = json.load(f)
            if symbol in lp and float(lp[symbol]) > 0:
                return float(lp[symbol])
        except Exception:
            pass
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

    if len(df) >= 30:
        box_h = float(df['high'].iloc[-31:-1].max())
        box_l = float(df['low'].iloc[-31:-1].min())
        fig.add_hrect(
            y0=box_l, y1=box_h,
            fillcolor="rgba(0, 240, 255, 0.045)",
            line_width=1, line_dash="dot", line_color="rgba(0, 240, 255, 0.35)",
            annotation_text="30M LIQUIDITY BOX",
            annotation_position="top left",
            annotation_font=dict(size=10, color="#00F0FF", family="JetBrains Mono")
        )

    fig.add_trace(go.Candlestick(
        x=df['ts'], open=df['open'], high=df['high'], low=df['low'], close=df['close'],
        increasing_line_color="#00FFA3", increasing_fillcolor="rgba(0, 255, 163, 0.85)",
        decreasing_line_color="#FF3366", decreasing_fillcolor="rgba(255, 51, 102, 0.85)",
        name="Price", line_width=1.1
    ))

    if len(df) >= 20:
        tp_series = (df['high'] + df['low'] + df['close']) / 3.0
        vwap_s = (tp_series * df['vol']).rolling(30, min_periods=5).sum() / (df['vol'].rolling(30, min_periods=5).sum() + 1e-9)
        sma20_s = df['close'].rolling(20, min_periods=5).mean()
        fig.add_trace(go.Scatter(
            x=df['ts'], y=vwap_s, mode='lines',
            line=dict(color='#00F0FF', width=1.8), name='VWAP(30)'
        ))
        fig.add_trace(go.Scatter(
            x=df['ts'], y=sma20_s, mode='lines',
            line=dict(color='#8B5CF6', width=1.4, dash='dot'), name='SMA(20)'
        ))

    if entry:
        fig.add_hline(y=entry, line_dash="dash", line_color="#F59E0B", line_width=1.6,
                      annotation_text=f" ENTRY {entry:,.6g} ", annotation_position="top left",
                      annotation_font=dict(color="#F59E0B", size=10, family="JetBrains Mono"))
    if tp:
        fig.add_hline(y=tp, line_dash="dot", line_color="#00FFA3", line_width=1.6,
                      annotation_text=f" TP {tp:,.6g} ", annotation_position="top left",
                      annotation_font=dict(color="#00FFA3", size=10, family="JetBrains Mono"))
    if sl:
        fig.add_hline(y=sl, line_dash="dot", line_color="#FF3366", line_width=1.6,
                      annotation_text=f" SL {sl:,.6g} ", annotation_position="bottom left",
                      annotation_font=dict(color="#FF3366", size=10, family="JetBrains Mono"))

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(10, 14, 22, 0.0)",
        plot_bgcolor="rgba(10, 14, 22, 0.45)",
        font=dict(family="JetBrains Mono, monospace", color="#94A3B8", size=10),
        margin=dict(l=8, r=70, t=28, b=18), height=370,
        xaxis=dict(showgrid=False, rangeslider_visible=False),
        yaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.035)", side="right", tickformat=".5g"),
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
    c = "#00FFA3" if caps[-1] >= initial else "#FF3366"
    y_min = min(caps) - 0.8
    y_max = max(caps) + 0.8
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=x, y=caps, mode="lines",
        line=dict(color=c, width=2.4, shape="spline", smoothing=0.35),
        fill="tozeroy",
        fillcolor=f"rgba({'0,255,163' if caps[-1]>=initial else '255,51,102'},0.09)",
        hovertemplate="Trade #%{x}<br>Net Equity: $%{y:.2f}<extra></extra>"
    ))
    fig.add_hline(y=initial, line_dash="dash", line_color="rgba(255,255,255,0.18)", line_width=1)
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(10, 14, 22, 0.0)",
        plot_bgcolor="rgba(10, 14, 22, 0.35)",
        font=dict(family="JetBrains Mono, monospace", color="#94A3B8", size=10),
        margin=dict(l=8, r=18, t=10, b=10), height=185,
        xaxis=dict(showgrid=False, showticklabels=False),
        yaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.04)", side="right", range=[y_min, y_max]),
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
live_prices    = load_json_safe(LIVE_PRICES_F, {})
log_text       = load_log(100)
running        = bot_running()
batt_pct, batt_plugged = get_mac_battery_info()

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
    batt_color = "#00FFA3" if (batt_plugged or batt_pct > 35) else ("#F59E0B" if batt_pct > 20 else "#FF3366")
    batt_icon  = "⚡ AC POWER" if batt_plugged else f"🔋 BATTERY {batt_pct}%"

    st.markdown(
        f'<div style="text-align:center; padding: 14px 10px 18px; border-bottom: 1px solid rgba(255,255,255,0.08); margin-bottom: 18px; background: radial-gradient(circle at 50% 0%, rgba(0,240,255,0.12), transparent 70%); border-radius: 14px;">'
        f'<div style="display:inline-flex; align-items:center; justify-content:center; width:64px; height:64px; border-radius:18px; background:linear-gradient(135deg, rgba(0,240,255,0.14), rgba(139,92,246,0.14)); border:1px solid rgba(0,240,255,0.35); box-shadow: 0 0 25px rgba(0,240,255,0.2);">'
        f'<span style="font-size: 34px;">🦅</span></div>'
        f'<div style="font-family:\'Space Grotesk\'; font-weight: 700; font-size: 16px; margin-top: 12px; letter-spacing: 0.06em; color:#FFFFFF;">x.ANTIGRAVITY <span style="color:var(--neon-cyan);">V18</span></div>'
        f'<div style="font-family:\'JetBrains Mono\'; font-size:9.5px; color:var(--text-secondary); margin-top:3px; letter-spacing:0.12em;">INSTITUTIONAL ORDER FLOW</div>'
        f'<div style="margin-top: 12px; display:flex; align-items:center; justify-content:center; gap:10px;">'
        f'<span style="display:inline-flex; align-items:center; gap:6px; padding:4px 10px; border-radius:999px; background:rgba(255,255,255,0.04); border:1px solid rgba(255,255,255,0.08);">'
        f'<span class="{pulse_cls}"></span>'
        f'<span style="font-family:\'JetBrains Mono\'; font-size:10px; font-weight:700; color:{"var(--neon-emerald)" if running else "var(--text-secondary)"};">{"ONLINE" if running else "STANDBY"}</span></span>'
        f'<span style="font-family:\'JetBrains Mono\'; font-size:10px; font-weight:700; color:{batt_color}; padding:4px 9px; border-radius:999px; background:rgba(255,255,255,0.04); border:1px solid rgba(255,255,255,0.08);">{batt_icon}</span>'
        f'</div></div>',
        unsafe_allow_html=True
    )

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

    st.markdown("<br><div class='sec-label'>Manual Trade Launcher</div>", unsafe_allow_html=True)
    with st.expander("⚡ Open New Trade (TP / SL)", expanded=True):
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
# LIVE FUTURISTIC TICKER TAPE BANNER (19 PROVEN COINS)
# ─────────────────────────────────────────────────────────────────────────────
if live_prices:
    ticker_items_html = []
    for sym, prc in live_prices.items():
        clean_s = sym.split("/")[0]
        is_open = sym in open_positions
        dot = '<span style="color:#00FFA3;">●</span>' if is_open else '<span style="color:#64748B;">·</span>'
        ticker_items_html.append(
            f'<span class="t-item">{dot}<span class="t-sym">{clean_s}</span><span class="t-prc">&#36;{float(prc):,.6g}</span></span>'
        )
    st.markdown(
        f'<div class="ticker-wrap"><span class="ticker-badge">LIVE BINANCE FEED</span>'
        f'<div class="ticker-scroll">{"".join(ticker_items_html)}</div></div>',
        unsafe_allow_html=True
    )

# ─────────────────────────────────────────────────────────────────────────────
# HERO BENTO GRID (5 LIQUID GLASS CARDS WITH SVG DONUT RINGS & PROGRESS BARS)
# Zero leading indentation so CommonMark never mistakes HTML for a code block!
# ─────────────────────────────────────────────────────────────────────────────
target_goal = 500.00
compounding_pct = min(100.0, max(2.5, ((live_equity - initial) / max(target_goal - initial, 1.0)) * 100.0))
net_total_pnl = total_pnl + unrealized_total
pnl_color_hex = "#00FFA3" if net_total_pnl >= 0 else "#FF3366"
wr_dash = round((wr / 100.0) * 113.1, 1)
max_pos = int(cfg.get('max_open_positions', 3))
open_cnt = len(open_positions)
exp_pct = min(100.0, (open_cnt / max(max_pos, 1)) * 100.0)
exp_dash = round((exp_pct / 100.0) * 113.1, 1)
mode_badge_txt = "🔥 LIVE BINANCE" if is_live_mode else "🧪 SIMULATED · 0.08% FEE"
roi_total_pct = ((live_equity - initial) / max(initial, 1)) * 100.0

hero_html = (
    f'<div class="hero-bento-grid">'
    # Tile 1
    f'<div class="hero-tile">'
    f'<div>'
    f'<div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:6px; gap:6px; flex-wrap:wrap;">'
    f'<span class="metric-label" style="margin-bottom:0;">Operational Capital</span>'
    f'<span class="pill-tag">{mode_badge_txt}</span>'
    f'</div>'
    f'<div style="display:flex; align-items:baseline; gap:10px; margin-top:4px;">'
    f'<div class="metric-value-xl">&#36;{live_equity:,.2f}</div>'
    f'<div style="font-family:\'JetBrains Mono\'; font-size:12px; font-weight:700; color:{pnl_color_hex};">{roi_total_pct:+.2f}%</div>'
    f'</div>'
    f'</div>'
    f'<div style="margin-top:12px;">'
    f'<div style="display:flex; justify-content:space-between; font-family:\'JetBrains Mono\'; font-size:9.5px; color:var(--text-secondary); margin-bottom:5px;">'
    f'<span>SEED: &#36;{initial:,.0f}</span>'
    f'<span style="color:var(--neon-cyan);">STAGE 1 TARGET: &#36;500</span>'
    f'</div>'
    f'<div style="background: rgba(255,255,255,0.06); height: 6px; border-radius: 999px; overflow: hidden;">'
    f'<div style="background: linear-gradient(90deg, #8B5CF6, #00F0FF, #00FFA3); width: {compounding_pct:.1f}%; height: 100%; box-shadow: 0 0 12px #00F0FF;"></div>'
    f'</div>'
    f'</div>'
    f'</div>'
    # Tile 2
    f'<div class="hero-tile">'
    f'<div>'
    f'<div class="metric-label">Session Peak High</div>'
    f'<div class="metric-value-lg" style="color:var(--neon-emerald);">&#36;{session_peak:,.2f}</div>'
    f'</div>'
    f'<div style="margin-top:10px; display:flex; align-items:center; justify-content:space-between; padding-top:8px; border-top:1px solid rgba(255,255,255,0.06);">'
    f'<span style="font-family:\'JetBrains Mono\'; font-size:10px; color:var(--text-secondary);">🛡️ 5% Drawdown Guard</span>'
    f'<span style="font-family:\'JetBrains Mono\'; font-size:10px; color:var(--neon-emerald); font-weight:700;">ARMED</span>'
    f'</div>'
    f'</div>'
    # Tile 3
    f'<div class="hero-tile">'
    f'<div>'
    f'<div class="metric-label">Net Total Profit / Loss</div>'
    f'<div class="metric-value-lg" style="color:{pnl_color_hex};">{net_total_pnl:+,.2f} <span style="font-size:13px; font-weight:500;">USD</span></div>'
    f'</div>'
    f'<div style="margin-top:10px; display:flex; justify-content:space-between; font-family:\'JetBrains Mono\'; font-size:10px; color:var(--text-secondary); padding-top:8px; border-top:1px solid rgba(255,255,255,0.06);">'
    f'<span>Open: <b style="color:{"#00FFA3" if unrealized_total>=0 else "#FF3366"};">{unrealized_total:+,.3f}</b></span>'
    f'<span>Fees: <b style="color:#F59E0B;">-&#36;{fees_paid:,.2f}</b></span>'
    f'</div>'
    f'</div>'
    # Tile 4
    f'<div class="hero-tile">'
    f'<div style="display:flex; justify-content:space-between; align-items:center;">'
    f'<div>'
    f'<div class="metric-label">Win Rate</div>'
    f'<div class="metric-value-lg" style="color:var(--neon-cyan);">{wr:.1f}%</div>'
    f'</div>'
    f'<svg width="44" height="44" viewBox="0 0 44 44">'
    f'<circle cx="22" cy="22" r="18" fill="none" stroke="rgba(255,255,255,0.08)" stroke-width="4"/>'
    f'<circle cx="22" cy="22" r="18" fill="none" stroke="#00F0FF" stroke-width="4" stroke-dasharray="{wr_dash} 113.1" stroke-linecap="round" transform="rotate(-90 22 22)"/>'
    f'</svg>'
    f'</div>'
    f'<div style="margin-top:8px; display:flex; justify-content:space-between; font-family:\'JetBrains Mono\'; font-size:10px; color:var(--text-secondary); padding-top:8px; border-top:1px solid rgba(255,255,255,0.06);">'
    f'<span><b style="color:#00FFA3;">{wins}W</b> / <b style="color:#FF3366;">{losses}L</b></span>'
    f'<span>{total_tr} Trades</span>'
    f'</div>'
    f'</div>'
    # Tile 5
    f'<div class="hero-tile">'
    f'<div style="display:flex; justify-content:space-between; align-items:center;">'
    f'<div>'
    f'<div class="metric-label">Active Slots</div>'
    f'<div class="metric-value-lg" style="color:var(--neon-gold);">{open_cnt} <span style="font-size:15px; color:var(--text-secondary);">/ {max_pos}</span></div>'
    f'</div>'
    f'<svg width="44" height="44" viewBox="0 0 44 44">'
    f'<circle cx="22" cy="22" r="18" fill="none" stroke="rgba(255,255,255,0.08)" stroke-width="4"/>'
    f'<circle cx="22" cy="22" r="18" fill="none" stroke="#F59E0B" stroke-width="4" stroke-dasharray="{exp_dash} 113.1" stroke-linecap="round" transform="rotate(-90 22 22)"/>'
    f'</svg>'
    f'</div>'
    f'<div style="margin-top:8px; display:flex; justify-content:space-between; font-family:\'JetBrains Mono\'; font-size:10px; color:var(--text-secondary); padding-top:8px; border-top:1px solid rgba(255,255,255,0.06);">'
    f'<span>{cfg.get("leverage", 5)}x Isolated</span>'
    f'<span style="color:#8B5CF6;">ATR Sized</span>'
    f'</div>'
    f'</div>'
    f'</div>'
)
st.markdown(hero_html, unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# ALWAYS-ON TOP WORKSPACE: LIVE TRADINGVIEW + BINANCE REAL-TIME WebSocket GRAPH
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
        st.markdown(
            f"<div class='bento-card' style='padding:10px 16px; margin-bottom:0; border-left:3px solid var(--neon-emerald);'>"
            f"<div class='metric-label' style='margin-bottom:3px;'>ACTIVE POSITION TELEMETRY // {active_chart_sym}</div>"
            f"<div style='font-family:JetBrains Mono; font-size:12px;'>"
            f"<b style='color:var(--neon-gold);'>ENTRY: {active_pos_info.get('entry_price',0):,.6g}</b> &nbsp;·&nbsp; "
            f"<b style='color:var(--neon-emerald);'>TP: {active_pos_info.get('tp',0):,.6g}</b> &nbsp;·&nbsp; "
            f"<b style='color:var(--neon-crimson);'>SL: {active_pos_info.get('sl',0):,.6g}</b>"
            f"</div></div>",
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            "<div class='bento-card' style='padding:10px 16px; margin-bottom:0;'>"
            "<div class='metric-label' style='margin-bottom:3px;'>ZERO-LATENCY MULTIPLEX STREAM</div>"
            "<div style='font-family:JetBrains Mono; font-size:11px; color:var(--neon-cyan);'>"
            "● Dual-Engine Quantum View + Direct Binance Futures WebSocket (wss://fstream.binance.com)"
            "</div></div>",
            unsafe_allow_html=True
        )

tv_clean_sym = active_chart_sym.split(":")[0].replace("/", "")
tv_interval  = "1" if active_tf == "1m" else ("5" if active_tf == "5m" else ("15" if active_tf == "15m" else "60"))
ws_sym_lower = tv_clean_sym.lower()
pos_entry_js = float(active_pos_info.get("entry_price", 0) or 0)
pos_tp_js    = float(active_pos_info.get("tp", 0) or 0)
pos_sl_js    = float(active_pos_info.get("sl", 0) or 0)

# Pre-load initial candles & recent aggTrades via Python so charts & tape ALWAYS render immediately
df_top_candles = fetch_ohlcv(active_chart_sym, active_tf, limit=120)
seed_trades_py = fetch_recent_trades(active_chart_sym, limit=3)
seed_trades_js = json.dumps(seed_trades_py)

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

# Dynamic decimal precision based on coin price so sub-dollar coins show 4-6 decimals on price scale!
if initial_last_p <= 0:
    price_prec = 4
elif initial_last_p < 0.01:
    price_prec = 6
elif initial_last_p < 1.0:
    price_prec = 5
elif initial_last_p < 50.0:
    price_prec = 4
elif initial_last_p < 1000.0:
    price_prec = 3
else:
    price_prec = 2
min_move_val = round(10 ** (-price_prec), price_prec)

tv_col, bin_col = st.columns([5.3, 4.7])

with tv_col:
    tv_mode = st.radio(
        "1. LEFT TERMINAL ENGINE",
        ["⚡ Quantum Local Pro Engine (VWAP + 30m Liquidity Box)", "🌐 TradingView Cloud Embed (s.tradingview.com)"],
        horizontal=True, label_visibility="collapsed", key="tv_engine_mode"
    )
    if "Cloud" in tv_mode:
        components.html(f"""
        <div style="border-radius:16px;overflow:hidden;border:1px solid rgba(255,255,255,0.08);background:#080B11;box-shadow:0 10px 30px rgba(0,0,0,0.5);">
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
              "toolbar_bg": "#080B11",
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
    st.markdown("<div class='sec-label'>Binance Futures WebSocket Klines + L2 Depth & AggTrade Tape</div>", unsafe_allow_html=True)
    components.html(f"""
    <!DOCTYPE html>
    <html>
    <head>
      <link href="https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@600;700&family=JetBrains+Mono:wght@400;600;700&display=swap" rel="stylesheet">
      <script src="https://unpkg.com/lightweight-charts@4.1.1/dist/lightweight-charts.standalone.production.js"></script>
      <style>
        body {{ margin:0; padding:0; background:transparent; color:#F8FAFC; font-family:'JetBrains Mono', monospace; overflow:hidden; }}
        .wrap {{
          border:1px solid rgba(255,255,255,0.08);
          border-top:1px solid rgba(255,255,255,0.15);
          border-radius:16px;
          padding:12px 14px;
          background:linear-gradient(155deg, rgba(16, 21, 32, 0.92) 0%, rgba(8, 11, 18, 0.96) 100%);
          height:436px;
          display:flex;
          flex-direction:column;
          box-shadow: 0 10px 30px rgba(0,0,0,0.5);
        }}
        .hdr {{ display:flex; justify-content:space-between; align-items:center; padding-bottom:8px; border-bottom:1px solid rgba(255,255,255,0.06); margin-bottom:6px; }}
        .sym {{ font-family:'Space Grotesk', sans-serif; font-size:13.5px; font-weight:700; color:#00F0FF; letter-spacing:0.04em; }}
        .prc {{ font-family:'Space Grotesk', sans-serif; font-size:18px; font-weight:700; color:#00FFA3; font-variant-numeric:tabular-nums; }}
        .obi-bar {{ height:6px; background:rgba(255,51,102,0.35); border-radius:999px; overflow:hidden; margin:4px 0 8px 0; }}
        .obi-fill {{ height:100%; background:linear-gradient(90deg, #00F0FF, #00FFA3); width:50%; transition:width 0.25s ease; box-shadow:0 0 10px #00FFA3; }}
        #bchart {{ flex:1; width:100%; min-height:282px; }}
        .tape {{ height:74px; overflow:hidden; font-size:10.5px; border-top:1px solid rgba(255,255,255,0.06); padding-top:7px; display:grid; grid-template-columns: 1fr 1fr; gap:12px; }}
        .t-row {{ display:flex; justify-content:space-between; line-height:1.5; font-variant-numeric:tabular-nums; }}
      </style>
    </head>
    <body>
      <div class="wrap">
        <div class="hdr">
          <div>
            <span class="sym">⚡ BINANCE WS // {tv_clean_sym} · {active_tf.upper()}</span>
            <div style="font-size:9.5px;color:#94A3B8;margin-top:2px;" id="ob_txt">Streaming wss://fstream.binance.com...</div>
          </div>
          <div class="prc" id="live_p">${initial_last_p:,.6g}</div>
        </div>
        <div class="obi-bar"><div class="obi-fill" id="obi_fill"></div></div>
        <div id="bchart"></div>
        <div class="tape">
          <div>
            <div style="font-size:9px;color:#64748B;letter-spacing:0.1em;margin-bottom:3px;">L2 ORDERBOOK WALLS</div>
            <div id="depth_box"></div>
          </div>
          <div>
            <div style="font-size:9px;color:#64748B;letter-spacing:0.1em;margin-bottom:3px;">LIVE AGGTRADE FLOW</div>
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
        const seedTrades = {seed_trades_js};
        const pricePrec = {price_prec};
        const minMoveVal = {min_move_val};

        const container = document.getElementById('bchart');
        const chart = LightweightCharts.createChart(container, {{
          layout: {{ background: {{ type: 'solid', color: 'transparent' }}, textColor: '#94A3B8', fontSize: 10, fontFamily: 'JetBrains Mono' }},
          grid: {{ vertLines: {{ color: 'rgba(255,255,255,0.025)' }}, horzLines: {{ color: 'rgba(255,255,255,0.025)' }} }},
          timeScale: {{ timeVisible: true, secondsVisible: false, borderColor: 'rgba(255,255,255,0.06)' }},
          rightPriceScale: {{ borderColor: 'rgba(255,255,255,0.06)' }}
        }});

        const candleSeries = chart.addCandlestickSeries({{
          upColor: '#00FFA3', downColor: '#FF3366',
          borderUpColor: '#00FFA3', borderDownColor: '#FF3366',
          wickUpColor: '#00FFA3', wickDownColor: '#FF3366',
          priceFormat: {{ type: 'price', precision: pricePrec, minMove: minMoveVal }}
        }});

        if (seedBars && seedBars.length > 0) {{
          candleSeries.setData(seedBars);
          chart.timeScale().fitContent();
        }}

        if (boxHigh > 0 && boxLow > 0) {{
          candleSeries.createPriceLine({{ price: boxHigh, color: 'rgba(0,240,255,0.45)', lineWidth: 1, lineStyle: 2, axisLabelVisible: true, title: '30m HIGH' }});
          candleSeries.createPriceLine({{ price: boxLow,  color: 'rgba(0,240,255,0.45)', lineWidth: 1, lineStyle: 2, axisLabelVisible: true, title: '30m LOW' }});
        }}
        if (entryPrice > 0) {{
          candleSeries.createPriceLine({{ price: entryPrice, color: '#F59E0B', lineWidth: 2, lineStyle: 2, axisLabelVisible: true, title: 'ENTRY' }});
        }}
        if (tpPrice > 0) {{
          candleSeries.createPriceLine({{ price: tpPrice, color: '#00FFA3', lineWidth: 2, lineStyle: 1, axisLabelVisible: true, title: 'TP' }});
        }}
        if (slPrice > 0) {{
          candleSeries.createPriceLine({{ price: slPrice, color: '#FF3366', lineWidth: 2, lineStyle: 1, axisLabelVisible: true, title: 'SL' }});
        }}

        const trades = [];
        if (seedTrades && seedTrades.length > 0) {{
          seedTrades.forEach(t => {{
            const isSell = t.side === 'SELL';
            trades.push(`<div class="t-row"><span style="color:${{isSell ? '#FF3366' : '#00FFA3'}}">${{t.side}} ${{t.price}}</span><span style="color:#94A3B8">${{Number(t.amount).toFixed(2)}}</span></div>`);
          }});
          document.getElementById('tape_box').innerHTML = trades.join('');
        }}

        const ws = new WebSocket(`wss://fstream.binance.com/stream?streams=${{symLower}}@kline_${{tf}}/${{symLower}}@depth5@100ms/${{symLower}}@aggTrade`);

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
            el.style.color = c >= parseFloat(k.o) ? '#00FFA3' : '#FF3366';
          }} else if (stream.includes('@depth5')) {{
            let bidVol = 0, askVol = 0;
            (d.b || []).forEach(b => bidVol += parseFloat(b[0]) * parseFloat(b[1]));
            (d.a || []).forEach(a => askVol += parseFloat(a[0]) * parseFloat(a[1]));
            const tot = bidVol + askVol + 1e-9;
            const bidPct = (bidVol / tot) * 100;
            const obi = ((bidVol - askVol) / tot).toFixed(2);
            document.getElementById('obi_fill').style.width = bidPct.toFixed(1) + '%';
            document.getElementById('ob_txt').innerText = `OBI: ${{obi}} · Bids ${{bidPct.toFixed(0)}}% / Asks ${{(100-bidPct).toFixed(0)}}%`;
            const topBid = d.b && d.b[0] ? `${{parseFloat(d.b[0][0])}} (${{parseFloat(d.b[0][1]).toFixed(1)}})` : '--';
            const topAsk = d.a && d.a[0] ? `${{parseFloat(d.a[0][0])}} (${{parseFloat(d.a[0][1]).toFixed(1)}})` : '--';
            document.getElementById('depth_box').innerHTML =
              `<div class="t-row"><span style="color:#00FFA3">BID ${{topBid}}</span></div>` +
              `<div class="t-row"><span style="color:#FF3366">ASK ${{topAsk}}</span></div>`;
          }} else if (stream.includes('@aggTrade')) {{
            const p = parseFloat(d.p);
            const q = parseFloat(d.q);
            const isSell = d.m;
            trades.unshift(`<div class="t-row"><span style="color:${{isSell ? '#FF3366' : '#00FFA3'}}">${{isSell ? 'SELL' : 'BUY'}} ${{p}}</span><span style="color:#94A3B8">${{q.toFixed(2)}}</span></div>`);
            if (trades.length > 3) trades.pop();
            document.getElementById('tape_box').innerHTML = trades.join('');
          }}
        }};
      </script>
    </body>
    </html>
    """, height=472)

# ─────────────────────────────────────────────────────────────────────────────
# TABS: SOVEREIGN BENTO WORKSPACE
# ─────────────────────────────────────────────────────────────────────────────
tab_pos, tab_chart, tab_hist, tab_intel, tab_cmd = st.tabs([
    f"🔥 ACTIVE POSITIONS ({len(open_positions)})",
    "📈 30M BOX & OVERLAY",
    f"📜 LEDGER ({total_tr})",
    "🧠 QUANT MATRIX",
    "📡 GUARDIAN & TELEGRAM"
])

# ═════════════════════════════════════════════════════════════════════════════
# TAB 1: ACTIVE POSITION MANAGEMENT (WITH SL-TO-TP VISUAL PROGRESS BAR & ATOMIC CONTROLS)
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
            tight_tr   = pos.get("tight_trail", False)

            side_color = "var(--neon-emerald)" if side == "BUY" else "var(--neon-crimson)"
            pnl_color  = "var(--neon-emerald)" if upnl >= 0 else "var(--neon-crimson)"
            tv_symbol  = f"BINANCE:{symbol.replace('/USDT:USDT', 'USDT').replace('/', '')}.P"

            if side == "BUY":
                span = max(tp_val - sl_val, 1e-9)
                prog_pct = min(100.0, max(0.0, ((curr_p - sl_val) / span) * 100.0))
            else:
                span = max(sl_val - tp_val, 1e-9)
                prog_pct = min(100.0, max(0.0, ((sl_val - curr_p) / span) * 100.0))

            status_badges = []
            if be_locked:
                status_badges.append("🛡️ +0.10% PROFIT FLOOR LOCKED")
            if trail_act:
                status_badges.append("🚀 TRAILING STOP ACTIVE")
            if tight_tr:
                status_badges.append("⏱️ 30M TIGHT TRAIL")
            badge_str = " · ".join(status_badges) if status_badges else "⚡ MONITORING ORDERFLOW TP/SL"

            pos_card_html = (
                f"<div class='bento-card' style='padding: 0; border-left: 4px solid {side_color}; overflow: hidden; margin-bottom: 12px;'>"
                f"<div style='padding: 15px 20px; border-bottom: 1px solid rgba(255,255,255,0.07); display: flex; justify-content: space-between; align-items: center; background: linear-gradient(90deg, rgba(255,255,255,0.02), transparent);'>"
                f"<div>"
                f"<div class='metric-label' style='margin-bottom: 3px; font-size: 10px; color:var(--neon-cyan);'>{symbol} // {lev}x ISOLATED // {badge_str}</div>"
                f"<div style='font-family:Space Grotesk; color:{side_color}; font-weight: 700; font-size: 20px;'>{side} POSITION &nbsp;<span style='font-size:12px; color:var(--text-secondary); font-family:JetBrains Mono;'>Notional: &#36;{notional:.2f}</span></div>"
                f"</div>"
                f"<div style='text-align: right;'>"
                f"<div class='metric-label' style='font-size: 10px; justify-content:flex-end;'>Unrealized Net PnL</div>"
                f"<div style='font-family:Space Grotesk; color: {pnl_color}; font-weight: 700; font-size: 21px;'>{upnl:+,.3f} USD <span style='font-size:13px;'>({roi_pct:+,.2f}% ROI)</span></div>"
                f"</div></div>"
                f"<div style='height: 235px;'>"
                f"<iframe src='https://s.tradingview.com/widgetembed/?frameElementId=tv_{i}&symbol={tv_symbol}&interval=1&hidesidetoolbar=1&hidetoptoolbar=1&symboledit=0&saveimage=0&toolbarbg=080b11&studies=[]&theme=dark&style=1&timezone=Etc%2FUTC' width='100%' height='100%' frameborder='0' allowtransparency='true' scrolling='no' allowfullscreen></iframe>"
                f"</div>"
                f"<div class='range-track-wrap'>"
                f"<div class='range-track-labels'>"
                f"<span style='color:var(--neon-crimson);'>SL: {sl_val:,.6g}</span>"
                f"<span style='color:var(--neon-gold);'>ENTRY: {entry:,.6g} · MARK: {curr_p:,.6g} ({prog_pct:.0f}% to TP)</span>"
                f"<span style='color:var(--neon-emerald);'>TP: {tp_val:,.6g}</span>"
                f"</div>"
                f"<div class='range-track-bar'><div class='range-track-marker' style='left: {prog_pct:.1f}%;'></div></div>"
                f"</div>"
                f"<div style='padding: 12px 20px; display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; background: rgba(255,255,255,0.018); border-top: 1px solid rgba(255,255,255,0.05);'>"
                f"<div><div class='metric-label' style='font-size: 9px;'>Entry Fill</div><div style='font-size: 13.5px; color: var(--neon-gold); font-weight: 700; font-family:JetBrains Mono;'>{entry:,.6g}</div></div>"
                f"<div><div class='metric-label' style='font-size: 9px;'>Live Mark</div><div style='font-size: 13.5px; color: var(--neon-cyan); font-weight: 700; font-family:JetBrains Mono;'>{curr_p:,.6g}</div></div>"
                f"<div><div class='metric-label' style='font-size: 9px;'>Take Profit (TP)</div><div style='font-size: 13.5px; color: var(--neon-emerald); font-weight: 700; font-family:JetBrains Mono;'>{tp_val:,.6g}</div></div>"
                f"<div><div class='metric-label' style='font-size: 9px;'>Stop Loss (SL)</div><div style='font-size: 13.5px; color: var(--neon-crimson); font-weight: 700; font-family:JetBrains Mono;'>{sl_val:,.6g}</div></div>"
                f"</div></div>"
            )
            st.markdown(pos_card_html, unsafe_allow_html=True)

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
            st.markdown("<hr style='border-color:rgba(255,255,255,0.06); margin: 18px 0;'>", unsafe_allow_html=True)
    else:
        st.markdown(
            "<div class='bento-card' style='padding: 55px; text-align:center; color:var(--text-secondary);'>"
            "<div style='font-size:36px; margin-bottom:10px;'>🛰️</div>"
            "<div style='font-family:Space Grotesk; font-weight:700; font-size:15px; color:var(--text-primary); letter-spacing:0.08em;'>AWAITING GOLDEN ERA SIGNAL // 0 ACTIVE POSITIONS</div>"
            "<div style='font-size:12px; margin-top:6px;'>Scanning 19 institutional pairs for MTF Trend + 30m Liquidity Sweep/Breakout + Order Book Imbalance.</div>"
            "</div>",
            unsafe_allow_html=True
        )

    eq_col, stream_col = st.columns([5.5, 4.5])
    with eq_col:
        st.markdown("<div class='sec-label'>Compounding Net Equity Curve</div>", unsafe_allow_html=True)
        st.plotly_chart(build_equity_curve(trades, initial), width="stretch", config={"displayModeBar": False})
    with stream_col:
        st.markdown("<div class='sec-label'>Live Neural Execution Streamer</div>", unsafe_allow_html=True)
        colored = []
        for raw_line in reversed(log_text.splitlines()[-45:]):
            line = sanitize_log_html(raw_line)
            if "WIN" in raw_line:
                colored.append(f'<span style="color:#00FFA3;font-weight:600;">{line}</span>')
            elif "LOSS" in raw_line:
                colored.append(f'<span style="color:#FF3366;font-weight:600;">{line}</span>')
            elif "STRIKE" in raw_line or "ENTRY" in raw_line or "ATOMIC" in raw_line or "TERMINATE" in raw_line:
                colored.append(f'<span style="color:#F59E0B;font-weight:600;">{line}</span>')
            else:
                colored.append(f'<span style="color:#94A3B8">{line}</span>')
        st.markdown(f"<div class='log-box' style='height:185px;'>{'<br>'.join(colored)}</div>", unsafe_allow_html=True)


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
        <div style="border-radius:16px;overflow:hidden;border:1px solid rgba(255,255,255,0.08);">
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
              "toolbar_bg": "#080b11",
              "enable_publishing": false,
              "hide_side_toolbar": false,
              "allow_symbol_change": true,
              "container_id": "tv_main"
            }});
          </script>
        </div>
        """, height=435)

    with col_r:
        st.markdown("<div class='sec-label'>Neural Execution Stream (Latest First)</div>", unsafe_allow_html=True)
        safe_lines = [sanitize_log_html(l) for l in reversed(log_text.splitlines()[-80:])]
        st.markdown(f"<div class='log-box' style='height:780px;'>{'<br>'.join(safe_lines)}</div>", unsafe_allow_html=True)


# ═════════════════════════════════════════════════════════════════════════════
# TAB 3: TRADE LEDGER (WITH FULL 6-DECIMAL PRECISION FOR SUB-CENT COINS)
# ═════════════════════════════════════════════════════════════════════════════
with tab_hist:
    st.markdown("<div class='sec-label'>Historical Execution Ledger (With Real 0.08% Fee Attribution)</div>", unsafe_allow_html=True)
    if trades:
        df_t = pd.DataFrame(reversed(trades))
        st.dataframe(
            df_t,
            width="stretch",
            height=520,
            column_config={
                "entry": st.column_config.NumberColumn("Entry Price", format="%.6f"),
                "exit": st.column_config.NumberColumn("Exit Price", format="%.6f"),
                "raw_pnl": st.column_config.NumberColumn("Raw PnL ($)", format="%+.4f"),
                "fee": st.column_config.NumberColumn("Binance Fee ($)", format="%.4f"),
                "pnl": st.column_config.NumberColumn("Net PnL ($)", format="%+.4f"),
            }
        )
    else:
        st.info("No completed trades recorded yet.")


# ═════════════════════════════════════════════════════════════════════════════
# TAB 4: GOLDEN ERA INTELLIGENCE & PER-COIN PERFORMANCE MATRIX
# ═════════════════════════════════════════════════════════════════════════════
with tab_intel:
    st.markdown("<div class='sec-label'>Active V18 Institutional Quantitative Guards</div>", unsafe_allow_html=True)
    g1, g2, g3, g4 = st.columns(4)
    g1.markdown(
        "<div class='bento-card'><div class='metric-label'>01 // Trend & Macro Filter</div>"
        "<div style='font-family:Space Grotesk; font-weight:700; font-size:15px; color:var(--neon-emerald);'>VWAP(30) + BTC 5m Regime</div>"
        "<div style='font-size:11.5px; color:var(--text-secondary); margin-top:6px; line-height:1.5;'>Blocks counter-trend sweeps when price is >0.6% from VWAP or BTC moves ±0.25% against signal.</div></div>",
        unsafe_allow_html=True
    )
    g2.markdown(
        "<div class='bento-card'><div class='metric-label'>02 // 30m Liquidity Box</div>"
        "<div style='font-family:Space Grotesk; font-weight:700; font-size:15px; color:var(--neon-cyan);'>103% Hard Cap + Triple Edge</div>"
        "<div style='font-size:11.5px; color:var(--text-secondary); margin-top:6px; line-height:1.5;'>Never chases above 103% of 30m box. Upper 85-103% zone requires Ask Vacuum + OBI + CVD ≥ 0.30.</div></div>",
        unsafe_allow_html=True
    )
    g3.markdown(
        "<div class='bento-card'><div class='metric-label'>03 // Real Microstructure</div>"
        "<div style='font-family:Space Grotesk; font-weight:700; font-size:15px; color:var(--neon-gold);'>Live Bid/Ask Spread & CVD</div>"
        "<div style='font-size:11.5px; color:var(--text-secondary); margin-top:6px; line-height:1.5;'>Simulates BUY at Best Ask & SELL at Best Bid, rejects spreads >0.06%, and deducts 0.08% taker fee.</div></div>",
        unsafe_allow_html=True
    )
    g4.markdown(
        "<div class='bento-card'><div class='metric-label'>04 // Dynamic Risk Engine</div>"
        "<div style='font-family:Space Grotesk; font-weight:700; font-size:15px; color:var(--neon-violet);'>ATR Vol-Normalized Sizing</div>"
        "<div style='font-size:11.5px; color:var(--text-secondary); margin-top:6px; line-height:1.5;'>Scales notional down automatically when ATR widens SL >0.45% so max loss stays strictly capped.</div></div>",
        unsafe_allow_html=True
    )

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
    st.markdown(
        "<div class='bento-card'><div style='font-size:13px; color:var(--text-primary); line-height:1.65;'>"
        "<b>📱 Two-Way iPhone Telegram & Local Console Control:</b> Your <code>v18_autonomous_guardian.py</code> daemon runs 100% locally on your Mac (using zero Antigravity credits) powered by <code>gemini-3.8-flash</code>. "
        "Chat naturally on Telegram (<code>@Jans_trading_bot</code>) or execute instant slash commands below:<br>"
        "<span style='color:var(--neon-cyan); font-family:JetBrains Mono; font-size:11.5px;'>"
        "/status &nbsp;·&nbsp; /positions &nbsp;·&nbsp; /buy SOL &nbsp;·&nbsp; /sell PUMP &nbsp;·&nbsp; /close SOL &nbsp;·&nbsp; /close ALL &nbsp;·&nbsp; /risk 10 &nbsp;·&nbsp; /tune"
        "</span></div></div>",
        unsafe_allow_html=True
    )

    cmd_c1, cmd_c2 = st.columns([4, 1])
    with cmd_c1:
        cli_input = st.text_input("Direct Bot Command", placeholder="Type command e.g. /buy SOL or /close ALL or /tune", label_visibility="collapsed", key="cli_cmd_box")
    with cmd_c2:
        if st.button("📡 SEND COMMAND", width="stretch", key="send_cli_btn"):
            if cli_input.strip():
                import asyncio as _aio
                from v18_autonomous_guardian import SovereignAutonomousGuardianV18, log_guardian
                log_guardian(f"Console UI Command Dispatched: {cli_input.strip()}")
                g_inst = SovereignAutonomousGuardianV18()
                _aio.run(g_inst.handle_command(cli_input.strip()))
                st.success(f"Executed & pushed to Telegram: {cli_input.strip()}")
                time.sleep(0.5)
                st.rerun()

    st.markdown("<div class='sec-label' style='margin-top:14px;'>Guardian Autonomous Self-Healing & 30-Min Optimizer Log (Latest First)</div>", unsafe_allow_html=True)
    g_log_path = os.path.join(WORKSPACE, "v18_guardian.log")
    g_lines_clean = []
    if os.path.exists(g_log_path):
        try:
            with open(g_log_path, "r") as gf:
                raw_glines = [l.rstrip() for l in gf.readlines() if l.strip()]
            # Deduplicate consecutive identical lines and reverse so newest is at the top
            dedup = []
            for l in raw_glines:
                if not dedup or dedup[-1] != l:
                    dedup.append(l)
            g_lines_clean = [sanitize_log_html(l) for l in reversed(dedup[-60:])]
        except Exception:
            pass
    if not g_lines_clean:
        g_lines_clean = ["Guardian initializing..."]
    st.markdown(f"<div class='log-box' style='height:260px;'>{'<br>'.join(g_lines_clean)}</div>", unsafe_allow_html=True)

# Non-disruptive manual refresh & optional 30s auto-sync
with st.sidebar:
    st.markdown("<br>", unsafe_allow_html=True)
    auto_poll = st.toggle("🔄 Auto-Sync Bot State (30s)", value=False, key="auto_poll_toggle")
    if st.button("🔄 Refresh Bot State Now", width="stretch"):
        st.rerun()

if auto_poll:
    time.sleep(30)
    st.rerun()
