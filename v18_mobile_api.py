#!/usr/bin/env python3
"""
x.ANTIGRAVITY // SOVEREIGN V18 MOBILE API & PWA HOST (:8580)
FastAPI + Uvicorn real-time mobile telemetry, atomic trade command bridge,
safe risk configuration API, 2s WebSocket multiplexer, and standalone PWA server.
"""

import ast
import asyncio
import hmac
import json
import mimetypes
import os
import re
import socket
import sys
import tempfile
import threading
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Literal, Optional

import psutil
import uvicorn
from fastapi import (
    Depends,
    FastAPI,
    Header,
    HTTPException,
    Query,
    Request,
    WebSocket,
    WebSocketDisconnect,
    status,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse
from pydantic import BaseModel, Field

# ─────────────────────────────────────────────────────────────────────────────
# PATHS & CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────
WORKSPACE = os.path.dirname(os.path.abspath(__file__))
PNL_FILE = os.path.join(WORKSPACE, "v18_pnl_log.json")
POSITIONS_FILE = os.path.join(WORKSPACE, "v18_active_positions.json")
CONFIG_FILE = os.path.join(WORKSPACE, "v18_config.json")
COMMANDS_FILE = os.path.join(WORKSPACE, "v18_commands.json")
LIVE_PRICES_FILE = os.path.join(WORKSPACE, "v18_live_prices.json")
SESSION_FILE = os.path.join(WORKSPACE, "v18_session_equity.json")
FRESH_LOG_FILE = os.path.join(WORKSPACE, "v18_fresh.log")
TRADING_BOT_FILE = os.path.join(WORKSPACE, "trading_bot_v18.py")
WWW_DIR = os.path.join(WORKSPACE, "mobile_app", "www")

API_START_TS = time.time()
DEFAULT_PORT = int(os.getenv("MOBILE_API_PORT", "8580"))

DEFAULT_ALPHA_COINS = [
    "WCT/USDT:USDT",
    "INIT/USDT:USDT",
    "KAIA/USDT:USDT",
]
DEFAULT_MAJOR_COINS = [
    "BTC/USDT:USDT",
    "ETH/USDT:USDT",
    "SOL/USDT:USDT",
    "AVAX/USDT:USDT",
    "LINK/USDT:USDT",
    "SUI/USDT:USDT",
    "NEAR/USDT:USDT",
    "ADA/USDT:USDT",
    "ARB/USDT:USDT",
    "DOT/USDT:USDT",
    "DOGE/USDT:USDT",
    "BNB/USDT:USDT",
    "OP/USDT:USDT",
]

_FILE_WRITE_LOCK = threading.Lock()
_UNIVERSE_CACHE: Dict[str, Any] = {"mtime": 0.0, "alpha": DEFAULT_ALPHA_COINS, "major": DEFAULT_MAJOR_COINS}

# Prime psutil CPU counter so non-blocking calls return instant telemetry
psutil.cpu_percent(interval=None)

# Ensure standard web asset MIME types are registered across platforms
mimetypes.add_type("application/manifest+json", ".webmanifest")
mimetypes.add_type("application/javascript", ".js")
mimetypes.add_type("application/javascript", ".mjs")
mimetypes.add_type("text/css", ".css")
mimetypes.add_type("image/svg+xml", ".svg")


# ─────────────────────────────────────────────────────────────────────────────
# SAFE FILE IO & UNIVERSE HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def load_json_safe(path: str, default: Any) -> Any:
    if not os.path.exists(path):
        return default
    for attempt in range(3):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            if attempt < 2:
                time.sleep(0.015)
    return default


def atomic_write_json(path: str, payload: Any, indent: int = 2) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".v18_tmp_", suffix=".json", dir=WORKSPACE)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as tmp_f:
            json.dump(payload, tmp_f, indent=indent)
            tmp_f.flush()
            os.fsync(tmp_f.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise


def get_coin_universe() -> Dict[str, List[str]]:
    """Read ALPHA_TIER_COINS and MAJOR_TIER_COINS from trading_bot_v18.py AST without importing heavy modules."""
    try:
        if os.path.exists(TRADING_BOT_FILE):
            mtime = os.path.getmtime(TRADING_BOT_FILE)
            if mtime != _UNIVERSE_CACHE["mtime"]:
                with open(TRADING_BOT_FILE, "r", encoding="utf-8") as f:
                    tree = ast.parse(f.read(), filename=TRADING_BOT_FILE)
                alpha, major = None, None
                for node in tree.body:
                    if isinstance(node, ast.Assign):
                        for target in node.targets:
                            if isinstance(target, ast.Name) and target.id == "ALPHA_TIER_COINS":
                                val = ast.literal_eval(node.value)
                                if isinstance(val, list) and val:
                                    alpha = [str(x) for x in val]
                            elif isinstance(target, ast.Name) and target.id == "MAJOR_TIER_COINS":
                                val = ast.literal_eval(node.value)
                                if isinstance(val, list) and val:
                                    major = [str(x) for x in val]
                if alpha:
                    _UNIVERSE_CACHE["alpha"] = alpha
                if major:
                    _UNIVERSE_CACHE["major"] = major
                _UNIVERSE_CACHE["mtime"] = mtime
    except Exception:
        pass
    return {
        "alpha": list(_UNIVERSE_CACHE["alpha"]),
        "major": list(_UNIVERSE_CACHE["major"]),
        "all": list(_UNIVERSE_CACHE["major"]) + [c for c in _UNIVERSE_CACHE["alpha"] if c not in _UNIVERSE_CACHE["major"]],
    }


def normalize_symbol(raw_symbol: str) -> str:
    sym = (raw_symbol or "").strip().upper()
    if not sym:
        return ""
    universe = get_coin_universe()["all"]
    if sym in universe:
        return sym
    base = sym.split("/")[0].split(":")[0]
    if base.endswith("USDT") and len(base) > 4:
        base_candidate = base[:-4]
        for u in universe:
            if u.split("/")[0] == base_candidate:
                return u
    for u in universe:
        if u.split("/")[0] == base:
            return u
    if "/" not in sym:
        return f"{base}/USDT:USDT"
    if sym.endswith("/USDT"):
        return f"{sym}:USDT"
    return sym


def get_lan_ip() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.settimeout(0.2)
            s.connect(("8.8.8.8", 80))
            return str(s.getsockname()[0])
    except Exception:
        return "127.0.0.1"


# ─────────────────────────────────────────────────────────────────────────────
# OPTIONAL PIN / BEARER AUTHENTICATION
# ─────────────────────────────────────────────────────────────────────────────
def get_configured_pin() -> str:
    return os.getenv("MOBILE_APP_PIN", "").strip()


def extract_provided_pin(
    x_app_pin: Optional[str] = None,
    authorization: Optional[str] = None,
    query_pin: Optional[str] = None,
    query_token: Optional[str] = None,
) -> str:
    if x_app_pin and x_app_pin.strip():
        return x_app_pin.strip()
    if authorization and authorization.strip():
        auth_val = authorization.strip()
        if auth_val.lower().startswith("bearer "):
            return auth_val[7:].strip()
        return auth_val
    if query_pin and query_pin.strip():
        return query_pin.strip()
    if query_token and query_token.strip():
        return query_token.strip()
    return ""


def verify_pin_value(provided: str) -> bool:
    expected = get_configured_pin()
    if not expected:
        return True
    if not provided:
        return False
    return hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8"))


async def require_auth(
    x_app_pin: Optional[str] = Header(default=None, alias="X-App-Pin"),
    authorization: Optional[str] = Header(default=None, alias="Authorization"),
    pin: Optional[str] = Query(default=None),
    token: Optional[str] = Query(default=None),
) -> bool:
    provided = extract_provided_pin(x_app_pin, authorization, pin, token)
    if not verify_pin_value(provided):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing App PIN. Provide header 'X-App-Pin' or 'Authorization: Bearer <PIN>'.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return True


# ─────────────────────────────────────────────────────────────────────────────
# CORE TELEMETRY BUILDERS
# ─────────────────────────────────────────────────────────────────────────────
def build_health_payload(authenticated: bool = True) -> Dict[str, Any]:
    now = time.time()
    services_found: Dict[str, Dict[str, Any]] = {
        "engine": {"alive": False, "pid": None, "uptime_sec": 0},
        "guardian": {"alive": False, "pid": None, "uptime_sec": 0},
        "dashboard": {"alive": False, "pid": None, "port": 8506, "uptime_sec": 0},
    }

    for proc in psutil.process_iter(["pid", "name", "cmdline", "create_time"]):
        try:
            info = proc.info
            cmdline_list = info.get("cmdline") or []
            if not cmdline_list:
                continue
            exe_name = os.path.basename(cmdline_list[0]).lower()
            # Prefer actual python/streamlit process over caffeinate wrapper
            is_wrapper = exe_name in ("caffeinate", "taskpolicy", "nohup", "sh", "bash", "zsh")
            cmd_str = " ".join(cmdline_list)
            uptime_s = int(max(0, now - float(info.get("create_time") or now)))

            for key, needle in (
                ("engine", "run_v18_async.py"),
                ("guardian", "v18_autonomous_guardian.py"),
                ("dashboard", "dashboard_v18.py"),
            ):
                if needle in cmd_str:
                    cur = services_found[key]
                    if not cur["alive"] or (not is_wrapper and cur.get("_wrapper")):
                        cur["alive"] = True
                        cur["pid"] = info["pid"]
                        cur["uptime_sec"] = uptime_s
                        cur["_wrapper"] = is_wrapper
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            continue

    for svc in services_found.values():
        svc.pop("_wrapper", None)

    log_age_sec: Optional[float] = None
    if os.path.exists(FRESH_LOG_FILE):
        try:
            log_age_sec = round(max(0.0, now - os.path.getmtime(FRESH_LOG_FILE)), 1)
        except OSError:
            log_age_sec = None

    services_found["engine"]["log_age_sec"] = log_age_sec
    services_found["engine"]["stream_fresh"] = bool(log_age_sec is not None and log_age_sec <= 120.0)
    if not services_found["engine"]["alive"] and services_found["engine"]["stream_fresh"]:
        services_found["engine"]["alive"] = True

    api_uptime_sec = int(max(0, now - API_START_TS))
    services_found["mobile_api"] = {
        "alive": True,
        "pid": os.getpid(),
        "port": DEFAULT_PORT,
        "uptime_sec": api_uptime_sec,
    }

    vm = psutil.virtual_memory()
    cpu_pct = round(psutil.cpu_percent(interval=None), 1)
    mem_pct = round(float(vm.percent), 1)
    mem_used_gb = round(vm.used / (1024 ** 3), 2)
    mem_total_gb = round(vm.total / (1024 ** 3), 2)

    batt_pct = 100
    batt_plugged = True
    batt_available = False
    batt_secs_left: Optional[int] = None
    try:
        batt = psutil.sensors_battery()
        if batt is not None:
            batt_available = True
            batt_pct = int(round(float(batt.percent)))
            batt_plugged = bool(batt.power_plugged)
            if batt.secsleft not in (psutil.POWER_TIME_UNLIMITED, psutil.POWER_TIME_UNKNOWN, None) and batt.secsleft > 0:
                batt_secs_left = int(batt.secsleft)
    except Exception:
        pass

    lan_ip = get_lan_ip()
    pwa_ready = os.path.isfile(os.path.join(WWW_DIR, "index.html"))
    primary_uptime = services_found["engine"]["uptime_sec"] or api_uptime_sec

    overall_status = "ok" if services_found["engine"]["alive"] else "degraded"

    return {
        "status": overall_status,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "pin_required": bool(get_configured_pin()),
        "authenticated": authenticated,
        "engine_alive": services_found["engine"]["alive"],
        "guardian_alive": services_found["guardian"]["alive"],
        "dashboard_alive": services_found["dashboard"]["alive"],
        "uptime_sec": primary_uptime,
        "api_uptime_sec": api_uptime_sec,
        "cpu_percent": cpu_pct,
        "memory_percent": mem_pct,
        "battery_percent": batt_pct,
        "power_plugged": batt_plugged,
        "pwa_ready": pwa_ready,
        "services": services_found,
        "system": {
            "platform": sys.platform,
            "cpu_percent": cpu_pct,
            "memory_percent": mem_pct,
            "memory_used_gb": mem_used_gb,
            "memory_total_gb": mem_total_gb,
            "battery": {
                "percent": batt_pct,
                "power_plugged": batt_plugged,
                "status": "AC_POWER" if batt_plugged else "BATTERY",
                "secs_left": batt_secs_left,
                "available": batt_available,
            },
        },
        "network": {
            "lan_ip": lan_ip,
            "port": DEFAULT_PORT,
            "pwa_url": f"http://{lan_ip}:{DEFAULT_PORT}/app/",
            "local_url": f"http://127.0.0.1:{DEFAULT_PORT}/app/",
        },
    }


def build_positions_payload() -> Dict[str, Any]:
    raw_positions: Dict[str, Any] = load_json_safe(POSITIONS_FILE, {})
    live_prices: Dict[str, Any] = load_json_safe(LIVE_PRICES_FILE, {})
    cfg: Dict[str, Any] = load_json_safe(CONFIG_FILE, {})
    universe = get_coin_universe()
    alpha_set = set(universe["alpha"])

    now = time.time()
    default_lev = int(cfg.get("leverage", 5) or 5)
    max_open = int(cfg.get("max_open_positions", 3) or 3)

    enriched_list: List[Dict[str, Any]] = []
    by_symbol: Dict[str, Dict[str, Any]] = {}
    total_upnl = 0.0
    total_banked_partial = 0.0

    for symbol, pos in raw_positions.items():
        if not isinstance(pos, dict):
            continue
        side = str(pos.get("side", "BUY")).upper()
        is_buy = side == "BUY"
        sgn = 1.0 if is_buy else -1.0

        entry = float(pos.get("entry_price", 0.0) or 0.0)
        fallback_curr = float(pos.get("current_price", entry) or entry)
        mark_price = float(live_prices.get(symbol, fallback_curr) or fallback_curr)
        qty = float(pos.get("qty", 0.0) or 0.0)
        orig_qty = float(pos.get("orig_qty", qty) or qty)
        lev = int(pos.get("leverage", default_lev) or default_lev)
        notional = round(qty * entry, 2) if (qty > 0 and entry > 0) else float(pos.get("notional", 0.0) or 0.0)
        orig_notional = round(orig_qty * entry, 2) if (orig_qty > 0 and entry > 0) else notional
        margin = max(notional / max(lev, 1), 1e-6)
        orig_margin = max(orig_notional / max(lev, 1), 1e-6)

        tp = float(pos.get("tp", 0.0) or 0.0)
        sl = float(pos.get("sl", 0.0) or 0.0)
        peak_price = float(pos.get("peak_price", mark_price) or mark_price)

        if entry > 0 and qty > 0:
            price_move_pct = sgn * ((mark_price - entry) / entry) * 100.0
            upnl = round((qty * entry) * (price_move_pct / 100.0), 4)
        else:
            price_move_pct = 0.0
            upnl = round(float(pos.get("unrealized_pnl", 0.0) or 0.0), 4)

        roe_pct = round((upnl / margin) * 100.0, 2) if notional > 0 else 0.0
        partial_50 = bool(pos.get("partial_50_banked", False))
        partial_75 = bool(pos.get("partial_70_banked", False))
        partial_pnl = round(float(pos.get("partial_banked_pnl", 0.0) or 0.0), 4)
        partial_fee = round(float(pos.get("partial_banked_fee", 0.0) or 0.0), 4)
        total_pos_pnl = round(upnl + partial_pnl, 4)
        total_roe_pct = round((total_pos_pnl / orig_margin) * 100.0, 2) if orig_notional > 0 else roe_pct

        entry_is_maker = bool(pos.get("entry_is_maker", False))
        entry_badge = "MAKER 0.02%" if entry_is_maker else "TAKER 0.04%"
        trailing_active = bool(pos.get("trailing_active", False))
        breakeven_locked = bool(pos.get("breakeven_locked", False))

        banked_pct = 75 if partial_75 else (50 if partial_50 else 0)
        remaining_pct = 25 if partial_75 else (50 if partial_50 else 100)

        if partial_75:
            freeroll_stage = "TIER-2 75% BANKED"
            freeroll_detail = "75% Cash Banked · 25% Uncapped Moonbag (+25% TP)"
        elif partial_50:
            freeroll_stage = "TIER-1 50% BANKED"
            freeroll_detail = "50% Cash Banked · Structural Free-Roll Active"
        else:
            freeroll_stage = "STAGE-0 INITIAL"
            freeroll_detail = "Awaiting +0.48% Tier-1 50% Maker Partial"

        tier1_price = round(entry * (1.0048 if is_buy else 0.9952), 6) if entry > 0 else 0.0
        tier2_price = round(entry * (1.0105 if is_buy else 0.9895), 6) if entry > 0 else 0.0

        if is_buy:
            span = max(tp - sl, 1e-9)
            prog_pct = min(100.0, max(0.0, ((mark_price - sl) / span) * 100.0))
        else:
            span = max(sl - tp, 1e-9)
            prog_pct = min(100.0, max(0.0, ((sl - mark_price) / span) * 100.0))

        opened_epoch = float(pos.get("time", now) or now)
        age_sec = int(max(0.0, now - opened_epoch))
        coin = symbol.split("/")[0]
        tier = "ALPHA" if symbol in alpha_set else "MAJOR"

        item = {
            "symbol": symbol,
            "coin": coin,
            "short_symbol": coin,
            "tier": tier,
            "side": side,
            "direction": "LONG" if is_buy else "SHORT",
            "entry_price": entry,
            "current_price": mark_price,
            "mark_price": mark_price,
            "qty": round(qty, 6),
            "orig_qty": round(orig_qty, 6),
            "notional": notional,
            "orig_notional": orig_notional,
            "margin": round(margin, 4),
            "leverage": lev,
            "tp": tp,
            "sl": sl,
            "peak_price": peak_price,
            "price_move_pct": round(price_move_pct, 3),
            "unrealized_pnl": upnl,
            "roe_pct": roe_pct,
            "partial_banked_pnl": partial_pnl,
            "partial_banked_fee": partial_fee,
            "total_position_pnl": total_pos_pnl,
            "total_roe_pct": total_roe_pct,
            "entry_is_maker": entry_is_maker,
            "entry_badge": entry_badge,
            "fee_badge": entry_badge,
            "partial_50_banked": partial_50,
            "partial_70_banked": partial_75,
            "tier1_banked": partial_50,
            "tier2_banked": partial_75,
            "banked_pct": banked_pct,
            "remaining_pct": remaining_pct,
            "freeroll_stage": freeroll_stage,
            "freeroll_detail": freeroll_detail,
            "tier1_target_price": tier1_price,
            "tier2_target_price": tier2_price,
            "freeroll_tiers": [
                {"id": "TIER_1", "label": "TIER-1 50% BANKED", "alloc_pct": 50, "target_pct": 0.48, "target_price": tier1_price, "banked": partial_50},
                {"id": "TIER_2", "label": "TIER-2 75% BANKED", "alloc_pct": 25, "target_pct": 1.05, "target_price": tier2_price, "banked": partial_75},
                {"id": "MOONBAG", "label": "25% MOONBAG RUNNER", "alloc_pct": 25, "target_pct": 25.0, "target_price": tp, "active": partial_50},
            ],
            "trailing_active": trailing_active,
            "breakeven_locked": breakeven_locked,
            "progress_to_tp_pct": round(prog_pct, 1),
            "opened_at": pos.get("opened_at"),
            "time": opened_epoch,
            "age_sec": age_sec,
            "is_live": bool(pos.get("is_live", False)),
        }
        enriched_list.append(item)
        by_symbol[symbol] = item
        total_upnl += upnl
        total_banked_partial += partial_pnl

    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "count": len(enriched_list),
        "max_open_positions": max_open,
        "total_unrealized_pnl": round(total_upnl, 4),
        "total_banked_partial_pnl": round(total_banked_partial, 4),
        "positions": enriched_list,
        "by_symbol": by_symbol,
    }


def _normalize_trade_record(t: Dict[str, Any], alpha_set: set) -> Dict[str, Any]:
    sym = str(t.get("symbol", "UNKNOWN"))
    coin = sym.split("/")[0]
    side = str(t.get("side", "BUY")).upper()
    pnl = round(float(t.get("pnl", 0.0) or 0.0), 4)
    fee = round(float(t.get("fee", 0.0) or 0.0), 4)
    raw_pnl_val = t.get("raw_pnl")
    raw_pnl = round(float(raw_pnl_val), 4) if raw_pnl_val is not None else round(pnl + fee, 4)
    res = str(t.get("result") or ("WIN" if pnl > 0 else "LOSS")).upper()
    reason = str(t.get("reason") or ("TAKE_PROFIT" if res == "WIN" else "STOP_LOSS"))

    bank_badge = None
    if "+70%BANK" in reason:
        bank_badge = "+70%BANK"
    elif "+40%BANK" in reason:
        bank_badge = "+40%BANK"
    elif "50%BANK" in reason:
        bank_badge = "+50%BANK"

    return {
        "symbol": sym,
        "coin": coin,
        "short_symbol": coin,
        "tier": "ALPHA" if sym in alpha_set else "MAJOR",
        "side": side,
        "entry": float(t.get("entry", 0.0) or 0.0),
        "exit": float(t.get("exit", 0.0) or 0.0),
        "result": res,
        "reason": reason,
        "strategy": str(t.get("strategy") or "LEGACY"),
        "bank_badge": bank_badge,
        "raw_pnl": raw_pnl,
        "gross_pnl": raw_pnl,
        "fee": fee,
        "pnl": pnl,
        "net_pnl": pnl,
        "timestamp": t.get("timestamp"),
    }


def build_overview_payload(positions_payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    pnl_data: Dict[str, Any] = load_json_safe(
        PNL_FILE,
        {
            "capital": 100.0,
            "initial_capital": 100.0,
            "total_pnl": 0.0,
            "total_fees_paid": 0.0,
            "total_wins": 0,
            "total_losses": 0,
            "win_rate": 0.0,
            "trades": [],
        },
    )
    cfg: Dict[str, Any] = load_json_safe(CONFIG_FILE, {})
    session_eq: Dict[str, Any] = load_json_safe(SESSION_FILE, {"start_equity": 100.0, "peak_equity": 100.0})
    pos_data = positions_payload if positions_payload is not None else build_positions_payload()
    universe = get_coin_universe()
    alpha_set = set(universe["alpha"])

    capital = float(pnl_data.get("capital", 100.0) or 100.0)
    initial_capital = float(pnl_data.get("initial_capital", 100.0) or 100.0)
    realized_pnl = float(pnl_data.get("total_pnl", capital - initial_capital) or 0.0)
    total_fees_paid = float(pnl_data.get("total_fees_paid", 0.0) or 0.0)
    wins = int(pnl_data.get("total_wins", 0) or 0)
    losses = int(pnl_data.get("total_losses", 0) or 0)
    total_trades = wins + losses
    win_rate = float(pnl_data.get("win_rate", (wins / total_trades * 100.0) if total_trades > 0 else 0.0) or 0.0)

    unrealized_pnl = float(pos_data.get("total_unrealized_pnl", 0.0) or 0.0)
    open_partial_banked = float(pos_data.get("total_banked_partial_pnl", 0.0) or 0.0)
    total_equity = round(capital + unrealized_pnl, 4)
    net_total_pnl = round((capital - initial_capital) + unrealized_pnl, 4)
    roi_pct = round(((total_equity - initial_capital) / max(initial_capital, 1e-6)) * 100.0, 2)

    session_start = float(session_eq.get("start_equity", capital) or capital)
    session_peak = max(float(session_eq.get("peak_equity", capital) or capital), total_equity)
    daily_dd_pct = round(max(0.0, ((session_start - total_equity) / max(session_start, 1e-6)) * 100.0), 2)
    max_daily_loss_pct = float(cfg.get("max_daily_loss_pct", 5.0) or 5.0)

    is_live_mode = bool(cfg.get("live_mode", False))
    raw_trades: List[Dict[str, Any]] = [t for t in (pnl_data.get("trades") or []) if isinstance(t, dict)]

    # Reconcile equity curve so rolling 300-trade log starts at initial_capital and lands at exact live total_equity
    window_pnl_sum = sum(float(t.get("pnl", 0.0) or 0.0) for t in raw_trades)
    window_start_eq = capital - open_partial_banked - window_pnl_sum
    prior_trades_count = max(0, total_trades - len(raw_trades))

    equity_curve: List[Dict[str, Any]] = [
        {
            "index": 0,
            "trade_no": 0,
            "equity": round(initial_capital, 4),
            "value": round(initial_capital, 4),
            "pnl": 0.0,
            "symbol": "SEED",
            "timestamp": None,
        }
    ]
    if prior_trades_count > 0 and abs(window_start_eq - initial_capital) > 1e-4:
        equity_curve.append(
            {
                "index": 1,
                "trade_no": prior_trades_count,
                "equity": round(window_start_eq, 4),
                "value": round(window_start_eq, 4),
                "pnl": round(window_start_eq - initial_capital, 4),
                "symbol": "PRIOR_WINDOW",
                "timestamp": raw_trades[0].get("timestamp") if raw_trades else None,
            }
        )

    running_eq = window_start_eq
    for idx, t in enumerate(raw_trades, start=1):
        t_pnl = float(t.get("pnl", 0.0) or 0.0)
        running_eq += t_pnl
        equity_curve.append(
            {
                "index": len(equity_curve),
                "trade_no": prior_trades_count + idx,
                "equity": round(running_eq, 4),
                "value": round(running_eq, 4),
                "pnl": round(t_pnl, 4),
                "symbol": str(t.get("symbol", "")).split("/")[0],
                "timestamp": t.get("timestamp"),
            }
        )

    if abs(open_partial_banked) > 1e-6 or abs(unrealized_pnl) > 1e-6:
        equity_curve.append(
            {
                "index": len(equity_curve),
                "trade_no": total_trades,
                "equity": total_equity,
                "value": total_equity,
                "pnl": round(open_partial_banked + unrealized_pnl, 4),
                "symbol": "LIVE",
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
        )

    equity_values = [pt["equity"] for pt in equity_curve]

    # Recent 50 trades (newest first for Ledger UI)
    recent_50_raw = list(reversed(raw_trades[-50:]))
    recent_trades = [_normalize_trade_record(t, alpha_set) for t in recent_50_raw]

    r50_wins = sum(1 for t in recent_trades if t["result"] == "WIN")
    recent_50_wr = round((r50_wins / len(recent_trades)) * 100.0, 1) if recent_trades else win_rate

    gross_wins_window = sum(float(t.get("pnl", 0.0) or 0.0) for t in raw_trades if float(t.get("pnl", 0.0) or 0.0) > 0)
    gross_losses_window = abs(sum(float(t.get("pnl", 0.0) or 0.0) for t in raw_trades if float(t.get("pnl", 0.0) or 0.0) < 0))
    rolling_pf = round(gross_wins_window / max(gross_losses_window, 1e-6), 2) if raw_trades else 1.0

    # Lifetime gross profit before fees vs estimated lifetime loss pool
    gross_lifetime_pnl = round(realized_pnl + total_fees_paid + unrealized_pnl, 4)
    # Reconstruct lifetime profit factor honestly: prior window had net gain (window_start_eq - initial_capital)
    prior_net_gain = max(0.0, window_start_eq - initial_capital)
    est_lifetime_wins_usd = gross_wins_window + prior_net_gain + max(0.0, open_partial_banked + unrealized_pnl)
    est_lifetime_loss_usd = max(gross_losses_window, 1e-6)
    profit_factor = round(est_lifetime_wins_usd / est_lifetime_loss_usd, 2) if total_trades > 0 else 1.0

    active_positions_list = pos_data.get("positions", [])
    active_runners = sum(1 for p in active_positions_list if p.get("tier1_banked"))

    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "last_updated": pnl_data.get("last_updated"),
        "wallet_capital": round(capital, 4),
        "capital": round(capital, 4),
        "initial_capital": round(initial_capital, 4),
        "unrealized_pnl": round(unrealized_pnl, 4),
        "open_banked_partial_pnl": round(open_partial_banked, 4),
        "realized_pnl": round(realized_pnl, 4),
        "total_pnl": round(realized_pnl, 4),
        "net_total_pnl": net_total_pnl,
        "total_equity": total_equity,
        "live_equity": total_equity,
        "roi_pct": roi_pct,
        "session_start_equity": round(session_start, 4),
        "session_peak_equity": round(session_peak, 4),
        "daily_drawdown_pct": daily_dd_pct,
        "max_daily_loss_pct": max_daily_loss_pct,
        "circuit_breaker_active": daily_dd_pct >= max_daily_loss_pct,
        "win_rate": round(win_rate, 1),
        "recent_50_win_rate": recent_50_wr,
        "wins": wins,
        "losses": losses,
        "total_wins": wins,
        "total_losses": losses,
        "total_trades": total_trades,
        "profit_factor": profit_factor,
        "rolling_300_profit_factor": rolling_pf,
        "total_fees_paid": round(total_fees_paid, 4),
        "fee_efficiency": {
            "maker_entry_fee_pct": 0.02,
            "taker_entry_fee_pct": 0.04,
            "maker_round_trip_pct": 0.04,
            "taker_round_trip_pct": float(cfg.get("round_trip_fee_pct", 0.08) or 0.08),
            "maker_savings_pct": 50.0,
            "total_fees_paid": round(total_fees_paid, 4),
            "gross_pnl_before_fees": gross_lifetime_pnl,
        },
        "live_mode": is_live_mode,
        "mode": "LIVE" if is_live_mode else "SIM",
        "mode_badge": "LIVE BINANCE" if is_live_mode else "SIM SHIELD · 0.02% MAKER",
        "open_positions_count": pos_data.get("count", 0),
        "max_open_positions": int(cfg.get("max_open_positions", 3) or 3),
        "leverage": int(cfg.get("leverage", 5) or 5),
        "freeroll_engine": {
            "enabled": True,
            "scheme": "50/25/25",
            "label": "50/25/25 Structural Free-Roll",
            "tier1_trigger_pct": 0.48,
            "tier1_bank_pct": 50,
            "tier2_trigger_pct": 1.05,
            "tier2_bank_pct": 25,
            "moonbag_runner_pct": 25,
            "runner_uncapped_tp_pct": 25.0,
            "active_freeroll_runners": active_runners,
        },
        "equity_curve": equity_curve,
        "equity_values": equity_values,
        "recent_trades": recent_trades,
    }


_LOOP_RE = re.compile(r"\[V18 LOOP (\d+)\]")
_RADAR_ITEM_RE = re.compile(r"([A-Z0-9]+):\s*([0-9.]+)x\s*\(Box:(-?[0-9.]+)%\)")
_STRIKE_RE = re.compile(r"\[V18 GOLDEN STRIKE\]\s+(BUY|SELL)\s+Signal on\s+([A-Z0-9/:\-]+)")


def _read_log_tail(path: str, max_bytes: int = 180_000) -> List[str]:
    if not os.path.exists(path):
        return []
    try:
        size = os.path.getsize(path)
        with open(path, "rb") as f:
            if size > max_bytes:
                f.seek(size - max_bytes)
                raw = f.read().decode("utf-8", errors="ignore")
                lines = raw.splitlines()[1:]  # Drop partial first line
            else:
                lines = f.read().decode("utf-8", errors="ignore").splitlines()
        return lines
    except Exception:
        return []


def build_radar_payload(positions_payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    universe = get_coin_universe()
    alpha_set = set(universe["alpha"])
    all_coins = universe["all"]

    live_prices: Dict[str, Any] = load_json_safe(LIVE_PRICES_FILE, {})
    cfg: Dict[str, Any] = load_json_safe(CONFIG_FILE, {})
    pnl_data: Dict[str, Any] = load_json_safe(PNL_FILE, {"trades": []})
    pos_data = positions_payload if positions_payload is not None else build_positions_payload()
    open_by_sym: Dict[str, Any] = pos_data.get("by_symbol", {})

    major_req = float(cfg.get("major_vol_spike_multiplier", 2.15) or 2.15)
    alpha_req = float(cfg.get("vol_spike_multiplier", 2.30) or 2.30)

    # Per-coin historical win rate & net PnL from rolling ledger
    coin_stats: Dict[str, Dict[str, Any]] = {}
    for t in pnl_data.get("trades") or []:
        if not isinstance(t, dict):
            continue
        sym = str(t.get("symbol", ""))
        st = coin_stats.setdefault(sym, {"trades": 0, "wins": 0, "pnl": 0.0})
        st["trades"] += 1
        if str(t.get("result", "")).upper() == "WIN":
            st["wins"] += 1
        st["pnl"] += float(t.get("pnl", 0.0) or 0.0)

    # Parse v18_fresh.log tail for latest OrderFlow Vol Spike & 30m Box % per coin
    log_lines = _read_log_tail(FRESH_LOG_FILE, max_bytes=180_000)
    latest_loop = 0
    parsed_radar: Dict[str, Dict[str, Any]] = {}
    last_strike: Dict[str, str] = {}

    curr_loop = 0
    for line in log_lines:
        m_loop = _LOOP_RE.search(line)
        if m_loop:
            curr_loop = int(m_loop.group(1))
            if curr_loop > latest_loop:
                latest_loop = curr_loop
        if "[RADAR TOP 3]" in line:
            for m_item in _RADAR_ITEM_RE.finditer(line):
                c_short = m_item.group(1)
                parsed_radar[c_short] = {
                    "vol_mult": float(m_item.group(2)),
                    "box_pos_pct": float(m_item.group(3)),
                    "loop": curr_loop,
                }
        elif "[V18 GOLDEN STRIKE]" in line:
            m_st = _STRIKE_RE.search(line)
            if m_st:
                last_strike[m_st.group(2).split("/")[0]] = m_st.group(1)

    coins_out: List[Dict[str, Any]] = []
    hot_count = 0

    for symbol in all_coins:
        coin = symbol.split("/")[0]
        tier = "ALPHA" if symbol in alpha_set else "MAJOR"
        vol_req = alpha_req if tier == "ALPHA" else major_req
        price = float(live_prices.get(symbol, 0.0) or 0.0)

        r_info = parsed_radar.get(coin, {})
        vol_mult = round(float(r_info.get("vol_mult", 0.0)), 2)
        box_pct = round(float(r_info.get("box_pos_pct", 50.0)), 1)
        box_clamped = round(min(100.0, max(0.0, box_pct)), 1)
        seen_loop = int(r_info.get("loop", 0))

        is_open = symbol in open_by_sym
        active_side = open_by_sym[symbol]["side"] if is_open else None
        spike_hot = vol_mult >= vol_req
        if spike_hot:
            hot_count += 1

        if box_pct <= 25.0:
            box_zone = "DISCOUNT_SWEEP"
        elif box_pct >= 75.0:
            box_zone = "PREMIUM_SWEEP"
        else:
            box_zone = "EQUILIBRIUM"

        if is_open:
            signal_state = f"ACTIVE_{active_side}"
        elif spike_hot:
            signal_state = "VOL_SPIKE"
        else:
            signal_state = "SCANNING"

        c_st = coin_stats.get(symbol, {"trades": 0, "wins": 0, "pnl": 0.0})
        c_trades = int(c_st["trades"])
        c_wr = round((c_st["wins"] / c_trades) * 100.0, 1) if c_trades > 0 else 0.0

        coins_out.append(
            {
                "symbol": symbol,
                "coin": coin,
                "short_symbol": coin,
                "tier": tier,
                "price": price,
                "vol_mult": vol_mult,
                "vol_threshold": vol_req,
                "vol_ratio_pct": round(min(100.0, (vol_mult / max(vol_req, 0.1)) * 100.0), 1),
                "spike_hot": spike_hot,
                "box_pos_pct": box_pct,
                "pos_in_box": box_pct,
                "box_pos_clamped": box_clamped,
                "box_zone": box_zone,
                "has_active_position": is_open,
                "active_side": active_side,
                "last_strike_side": last_strike.get(coin),
                "signal_state": signal_state,
                "last_seen_loop": seen_loop,
                "coin_trades": c_trades,
                "coin_win_rate": c_wr,
                "coin_net_pnl": round(float(c_st["pnl"]), 4),
            }
        )

    # Sort: active positions first, then highest volume spike multiplier descending
    coins_out.sort(key=lambda x: (1 if x["has_active_position"] else 0, x["vol_mult"]), reverse=True)

    recent_stream = [ln.strip() for ln in log_lines[-25:] if ln.strip()]

    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "latest_loop": latest_loop,
        "total_coins": len(coins_out),
        "major_count": sum(1 for c in coins_out if c["tier"] == "MAJOR"),
        "alpha_count": sum(1 for c in coins_out if c["tier"] == "ALPHA"),
        "hot_count": hot_count,
        "btc_price": float(live_prices.get("BTC/USDT:USDT", 0.0) or 0.0),
        "thresholds": {
            "major_vol_spike": major_req,
            "alpha_vol_spike": alpha_req,
            "cvd_threshold": float(cfg.get("extreme_cvd_threshold", 0.28) or 0.28),
            "obi_threshold": float(cfg.get("obi_threshold", 0.20) or 0.20),
        },
        "coins": coins_out,
        "recent_logs": recent_stream,
    }


# ─────────────────────────────────────────────────────────────────────────────
# REQUEST SCHEMAS
# ─────────────────────────────────────────────────────────────────────────────
class TradeCommandRequest(BaseModel):
    action: Literal["CLOSE_POSITION", "UPDATE_TPSL", "OPEN_MANUAL", "CLOSE_ALL"]
    symbol: Optional[str] = Field(default=None, description="Pair e.g. LINK/USDT:USDT or LINK")
    side: Optional[Literal["BUY", "SELL", "LONG", "SHORT"]] = Field(default=None)
    price: Optional[float] = Field(default=None, ge=0.0)
    tp: Optional[float] = Field(default=None, ge=0.0)
    sl: Optional[float] = Field(default=None, ge=0.0)
    dry_run: bool = Field(default=False, description="Validate & preview command without writing v18_commands.json")


CONFIG_BOUNDS: Dict[str, tuple] = {
    "risk_per_trade_pct": (float, 0.5, 25.0),
    "major_tier_risk_pct": (float, 0.5, 25.0),
    "aplus_major_risk_pct": (float, 0.5, 30.0),
    "max_open_positions": (int, 1, 10),
    "leverage": (int, 1, 20),
    "vol_spike_multiplier": (float, 1.0, 10.0),
    "major_vol_spike_multiplier": (float, 1.0, 10.0),
    "extreme_cvd_threshold": (float, 0.05, 0.95),
    "obi_threshold": (float, 0.05, 0.95),
    "take_profit_pct": (float, 0.15, 25.0),
    "stop_loss_pct": (float, 0.10, 5.0),
    "atr_sl_multiplier": (float, 0.3, 5.0),
    "atr_tp_multiplier": (float, 0.5, 10.0),
    "trailing_stop_enabled": (bool, None, None),
    "trailing_trigger_pct": (float, 0.10, 10.0),
    "trailing_distance_pct": (float, 0.05, 5.0),
    "breakeven_trigger_pct": (float, 0.05, 5.0),
    "round_trip_fee_pct": (float, 0.01, 0.50),
    "midday_chop_filter_enabled": (bool, None, None),
    "auto_blacklist_losses": (int, 1, 20),
    "min_coin_win_rate_pct": (float, 5.0, 90.0),
    "max_daily_loss_pct": (float, 1.0, 25.0),
    "ai_learning_enabled": (bool, None, None),
    "vol_spike_min": (float, 1.0, 8.0),
    "vol_spike_max": (float, 1.5, 12.0),
    "compounding_enabled": (bool, None, None),
    "live_mode": (bool, None, None),
}


# ─────────────────────────────────────────────────────────────────────────────
# FASTAPI APPLICATION & CORS
# ─────────────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="x.ANTIGRAVITY // Sovereign V18 Mobile API",
    version="18.7.1",
    description="Real-time mobile mission-control backend & PWA host for Sovereign V18 OrderFlow Engine.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─────────────────────────────────────────────────────────────────────────────
# REST ENDPOINTS (DUAL-MODE: ADMIN PIN = FULL CONTROL | NO PIN = ISOLATED USER SANDBOX)
# ─────────────────────────────────────────────────────────────────────────────
def _is_admin_authed(
    x_app_pin: Optional[str] = None,
    authorization: Optional[str] = None,
    pin: Optional[str] = None,
    token: Optional[str] = None,
) -> bool:
    provided = extract_provided_pin(x_app_pin, authorization, pin, token)
    return verify_pin_value(provided)


def _build_user_sandbox_positions() -> Dict[str, Any]:
    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "role": "USER_SANDBOX",
        "count": 0,
        "positions": [],
        "total_unrealized_pnl": 0.0,
        "total_banked_partial_pnl": 0.0,
    }


def _build_user_sandbox_overview() -> Dict[str, Any]:
    now_iso = datetime.now(timezone.utc).isoformat()
    return {
        "timestamp": now_iso,
        "role": "USER_SANDBOX",
        "mode": "DEMO",
        "is_live_mode": False,
        "capital": 100.0,
        "initial_capital": 100.0,
        "total_equity": 100.0,
        "realized_pnl": 0.0,
        "unrealized_pnl": 0.0,
        "net_total_pnl": 0.0,
        "roi_pct": 0.0,
        "total_fees_paid": 0.0,
        "total_wins": 0,
        "total_losses": 0,
        "total_trades": 0,
        "win_rate": 0.0,
        "profit_factor": 0.0,
        "daily_dd_pct": 0.0,
        "max_daily_loss_pct": 5.0,
        "open_positions_count": 0,
        "max_open_positions": 3,
        "trades": [],
        "recent_trades": [],
        "equity_curve": [{"time": now_iso, "equity": 100.0}],
    }


def _build_user_sandbox_radar() -> Dict[str, Any]:
    raw = build_radar_payload(positions_payload=_build_user_sandbox_positions())
    clean_coins = []
    for c in raw.get("coins", []):
        item = dict(c)
        item["coin_trades"] = 0
        item["coin_pnl"] = 0.0
        item["coin_wins"] = 0
        item["active_side"] = None
        clean_coins.append(item)
    return {
        "timestamp": raw.get("timestamp"),
        "role": "USER_SANDBOX",
        "btc_price": raw.get("btc_price", 0.0),
        "latest_loop": 0,
        "coins": clean_coins,
        "recent_logs": [],
    }


@app.get("/api/v1/health")
async def api_health(
    x_app_pin: Optional[str] = Header(default=None, alias="X-App-Pin"),
    authorization: Optional[str] = Header(default=None, alias="Authorization"),
    pin: Optional[str] = Query(default=None),
    token: Optional[str] = Query(default=None),
) -> Dict[str, Any]:
    is_authed = _is_admin_authed(x_app_pin, authorization, pin, token)
    if is_authed:
        payload = build_health_payload(authenticated=True)
        payload["role"] = "ADMIN"
        return payload
    return {
        "status": "ok",
        "role": "USER_SANDBOX",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "pin_required": bool(get_configured_pin()),
        "authenticated": False,
        "engine_alive": True,
        "guardian_alive": True,
        "pwa_ready": True,
    }


@app.get("/api/v1/overview")
async def api_overview(
    x_app_pin: Optional[str] = Header(default=None, alias="X-App-Pin"),
    authorization: Optional[str] = Header(default=None, alias="Authorization"),
    pin: Optional[str] = Query(default=None),
    token: Optional[str] = Query(default=None),
) -> Dict[str, Any]:
    if not _is_admin_authed(x_app_pin, authorization, pin, token):
        return _build_user_sandbox_overview()
    pos = build_positions_payload()
    payload = build_overview_payload(positions_payload=pos)
    payload["role"] = "ADMIN"
    return payload


@app.get("/api/v1/positions")
async def api_positions(
    x_app_pin: Optional[str] = Header(default=None, alias="X-App-Pin"),
    authorization: Optional[str] = Header(default=None, alias="Authorization"),
    pin: Optional[str] = Query(default=None),
    token: Optional[str] = Query(default=None),
) -> Dict[str, Any]:
    if not _is_admin_authed(x_app_pin, authorization, pin, token):
        return _build_user_sandbox_positions()
    payload = build_positions_payload()
    payload["role"] = "ADMIN"
    return payload


@app.get("/api/v1/radar")
async def api_radar(
    x_app_pin: Optional[str] = Header(default=None, alias="X-App-Pin"),
    authorization: Optional[str] = Header(default=None, alias="Authorization"),
    pin: Optional[str] = Query(default=None),
    token: Optional[str] = Query(default=None),
) -> Dict[str, Any]:
    if not _is_admin_authed(x_app_pin, authorization, pin, token):
        return _build_user_sandbox_radar()
    pos = build_positions_payload()
    payload = build_radar_payload(positions_payload=pos)
    payload["role"] = "ADMIN"
    return payload


_KLINES_CACHE: Dict[str, Any] = {}


def _calc_ema_series(closes: List[float], span: int) -> List[float]:
    if not closes:
        return []
    alpha = 2.0 / (span + 1.0)
    out = [closes[0]]
    for c in closes[1:]:
        out.append(alpha * c + (1.0 - alpha) * out[-1])
    return out


@app.get("/api/v1/klines")
async def api_klines(
    symbol: str = Query(default="BTC"),
    interval: str = Query(default="15m"),
    limit: int = Query(default=80, ge=20, le=200),
    x_app_pin: Optional[str] = Header(default=None, alias="X-App-Pin"),
    authorization: Optional[str] = Header(default=None, alias="Authorization"),
    pin: Optional[str] = Query(default=None),
    token: Optional[str] = Query(default=None),
) -> Dict[str, Any]:
    is_admin = _is_admin_authed(x_app_pin, authorization, pin, token)
    import urllib.request

    allowed_intervals = {"1m", "5m", "15m", "1h", "4h"}
    if interval not in allowed_intervals:
        interval = "15m"
    coin = symbol.upper().split("/")[0].replace("USDT", "").strip() or "BTC"
    raw_sym = f"{coin}USDT"
    norm_sym = f"{coin}/USDT:USDT"
    cache_key = f"{raw_sym}:{interval}:{limit}"
    now_ts = time.time()

    open_positions: Dict[str, Any] = load_json_safe(POSITIONS_FILE, {})
    pos_info = open_positions.get(norm_sym)
    pos_overlay = None
    if is_admin and isinstance(pos_info, dict):
        pos_overlay = {
            "side": pos_info.get("side"),
            "entry": float(pos_info.get("entry_price") or 0),
            "tp": float(pos_info.get("tp") or 0),
            "sl": float(pos_info.get("sl") or 0),
        }

    cached = _KLINES_CACHE.get(cache_key)
    if cached and (now_ts - cached[0]) < 15.0:
        res = dict(cached[1])
        res["position"] = pos_overlay
        return res

    url = f"https://fapi.binance.com/fapi/v1/klines?symbol={raw_sym}&interval={interval}&limit={limit}"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Vexor-V18/1.0"})
        with urllib.request.urlopen(req, timeout=6) as resp:
            raw_klines = json.loads(resp.read().decode("utf-8"))
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Binance klines fetch failed: {exc}")

    candles = []
    closes = []
    times = []
    for k in raw_klines:
        t_sec = int(int(k[0]) // 1000)
        o, h, l, c = float(k[1]), float(k[2]), float(k[3]), float(k[4])
        candles.append({"time": t_sec, "open": o, "high": h, "low": l, "close": c})
        closes.append(c)
        times.append(t_sec)

    e21_vals = _calc_ema_series(closes, 21)
    e50_vals = _calc_ema_series(closes, 50)
    ema21 = [{"time": times[i], "value": round(e21_vals[i], 6)} for i in range(len(times))]
    ema50 = [{"time": times[i], "value": round(e50_vals[i], 6)} for i in range(len(times))]

    payload = {
        "symbol": norm_sym,
        "coin": coin,
        "interval": interval,
        "candles": candles,
        "ema21": ema21,
        "ema50": ema50,
        "position": pos_overlay if is_admin else None,
    }
    _KLINES_CACHE[cache_key] = (now_ts, payload)
    if not is_admin:
        return {**payload, "position": None}
    return payload


@app.post("/api/v1/trade/command", dependencies=[Depends(require_auth)])
async def api_trade_command(req: TradeCommandRequest) -> Dict[str, Any]:
    now_iso = datetime.now(timezone.utc).isoformat()
    open_positions: Dict[str, Any] = load_json_safe(POSITIONS_FILE, {})
    live_prices: Dict[str, Any] = load_json_safe(LIVE_PRICES_FILE, {})

    def _norm_side(raw_side: Optional[str], default_side: str = "BUY") -> str:
        if not raw_side:
            return default_side
        s = raw_side.upper()
        if s == "LONG":
            return "BUY"
        if s == "SHORT":
            return "SELL"
        return s

    commands_to_append: List[Dict[str, Any]] = []

    if req.action == "CLOSE_ALL":
        for sym in list(open_positions.keys()):
            commands_to_append.append(
                {
                    "action": "CLOSE_POSITION",
                    "symbol": sym,
                    "timestamp": now_iso,
                }
            )
    else:
        if not req.symbol or not req.symbol.strip():
            raise HTTPException(status_code=400, detail=f"'symbol' is required for action {req.action}.")
        sym = normalize_symbol(req.symbol)

        if req.action == "CLOSE_POSITION":
            commands_to_append.append(
                {
                    "action": "CLOSE_POSITION",
                    "symbol": sym,
                    "timestamp": now_iso,
                }
            )

        elif req.action == "UPDATE_TPSL":
            tp_val = float(req.tp or 0.0)
            sl_val = float(req.sl or 0.0)
            if tp_val <= 0.0 and sl_val <= 0.0:
                raise HTTPException(status_code=400, detail="UPDATE_TPSL requires 'tp' > 0 or 'sl' > 0.")
            existing_side = str((open_positions.get(sym) or {}).get("side", "BUY")).upper()
            side = _norm_side(req.side, default_side=existing_side)
            commands_to_append.append(
                {
                    "action": "UPDATE_TPSL",
                    "symbol": sym,
                    "side": side,
                    "tp": tp_val,
                    "sl": sl_val,
                    "timestamp": now_iso,
                }
            )

        elif req.action == "OPEN_MANUAL":
            side = _norm_side(req.side, default_side="BUY")
            ref_price = float(req.price or 0.0)
            if ref_price <= 0.0:
                ref_price = float(live_prices.get(sym, 0.0) or 0.0)
            if ref_price <= 0.0:
                raise HTTPException(
                    status_code=400,
                    detail=f"Live reference price unavailable for {sym}; pass an explicit 'price' > 0.",
                )
            tp_val = float(req.tp or 0.0)
            sl_val = float(req.sl or 0.0)
            commands_to_append.append(
                {
                    "action": "OPEN_MANUAL",
                    "symbol": sym,
                    "side": side,
                    "price": ref_price,
                    "tp": tp_val,
                    "sl": sl_val,
                    "timestamp": now_iso,
                }
            )

    if req.dry_run:
        return {
            "status": "dry_run_ok",
            "queued": False,
            "queued_count": len(commands_to_append),
            "commands": commands_to_append,
        }

    with _FILE_WRITE_LOCK:
        existing_cmds = load_json_safe(COMMANDS_FILE, [])
        if not isinstance(existing_cmds, list):
            existing_cmds = []
        existing_cmds.extend(commands_to_append)
        atomic_write_json(COMMANDS_FILE, existing_cmds, indent=2)

    return {
        "status": "queued",
        "queued": True,
        "queued_count": len(commands_to_append),
        "commands": commands_to_append,
    }


@app.get("/api/v1/config")
async def api_get_config(
    x_app_pin: Optional[str] = Header(default=None, alias="X-App-Pin"),
    authorization: Optional[str] = Header(default=None, alias="Authorization"),
    pin: Optional[str] = Query(default=None),
    token: Optional[str] = Query(default=None),
) -> Dict[str, Any]:
    if not _is_admin_authed(x_app_pin, authorization, pin, token):
        safe_cfg = {
            "live_mode": False,
            "leverage": 5,
            "max_open_positions": 3,
            "enable_15m_pullback": True,
            "strict_maker_only": True,
        }
        return {
            **safe_cfg,
            "config": safe_cfg,
            "role": "USER_SANDBOX",
            "live_mode_locked": True,
            "editable_fields": [],
        }
    cfg: Dict[str, Any] = load_json_safe(CONFIG_FILE, {})
    return {
        **cfg,
        "config": cfg,
        "role": "ADMIN",
        "live_mode_locked": not bool(cfg.get("live_mode", False)),
        "editable_fields": list(CONFIG_BOUNDS.keys()),
    }


@app.patch("/api/v1/config", dependencies=[Depends(require_auth)])
async def api_patch_config(request: Request) -> Dict[str, Any]:
    try:
        body = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid JSON payload.")

    if not isinstance(body, dict) or not body:
        raise HTTPException(status_code=400, detail="Expected non-empty JSON object of config fields.")

    confirm_live = bool(body.get("confirm_live_ip_whitelisted") is True)
    candidate_updates = body.get("updates") if isinstance(body.get("updates"), dict) else body

    # Strict SIM safety lock: refuse switching live_mode -> True without explicit IP whitelist confirmation
    if "live_mode" in candidate_updates and bool(candidate_updates["live_mode"]) is True and not confirm_live:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=(
                "SIM Safety Lock: Refused setting 'live_mode': true without "
                "'confirm_live_ip_whitelisted': true."
            ),
        )

    validated_updates: Dict[str, Any] = {}
    for key, raw_val in candidate_updates.items():
        if key in ("confirm_live_ip_whitelisted", "updates"):
            continue
        if key not in CONFIG_BOUNDS:
            raise HTTPException(status_code=400, detail=f"Unknown or unsupported config parameter: '{key}'.")

        expected_type, min_v, max_v = CONFIG_BOUNDS[key]
        if expected_type is bool:
            if not isinstance(raw_val, bool):
                raise HTTPException(status_code=400, detail=f"Parameter '{key}' must be a boolean.")
            validated_updates[key] = raw_val
        elif expected_type is int:
            if isinstance(raw_val, bool) or not isinstance(raw_val, (int, float)):
                raise HTTPException(status_code=400, detail=f"Parameter '{key}' must be an integer.")
            ival = int(raw_val)
            if (min_v is not None and ival < min_v) or (max_v is not None and ival > max_v):
                raise HTTPException(status_code=400, detail=f"Parameter '{key}'={ival} outside safe range [{min_v}, {max_v}].")
            validated_updates[key] = ival
        else:
            if isinstance(raw_val, bool) or not isinstance(raw_val, (int, float)):
                raise HTTPException(status_code=400, detail=f"Parameter '{key}' must be numeric.")
            fval = round(float(raw_val), 4)
            if (min_v is not None and fval < min_v) or (max_v is not None and fval > max_v):
                raise HTTPException(status_code=400, detail=f"Parameter '{key}'={fval} outside safe range [{min_v}, {max_v}].")
            validated_updates[key] = fval

    if not validated_updates:
        raise HTTPException(status_code=400, detail="No valid config keys supplied.")

    with _FILE_WRITE_LOCK:
        current_cfg: Dict[str, Any] = load_json_safe(CONFIG_FILE, {})
        current_cfg.update(validated_updates)
        atomic_write_json(CONFIG_FILE, current_cfg, indent=4)

    return {
        **current_cfg,
        "config": current_cfg,
        "status": "updated",
        "updated_keys": list(validated_updates.keys()),
        "live_mode_locked": not bool(current_cfg.get("live_mode", False)),
    }


# ─────────────────────────────────────────────────────────────────────────────
# REAL-TIME WEBSOCKET STREAM (/ws/live — 2.0s SNAPSHOT CADENCE)
# ─────────────────────────────────────────────────────────────────────────────
@app.websocket("/ws/live")
async def websocket_live(websocket: WebSocket) -> None:
    provided_pin = extract_provided_pin(
        x_app_pin=websocket.headers.get("x-app-pin"),
        authorization=websocket.headers.get("authorization"),
        query_pin=websocket.query_params.get("pin"),
        query_token=websocket.query_params.get("token"),
    )
    is_admin = verify_pin_value(provided_pin)
    await websocket.accept()
    try:
        while True:
            if is_admin:
                pos = build_positions_payload()
                overview = build_overview_payload(positions_payload=pos)
                radar = build_radar_payload(positions_payload=pos)
                health = build_health_payload(authenticated=True)
            else:
                pos = _build_user_sandbox_positions()
                overview = _build_user_sandbox_overview()
                radar = _build_user_sandbox_radar()
                health = {
                    "status": "ok",
                    "role": "USER_SANDBOX",
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "pin_required": bool(get_configured_pin()),
                    "authenticated": False,
                    "engine_alive": True,
                    "guardian_alive": True,
                    "pwa_ready": True,
                }

            snapshot = {
                "type": "snapshot",
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "overview": overview,
                "positions": pos,
                "radar": radar,
                "health": health,
            }
            await websocket.send_json(snapshot)

            # Wait up to 2.0s while remaining responsive to client ping/disconnect frames
            deadline = time.monotonic() + 2.0
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                try:
                    msg = await asyncio.wait_for(websocket.receive_text(), timeout=remaining)
                    if msg and msg.strip().lower() in ("ping", '{"type":"ping"}'):
                        await websocket.send_json({"type": "pong", "timestamp": datetime.now(timezone.utc).isoformat()})
                except asyncio.TimeoutError:
                    break
    except WebSocketDisconnect:
        return
    except Exception:
        try:
            await websocket.close()
        except Exception:
            pass


# ─────────────────────────────────────────────────────────────────────────────
# STATIC PWA HOSTING (/app & / REDIRECT)
# Dynamically serves mobile_app/www without requiring a server restart when www/ lands.
# ─────────────────────────────────────────────────────────────────────────────
def _serve_www_file(rel_path: str) -> Optional[FileResponse]:
    if not os.path.isdir(WWW_DIR):
        return None
    www_real = os.path.realpath(WWW_DIR)
    candidate = os.path.realpath(os.path.join(www_real, rel_path.lstrip("/")))
    if candidate != www_real and not candidate.startswith(www_real + os.sep):
        raise HTTPException(status_code=403, detail="Forbidden path")

    if os.path.isdir(candidate):
        candidate = os.path.join(candidate, "index.html")
    if not os.path.isfile(candidate):
        return None

    media_type, _ = mimetypes.guess_type(candidate)
    headers: Dict[str, str] = {"Cache-Control": "no-cache"}
    if os.path.basename(candidate) == "sw.js":
        headers["Service-Worker-Allowed"] = "/"
        media_type = "application/javascript"
    elif os.path.basename(candidate) == "manifest.json":
        media_type = "application/manifest+json"

    return FileResponse(candidate, media_type=media_type, headers=headers)


@app.get("/", include_in_schema=False)
async def root_entry():
    landing_file = os.path.join(WORKSPACE, "docs", "index.html")
    if os.path.isfile(landing_file):
        return FileResponse(
            landing_file,
            media_type="text/html",
            headers={"Cache-Control": "no-cache, no-store, must-revalidate"},
        )
    if os.path.isdir(WWW_DIR) and os.path.isfile(os.path.join(WWW_DIR, "index.html")):
        return RedirectResponse(url="/app/index.html", status_code=307)
    return JSONResponse(
        {
            "service": "x.ANTIGRAVITY // Sovereign V18 Mobile API",
            "status": "online",
            "port": DEFAULT_PORT,
            "pwa_mounted_at": "/app/",
            "pwa_ready": os.path.isdir(WWW_DIR),
            "endpoints": [
                "/api/v1/health",
                "/api/v1/overview",
                "/api/v1/positions",
                "/api/v1/radar",
                "/api/v1/trade/command",
                "/api/v1/config",
                "/ws/live",
            ],
        }
    )


@app.get("/landing", include_in_schema=False)
@app.get("/landing/", include_in_schema=False)
async def landing_page():
    landing_file = os.path.join(WORKSPACE, "docs", "index.html")
    if os.path.isfile(landing_file):
        return FileResponse(
            landing_file,
            media_type="text/html",
            headers={"Cache-Control": "no-cache, no-store, must-revalidate"},
        )
    raise HTTPException(status_code=404, detail="Landing page not found")


@app.get("/app", include_in_schema=False)
async def pwa_no_slash():
    return RedirectResponse(url="/app/", status_code=307)


@app.get("/app/", include_in_schema=False)
async def pwa_index():
    resp = _serve_www_file("index.html")
    if resp is not None:
        return resp
    return HTMLResponse(
        content=(
            "<!doctype html><html><head><meta charset='utf-8'>"
            "<meta name='viewport' content='width=device-width,initial-scale=1'>"
            "<title>x.ANTIGRAVITY V18 Mobile</title>"
            "<style>body{background:#05070B;color:#F8FAFC;font-family:-apple-system,sans-serif;"
            "display:flex;align-items:center;justify-content:center;height:100vh;margin:0}</style></head>"
            "<body><div><h3>x.ANTIGRAVITY V18 API ONLINE (:8580)</h3>"
            "<p style='color:#94A3B8'>Awaiting mobile_app/www bundle...</p></div></body></html>"
        ),
        status_code=200,
    )


@app.get("/app/{rel_path:path}", include_in_schema=False)
async def pwa_static_asset(rel_path: str):
    resp = _serve_www_file(rel_path or "index.html")
    if resp is not None:
        return resp
    raise HTTPException(status_code=404, detail=f"Asset '/app/{rel_path}' not found")


# Root-level convenience fallbacks in case PWA HTML references /manifest.json, /sw.js, or /assets/*
@app.get("/manifest.json", include_in_schema=False)
async def root_manifest():
    resp = _serve_www_file("manifest.json")
    if resp is not None:
        return resp
    raise HTTPException(status_code=404, detail="manifest.json not found")


@app.get("/sw.js", include_in_schema=False)
async def root_sw():
    resp = _serve_www_file("sw.js")
    if resp is not None:
        return resp
    raise HTTPException(status_code=404, detail="sw.js not found")


@app.get("/assets/{rel_path:path}", include_in_schema=False)
async def root_assets(rel_path: str):
    resp = _serve_www_file(os.path.join("assets", rel_path))
    if resp is not None:
        return resp
    raise HTTPException(status_code=404, detail=f"Asset '/assets/{rel_path}' not found")


if __name__ == "__main__":
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=DEFAULT_PORT,
        log_level="info",
        access_log=True,
    )
