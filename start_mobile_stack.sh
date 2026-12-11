#!/usr/bin/env bash
# ──────────────────────────────────────────────────────────────────────────────
# x.ANTIGRAVITY PRIME V18 — Unified Sovereign + Mobile Stack Launcher
# ──────────────────────────────────────────────────────────────────────────────
# Safely verifies & launches the complete 4-daemon V18 stack WITHOUT restarting
# or interrupting any already-healthy processes (preserving active positions):
#   1. run_v18_async.py           — V18 OrderFlow Execution Engine
#   2. v18_autonomous_guardian.py — 24/7 Self-Optimizer & Watchdog
#   3. dashboard_v18.py (:8506)   — Streamlit Desktop Mission Console
#   4. v18_mobile_api.py (:8580)  — Mobile FastAPI Telemetry + Standalone PWA
#
# Usage:
#   ./start_mobile_stack.sh            # Start any missing services & verify all
#   ./start_mobile_stack.sh --status   # Read-only health check & mobile URL/QR
# ──────────────────────────────────────────────────────────────────────────────

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_DIR="${WORKSPACE_DIR:-$SCRIPT_DIR}"
VENV_PYTHON="$WORKSPACE_DIR/venv/bin/python3"
VENV_STREAMLIT="$WORKSPACE_DIR/venv/bin/streamlit"
DASHBOARD_PORT="${DASHBOARD_PORT:-8506}"
MOBILE_PORT="${MOBILE_PORT:-8580}"
STATUS_ONLY=false

if [[ "${1:-}" == "--status" || "${1:-}" == "--check" ]]; then
  STATUS_ONLY=true
fi

if [[ ! -x "$VENV_PYTHON" ]]; then
  VENV_PYTHON="$(command -v python3 || echo /usr/bin/python3)"
fi

cd "$WORKSPACE_DIR" || exit 1

# ANSI styling
BOLD="\033[1m"
DIM="\033[2m"
GREEN="\033[0;32m"
CYAN="\033[0;36m"
YELLOW="\033[1;33m"
RED="\033[0;31m"
RESET="\033[0m"

detect_lan_ip() {
  local ip=""
  if [[ "$(uname -s)" == "Darwin" ]]; then
    for iface in en0 en1 en2 bridge0; do
      ip="$(ipconfig getifaddr "$iface" 2>/dev/null || true)"
      if [[ -n "$ip" && "$ip" != "127.0.0.1" ]]; then
        echo "$ip"
        return 0
      fi
    done
    ip="$(ifconfig 2>/dev/null | awk '/inet / && $2 != "127.0.0.1" {print $2; exit}')"
  else
    ip="$(hostname -I 2>/dev/null | awk '{print $1}')"
    if [[ -z "$ip" ]]; then
      ip="$(ip route get 1.1.1.1 2>/dev/null | awk '{for(i=1;i<=NF;i++) if($i=="src") {print $(i+1); exit}}')"
    fi
  fi
  echo "${ip:-127.0.0.1}"
}

find_python_pid() {
  local script_name="$1"
  pgrep -f "[Pp]ython.*${script_name}" 2>/dev/null | head -n 1 || true
}

check_http_ok() {
  local url="$1"
  curl -fsS --max-time 2 "$url" >/dev/null 2>&1
}

echo -e "${CYAN}${BOLD}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${RESET}"
echo -e "${BOLD}  ⚡ x.ANTIGRAVITY PRIME V18 — SOVEREIGN ENGINE & MOBILE STACK LAUNCHER${RESET}"
echo -e "${CYAN}${BOLD}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${RESET}"

# Read live_mode safely from v18_config.json
TRADING_MODE="$("$VENV_PYTHON" -c '
import json, pathlib
p = pathlib.Path("v18_config.json")
if p.exists():
    d = json.loads(p.read_text())
    print("LIVE MAINNET" if d.get("live_mode") else "SIMULATION SAFE")
else:
    print("SIMULATION SAFE")
' 2>/dev/null || echo "SIMULATION SAFE")"

echo -e "  Workspace : ${DIM}${WORKSPACE_DIR}${RESET}"
echo -e "  Mode      : ${YELLOW}${BOLD}${TRADING_MODE}${RESET}"
echo ""

# ── 1. V18 OrderFlow Execution Engine (run_v18_async.py) ─────────────────────
ENGINE_PID="$(find_python_pid "run_v18_async.py")"
if [[ -n "$ENGINE_PID" ]]; then
  echo -e "  ${GREEN}✔ [1/4] OrderFlow Engine${RESET}      already healthy (PID ${BOLD}${ENGINE_PID}${RESET}) — preserved untouched"
elif [[ "$STATUS_ONLY" == "true" ]]; then
  echo -e "  ${RED}✘ [1/4] OrderFlow Engine${RESET}      not running (status-only mode)"
else
  echo -e "  ${YELLOW}➜ [1/4] OrderFlow Engine${RESET}      starting run_v18_async.py..."
  if [[ "$(uname -s)" == "Darwin" && -x "/usr/bin/caffeinate" ]]; then
    PYTHONUNBUFFERED=1 nohup /usr/bin/caffeinate -dimsu "$VENV_PYTHON" -u "$WORKSPACE_DIR/run_v18_async.py" >> "$WORKSPACE_DIR/v18_fresh.log" 2>&1 &
  else
    PYTHONUNBUFFERED=1 nohup "$VENV_PYTHON" -u "$WORKSPACE_DIR/run_v18_async.py" >> "$WORKSPACE_DIR/v18_fresh.log" 2>&1 &
  fi
  sleep 2
  ENGINE_PID="$(find_python_pid "run_v18_async.py")"
  echo -e "  ${GREEN}✔ [1/4] OrderFlow Engine${RESET}      launched (PID ${BOLD}${ENGINE_PID:-pending}${RESET})"
fi

# ── 2. V18 Autonomous Guardian (v18_autonomous_guardian.py) ──────────────────
GUARDIAN_PID="$(find_python_pid "v18_autonomous_guardian.py")"
if [[ -n "$GUARDIAN_PID" ]]; then
  echo -e "  ${GREEN}✔ [2/4] Autonomous Guardian${RESET}   already healthy (PID ${BOLD}${GUARDIAN_PID}${RESET}) — preserved untouched"
elif [[ "$STATUS_ONLY" == "true" ]]; then
  echo -e "  ${RED}✘ [2/4] Autonomous Guardian${RESET}   not running (status-only mode)"
else
  echo -e "  ${YELLOW}➜ [2/4] Autonomous Guardian${RESET}   starting v18_autonomous_guardian.py..."
  if [[ "$(uname -s)" == "Darwin" && -x "/usr/bin/caffeinate" ]]; then
    PYTHONUNBUFFERED=1 nohup /usr/bin/caffeinate -is "$VENV_PYTHON" -u "$WORKSPACE_DIR/v18_autonomous_guardian.py" >> "$WORKSPACE_DIR/v18_guardian.log" 2>&1 &
  else
    PYTHONUNBUFFERED=1 nohup "$VENV_PYTHON" -u "$WORKSPACE_DIR/v18_autonomous_guardian.py" >> "$WORKSPACE_DIR/v18_guardian.log" 2>&1 &
  fi
  sleep 1
  GUARDIAN_PID="$(find_python_pid "v18_autonomous_guardian.py")"
  echo -e "  ${GREEN}✔ [2/4] Autonomous Guardian${RESET}   launched (PID ${BOLD}${GUARDIAN_PID:-pending}${RESET})"
fi

# ── 3. Streamlit Mission Console (dashboard_v18.py on :8506) ─────────────────
DASHBOARD_PID="$(pgrep -f "dashboard_v18.py" 2>/dev/null | head -n 1 || true)"
if [[ -n "$DASHBOARD_PID" ]] || check_http_ok "http://127.0.0.1:${DASHBOARD_PORT}/_stcore/health"; then
  echo -e "  ${GREEN}✔ [3/4] Desktop Console :${DASHBOARD_PORT}${RESET} already healthy (PID ${BOLD}${DASHBOARD_PID:-active}${RESET}) — preserved untouched"
elif [[ "$STATUS_ONLY" == "true" ]]; then
  echo -e "  ${RED}✘ [3/4] Desktop Console :${DASHBOARD_PORT}${RESET} not running (status-only mode)"
elif [[ -x "$VENV_STREAMLIT" && -f "$WORKSPACE_DIR/dashboard_v18.py" ]]; then
  echo -e "  ${YELLOW}➜ [3/4] Desktop Console :${DASHBOARD_PORT}${RESET} starting dashboard_v18.py..."
  PYTHONUNBUFFERED=1 nohup "$VENV_STREAMLIT" run "$WORKSPACE_DIR/dashboard_v18.py" \
    --server.port "$DASHBOARD_PORT" \
    --server.address 0.0.0.0 \
    --server.headless true >> "$WORKSPACE_DIR/dashboard_v18.log" 2>&1 &
  sleep 2
  DASHBOARD_PID="$(pgrep -f "dashboard_v18.py" 2>/dev/null | head -n 1 || true)"
  echo -e "  ${GREEN}✔ [3/4] Desktop Console :${DASHBOARD_PORT}${RESET} launched (PID ${BOLD}${DASHBOARD_PID:-pending}${RESET})"
else
  echo -e "  ${YELLOW}⚠ [3/4] Desktop Console :${DASHBOARD_PORT}${RESET} streamlit or dashboard_v18.py not found, skipping"
fi

# ── 4. Mobile FastAPI + PWA Host (v18_mobile_api.py on :8580) ────────────────
MOBILE_PID="$(find_python_pid "v18_mobile_api.py")"
if [[ -z "$MOBILE_PID" ]]; then
  MOBILE_PID="$(pgrep -f "uvicorn.*v18_mobile_api" 2>/dev/null | head -n 1 || true)"
fi

if check_http_ok "http://127.0.0.1:${MOBILE_PORT}/api/v1/health"; then
  echo -e "  ${GREEN}✔ [4/4] Mobile API & PWA :${MOBILE_PORT}${RESET} already healthy (PID ${BOLD}${MOBILE_PID:-active}${RESET}) — preserved untouched"
elif [[ "$STATUS_ONLY" == "true" ]]; then
  echo -e "  ${RED}✘ [4/4] Mobile API & PWA :${MOBILE_PORT}${RESET} not responding on :${MOBILE_PORT} (status-only mode)"
elif [[ -f "$WORKSPACE_DIR/v18_mobile_api.py" ]]; then
  if [[ -n "$MOBILE_PID" ]]; then
    echo -e "  ${YELLOW}… [4/4] Mobile API & PWA :${MOBILE_PORT}${RESET} process ${MOBILE_PID} detected, waiting for health endpoint..."
  else
    echo -e "  ${YELLOW}➜ [4/4] Mobile API & PWA :${MOBILE_PORT}${RESET} starting v18_mobile_api.py on 0.0.0.0:${MOBILE_PORT}..."
    PYTHONUNBUFFERED=1 nohup "$VENV_PYTHON" -u "$WORKSPACE_DIR/v18_mobile_api.py" >> "$WORKSPACE_DIR/v18_mobile_api.log" 2>&1 &
  fi
  for _ in {1..16}; do
    if check_http_ok "http://127.0.0.1:${MOBILE_PORT}/api/v1/health"; then
      break
    fi
    sleep 0.5
  done
  MOBILE_PID="$(find_python_pid "v18_mobile_api.py")"
  if check_http_ok "http://127.0.0.1:${MOBILE_PORT}/api/v1/health"; then
    echo -e "  ${GREEN}✔ [4/4] Mobile API & PWA :${MOBILE_PORT}${RESET} live & verified (PID ${BOLD}${MOBILE_PID:-active}${RESET})"
  else
    echo -e "  ${YELLOW}⚠ [4/4] Mobile API & PWA :${MOBILE_PORT}${RESET} started (check v18_mobile_api.log if port ${MOBILE_PORT} is still warming up)"
  fi
else
  echo -e "  ${YELLOW}⚠ [4/4] Mobile API & PWA :${MOBILE_PORT}${RESET} v18_mobile_api.py not yet present in workspace"
fi

# ── Print iPhone / Android Wi-Fi Launch URL, QR Code & Install Guide ─────────
LAN_IP="$(detect_lan_ip)"
MOBILE_WIFI_URL="http://${LAN_IP}:${MOBILE_PORT}/app"
MOBILE_LOCAL_URL="http://127.0.0.1:${MOBILE_PORT}/app"
DESKTOP_WIFI_URL="http://${LAN_IP}:${DASHBOARD_PORT}"

echo ""
echo -e "${CYAN}${BOLD}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${RESET}"
echo -e "${BOLD}  📱 INSTANT iPHONE / ANDROID MOBILE APP ACCESS (SAME WI-FI)${RESET}"
echo -e "${CYAN}${BOLD}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${RESET}"
echo -e "  iPhone / Android Wi-Fi URL :  ${GREEN}${BOLD}${MOBILE_WIFI_URL}${RESET}"
echo -e "  Local Mac Mobile Preview   :  ${CYAN}${MOBILE_LOCAL_URL}${RESET}"
echo -e "  Mobile Health Telemetry    :  ${DIM}http://${LAN_IP}:${MOBILE_PORT}/api/v1/health${RESET}"
echo -e "  Desktop Mission Console    :  ${DIM}${DESKTOP_WIFI_URL}${RESET}"
echo ""

# Render scannable terminal QR code using macOS CoreImage Swift bridge or Python qrcode if available
RENDERED_QR=false
if command -v qrencode >/dev/null 2>&1; then
  qrencode -t ANSIUTF8 -m 2 "$MOBILE_WIFI_URL" && RENDERED_QR=true
elif "$VENV_PYTHON" -c "import qrcode" >/dev/null 2>&1; then
  "$VENV_PYTHON" - "$MOBILE_WIFI_URL" <<'PYEOF' && RENDERED_QR=true
import sys, qrcode
qr = qrcode.QRCode(border=2)
qr.add_data(sys.argv[1])
qr.make(fit=True)
qr.print_ascii(invert=True)
PYEOF
elif [[ "$(uname -s)" == "Darwin" ]] && command -v swift >/dev/null 2>&1; then
  # Zero-dependency macOS CoreImage terminal QR generator
  swift - "$MOBILE_WIFI_URL" <<'SWIFTEOF' 2>/dev/null && RENDERED_QR=true || true
import Foundation
import CoreImage

guard CommandLine.arguments.count > 1,
      let data = CommandLine.arguments[1].data(using: .utf8),
      let filter = CIFilter(name: "CIQRCodeGenerator") else { exit(1) }
filter.setValue(data, forKey: "inputMessage")
filter.setValue("M", forKey: "inputCorrectionLevel")
guard let img = filter.outputImage else { exit(1) }
let ctx = CIContext()
let w = Int(img.extent.width)
let h = Int(img.extent.height)
var bitmap = [UInt8](repeating: 0, count: w * h * 4)
ctx.render(img, toBitmap: &bitmap, rowBytes: w * 4, bounds: img.extent, format: .RGBA8, colorSpace: CGColorSpaceCreateDeviceRGB())
func isDark(_ x: Int, _ y: Int) -> Bool {
    if x < 0 || y < 0 || x >= w || y >= h { return false }
    let idx = ((h - 1 - y) * w + x) * 4
    return bitmap[idx] < 128
}
let pad = 2
var y = -pad
while y < h + pad {
    var line = "    "
    for x in (-pad)..<(w + pad) {
        let top = isDark(x, y)
        let bot = isDark(x, y + 1)
        if top && bot { line += " " }
        else if top && !bot { line += "▄" }
        else if !top && bot { line += "▀" }
        else { line += "█" }
    }
    print(line)
    y += 2
}
SWIFTEOF
fi

if [[ "$RENDERED_QR" == "true" ]]; then
  echo -e "    ${DIM}▲ Scan with your iPhone Camera to launch Antigravity V18 instantly${RESET}"
  echo ""
fi

echo -e "  ${BOLD}10-Second iPhone Full-Screen Native PWA Install:${RESET}"
echo -e "    1. Connect your iPhone to the same Wi-Fi network as this machine."
echo -e "    2. Open ${GREEN}${BOLD}${MOBILE_WIFI_URL}${RESET} in ${BOLD}Safari${RESET} (or scan the QR code above)."
echo -e "    3. Tap the ${BOLD}Share${RESET} icon (square with upward arrow) → ${BOLD}Add to Home Screen${RESET} → ${BOLD}Add${RESET}."
echo -e "    4. Launch ${BOLD}Antigravity V18${RESET} from your Home Screen (full-screen OLED, zero browser chrome!)."
echo ""
echo -e "  ${BOLD}Optional App PIN Lock:${RESET}"
echo -e "    Export ${CYAN}MOBILE_APP_PIN=your-secret-pin${RESET} before starting ${CYAN}v18_mobile_api.py${RESET}, then enter"
echo -e "    the same PIN in the mobile app's ${BOLD}Launch / Settings${RESET} tab."
echo -e "${CYAN}${BOLD}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${RESET}"
