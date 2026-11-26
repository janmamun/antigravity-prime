#!/bin/bash
# ──────────────────────────────────────────────────────────────
# Sovereign V18 1-Click Launcher Script (Golden Era + Mission Console)
# ──────────────────────────────────────────────────────────────
WORKSPACE_DIR="/Users/mamunjan/.gemini/antigravity/scratch/new_workspace"

echo "🚀 Starting Sovereign V18 Golden Era System..."
cd "$WORKSPACE_DIR" || exit 1

# Stop previous instances thoroughly and wait for port 8506 to release
pkill -9 -f "run_v18_async.py" 2>/dev/null
pkill -9 -f "v18_autonomous_guardian.py" 2>/dev/null
pkill -9 -f "dashboard_v18.py" 2>/dev/null
pkill -9 -f "8506" 2>/dev/null
sleep 2

# Truncate old logs and start trading engine daemon
: > "$WORKSPACE_DIR/v18_fresh.log"
: > "$WORKSPACE_DIR/v18_guardian.log"
echo "⚡ Launching V18 Golden Era Order Flow Engine (with macOS Sleep Prevention)..."
PYTHONUNBUFFERED=1 nohup /usr/bin/caffeinate -dimsu "$WORKSPACE_DIR/venv/bin/python3" -u "$WORKSPACE_DIR/run_v18_async.py" > "$WORKSPACE_DIR/v18_fresh.log" 2>&1 &
ENGINE_PID=$!
echo "  → Engine running (PID: $ENGINE_PID)"

sleep 3

# Start 24/7 Local Autonomous Guardian & Telegram Command Bridge (Uses 0% Antigravity Quota)
echo "🛡️ Launching V18 Autonomous Guardian (30m Self-Optimizer + Telegram Command Bridge)..."
PYTHONUNBUFFERED=1 nohup "$WORKSPACE_DIR/venv/bin/python3" -u "$WORKSPACE_DIR/v18_autonomous_guardian.py" > "$WORKSPACE_DIR/v18_guardian.log" 2>&1 &
GUARDIAN_PID=$!
echo "  → Autonomous Guardian running (PID: $GUARDIAN_PID)"

# Start Streamlit Mission Console dashboard (bound to 0.0.0.0 so both localhost and 127.0.0.1 work)
echo "📊 Launching x.ANTIGRAVITY V18 Mission Console..."
PYTHONUNBUFFERED=1 nohup "$WORKSPACE_DIR/venv/bin/streamlit" run "$WORKSPACE_DIR/dashboard_v18.py" --server.port 8506 --server.address 0.0.0.0 --server.headless true > "$WORKSPACE_DIR/dashboard_v18.log" 2>&1 &
DASHBOARD_PID=$!
echo "  → Dashboard running (PID: $DASHBOARD_PID)"

sleep 2

# Open in browser
echo "🌐 Opening Mission Console: http://127.0.0.1:8506"
/usr/bin/open "http://127.0.0.1:8506" 2>/dev/null || true

echo "✅ Sovereign V18 Golden Era is fully operational!"
