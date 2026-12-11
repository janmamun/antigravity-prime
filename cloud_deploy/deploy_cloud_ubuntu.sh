#!/usr/bin/env bash
# =============================================================================
# Sovereign V18 — Ubuntu 24.04 LTS Cloud Deployment (Tokyo / Frankfurt VPS)
# Usage (on the VPS, as a sudo-capable user, from the uploaded project folder):
#     sudo bash cloud_deploy/deploy_cloud_ubuntu.sh [--ssh-port 22] [--no-mobile-port] [--ip-allow <your.home.ip>]
#
# - Creates unprivileged `sovereign` user, installs to /opt/sovereign-v18
# - Builds Python venv + installs dependencies
# - Installs & enables systemd units (engine, guardian, mobile API)
# - Configures UFW firewall (SSH + 8580 mobile API only; 8506 stays closed)
# - NEVER enables live trading: v18_config.json "live_mode" is forced to false.
# - NEVER reads or prints .env contents.
# =============================================================================
set -euo pipefail

APP_DIR="/opt/sovereign-v18"
APP_USER="sovereign"
SSH_PORT="22"
OPEN_MOBILE_PORT=1
IP_ALLOW=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --ssh-port) SSH_PORT="$2"; shift 2 ;;
    --no-mobile-port) OPEN_MOBILE_PORT=0; shift ;;
    --ip-allow) IP_ALLOW="$2"; shift 2 ;;
    -h|--help) sed -n '2,12p' "$0"; exit 0 ;;
    *) echo "Unknown option: $1"; exit 1 ;;
  esac
done

if [[ $EUID -ne 0 ]]; then
  echo "❌ Run as root: sudo bash $0"; exit 1
fi

SRC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ ! -f "$SRC_DIR/run_v18_async.py" ]]; then
  echo "❌ Cannot find run_v18_async.py in $SRC_DIR — run this script from the uploaded project."; exit 1
fi

echo "🦅 [1/8] System packages (Ubuntu 24.04)…"
export DEBIAN_FRONTEND=noninteractive
apt-get update -y
apt-get install -y python3 python3-venv python3-pip python3-dev build-essential rsync ufw chrony curl ca-certificates

echo "🕒 [2/8] Time sync (critical for Binance signed requests; max 1s drift)…"
systemctl enable --now chrony
timedatectl set-timezone UTC || true

echo "👤 [3/8] Service user + app directory ($APP_DIR)…"
id -u "$APP_USER" >/dev/null 2>&1 || useradd --system --create-home --shell /usr/sbin/nologin "$APP_USER"
mkdir -p "$APP_DIR"
rsync -a --delete \
  --exclude 'venv/' --exclude '__pycache__/' --exclude '.git/' --exclude 'node_modules/' \
  --exclude 'mobile_app/ios/' --exclude 'mobile_app/android/' --exclude '*.log' \
  --exclude 'v18_walkforward_report.json' \
  "$SRC_DIR/" "$APP_DIR/"

# Preserve secrets: never overwrite a server-side .env, lock permissions
if [[ -f "$APP_DIR/.env" ]]; then
  chmod 600 "$APP_DIR/.env"
else
  echo "⚠️  No .env found. Create $APP_DIR/.env (chmod 600) with BINANCE_API_KEY, BINANCE_SECRET, TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID, MOBILE_APP_PIN."
fi

echo "🐍 [4/8] Python virtualenv + dependencies…"
python3 -m venv "$APP_DIR/venv"
"$APP_DIR/venv/bin/pip" install --upgrade pip wheel
"$APP_DIR/venv/bin/pip" install ccxt pandas numpy python-dotenv httpx psutil requests \
  fastapi "uvicorn[standard]" websockets streamlit || true
[[ -f "$APP_DIR/requirements.txt" ]] && "$APP_DIR/venv/bin/pip" install -r "$APP_DIR/requirements.txt" || true

echo "🛡️  [5/8] Enforcing SIM safety (live_mode=false) until you flip it deliberately…"
"$APP_DIR/venv/bin/python3" - <<PY
import json, os
p = os.path.join("$APP_DIR", "v18_config.json")
cfg = json.load(open(p)) if os.path.exists(p) else {}
cfg["live_mode"] = False
json.dump(cfg, open(p, "w"), indent=4)
print("   live_mode =", cfg["live_mode"])
PY

# Fresh runtime state files if absent (never touch existing ones)
for f in v18_commands.json; do [[ -f "$APP_DIR/$f" ]] || echo "[]" > "$APP_DIR/$f"; done
touch "$APP_DIR/v18_fresh.log" "$APP_DIR/v18_guardian.log" "$APP_DIR/v18_mobile_api.log"
chown -R "$APP_USER:$APP_USER" "$APP_DIR"

echo "⚙️  [6/8] Installing systemd units…"
for unit in sovereign-v18 sovereign-guardian sovereign-mobile-api; do
  install -m 0644 "$APP_DIR/cloud_deploy/$unit.service" "/etc/systemd/system/$unit.service"
done
# Guardian may restart engine via systemd without a password (scoped sudoers)
cat > /etc/sudoers.d/sovereign-guardian <<EOF
$APP_USER ALL=(root) NOPASSWD: /usr/bin/systemctl restart sovereign-v18.service
EOF
chmod 440 /etc/sudoers.d/sovereign-guardian
visudo -cf /etc/sudoers.d/sovereign-guardian >/dev/null
# Guardian's systemctl call needs NoNewPrivileges off for sudo -> units already omit it for guardian
systemctl daemon-reload
systemctl enable sovereign-v18.service sovereign-guardian.service sovereign-mobile-api.service

echo "🔥 [7/8] UFW firewall…"
ufw --force reset >/dev/null
ufw default deny incoming
ufw default allow outgoing
if [[ -n "$IP_ALLOW" ]]; then
  ufw allow from "$IP_ALLOW" to any port "$SSH_PORT" proto tcp
  [[ "$OPEN_MOBILE_PORT" == "1" ]] && ufw allow from "$IP_ALLOW" to any port 8580 proto tcp
else
  ufw limit "$SSH_PORT"/tcp
  [[ "$OPEN_MOBILE_PORT" == "1" ]] && ufw allow 8580/tcp comment 'V18 mobile API (PIN protected)'
fi
ufw --force enable
ufw status verbose

echo "🚀 [8/8] Starting services…"
systemctl restart sovereign-v18.service
sleep 3
systemctl restart sovereign-guardian.service
systemctl restart sovereign-mobile-api.service
sleep 4

echo
systemctl --no-pager --lines=0 status sovereign-v18.service sovereign-guardian.service sovereign-mobile-api.service || true
PUBIP="$(curl -fsS --max-time 5 https://api.ipify.org || echo '<unknown>')"
echo
echo "✅ Deployed. Mode: SIM (live_mode=false)."
echo "   Binance API IP whitelist → add this VPS IP: $PUBIP"
echo "   Mobile app → http://$PUBIP:8580/app   (set MOBILE_APP_PIN in $APP_DIR/.env)"
echo "   Logs: journalctl -u sovereign-v18 -f   |   tail -f $APP_DIR/v18_fresh.log"
echo "   Next: read cloud_deploy/CLOUD_GO_LIVE.md before enabling live_mode."
