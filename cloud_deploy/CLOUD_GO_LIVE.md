# Sovereign V18 — Cloud VPS Go-Live Runbook (Ubuntu 24.04 LTS)

This runbook takes **Sovereign V18** (`run_v18_async.py`, `v18_autonomous_guardian.py`, and `v18_mobile_api.py` on `:8580`) from local macOS simulation to an institutional, low-latency, 24/7 Ubuntu 24.04 Cloud VPS with Binance Futures IP whitelisting and the **BNB 10% Futures fee discount**.

---

## 1. VPS Region & Sizing Selection

Binance USDⓈ-M Futures matching engines sit in **AWS Tokyo (`ap-northeast-1`)**. Pick a non-restricted region with a **static IPv4 address**:

| Region | Recommended Providers | Typical RTT to `fapi.binance.com` | Notes |
|---|---|---|---|
| **Tokyo (Best)** | AWS Lightsail/EC2 `ap-northeast-1`, Vultr Tokyo, Linode Tokyo | **2 – 5 ms** | Lowest Post-Only Maker (`GTX`) queue latency |
| **Frankfurt (EU)** | Hetzner Cloud Falkenstein/Nuremberg, Vultr Frankfurt, AWS `eu-central-1` | **12 – 22 ms** | Very low cost, strong EU connectivity |

- **OS:** Ubuntu 24.04 LTS (x86_64 or arm64)
- **Specs:** 2 vCPU, 2–4 GB RAM, 25+ GB NVMe SSD
- **Time Sync:** `deploy_cloud_ubuntu.sh` installs & enables `chrony` (UTC) so signed Binance Futures requests stay well inside `recvWindow=10000`.

---

## 2. Upload Workspace & One-Command Provisioning

From your local Mac (excluding `venv/`, `.git/`, and local logs):

```bash
rsync -avz \
  --exclude 'venv/' --exclude '.git/' --exclude '__pycache__/' \
  --exclude 'node_modules/' --exclude 'mobile_app/ios/' --exclude 'mobile_app/android/' \
  --exclude '*.log' \
  /Users/mamunjan/.gemini/antigravity/scratch/new_workspace/ \
  ubuntu@<VPS_STATIC_IP>:~/sovereign-v18-src/
```

SSH into the VPS and run the automated installer:

```bash
ssh ubuntu@<VPS_STATIC_IP>
cd ~/sovereign-v18-src
sudo bash cloud_deploy/deploy_cloud_ubuntu.sh
```

> **Firewall Locking (Optional):** To restrict SSH and `:8580` to your own IP only, pass `--ip-allow <YOUR_HOME_IP>`. By default, `deploy_cloud_ubuntu.sh` enables UFW allowing only SSH (rate-limited) and `8580/tcp` (Mobile API + PWA), while keeping Streamlit (`8506`) closed to the public internet.

### Configure Secrets (`.env`) on the VPS

Create `/opt/sovereign-v18/.env` with strict `600` permissions (never commit `.env` to git):

```bash
sudo nano /opt/sovereign-v18/.env
sudo chown sovereign:sovereign /opt/sovereign-v18/.env
sudo chmod 600 /opt/sovereign-v18/.env
```

Required variables:
```env
BINANCE_API_KEY=<your_futures_api_key>
BINANCE_SECRET=<your_futures_api_secret>
TELEGRAM_BOT_TOKEN=<your_telegram_bot_token>
TELEGRAM_CHAT_ID=<your_telegram_chat_id>
GEMINI_API_KEY=<optional_gemini_api_key>
MOBILE_APP_PIN=<strong_6_to_12_char_pin_for_mobile_api>
```

Restart the three systemd units after updating `.env`:
```bash
sudo systemctl restart sovereign-v18 sovereign-guardian sovereign-mobile-api
```

---

## 3. Binance API Key & Static IP Whitelist

1. Find your VPS static IPv4:
   ```bash
   curl -4 https://api.ipify.org && echo
   ```
2. In **Binance → Account → API Management → Create API (System Generated)**:
   - Label: `sovereign-v18-cloud`
   - Select **Restrict access to trusted IPs only (Recommended)** and paste `<VPS_STATIC_IP>`.
   - Permissions:
     - ✅ **Enable Reading**
     - ✅ **Enable Futures**
     - ❌ **NEVER enable Withdrawals**, Universal Transfer, or Margin Loan.
3. Save the API Key and Secret into `/opt/sovereign-v18/.env`.

---

## 4. Enable BNB 10% USDⓈ-M Futures Fee Discount

Sovereign V18 uses **Post-Only Maker (`GTX`)** entries (`0.020%`) and Maker Limit Tier-1 / Tier-2 profit banks (`0.020%`). Holding a small BNB balance in your **USDⓈ-M Futures Wallet** unlocks an automatic **10% fee discount**:

| Order Type | Standard VIP0 Fee | With BNB 10% Discount | Round-Trip Savings |
|---|---:|---:|---|
| **Maker (`GTX` / Limit TP)** | `0.020%` | **`0.018%`** | Maker+Maker RT: `0.040% → 0.036%` |
| **Taker (Market / Stop)** | `0.040%` | **`0.036%`** | Maker+Taker RT: `0.060% → 0.054%` |

Steps on Binance:
1. Buy ~$15–$25 worth of **BNB** on Spot (enough for months of futures fees on a $100–$1,000 account).
2. Transfer that BNB from **Spot Wallet → USDⓈ-M Futures Wallet**.
3. Open **USDⓈ-M Futures → Preferences (gear icon) → Fee Deduction** and enable **Use BNB for Fees (10% Discount)**.
4. Keep **Single-Asset Mode** enabled (Sovereign V18 enforces `ISOLATED` margin per symbol automatically in `execute_live_order()`).

---

## 5. Optional HTTPS Reverse Proxy (Caddy) for Mobile PWA / 5G

iOS Safari "Add to Home Screen" PWAs and `wss://` WebSockets work best over HTTPS if you point a domain (e.g. `v18.yourdomain.com`) to `<VPS_STATIC_IP>`:

```bash
sudo apt-get install -y caddy
sudo ufw allow 80/tcp && sudo ufw allow 443/tcp
sudo tee /etc/caddy/Caddyfile >/dev/null <<'EOF'
v18.yourdomain.com {
    reverse_proxy 127.0.0.1:8580
}
EOF
sudo systemctl reload caddy
```
Then open `https://v18.yourdomain.com/app` on your iPhone/Android and enter your `MOBILE_APP_PIN`.

---

## 6. Controlled SIM → LIVE Cutover Checklist

`deploy_cloud_ubuntu.sh` intentionally forces `"live_mode": false` on deploy. Run in **Cloud SIM Mode** for at least **24 hours** first and verify every item below:

- [ ] `sudo systemctl status sovereign-v18 sovereign-guardian sovereign-mobile-api` — all 3 `active (running)`
- [ ] `curl -fsS http://127.0.0.1:8580/api/v1/health` returns `engine_alive: true`, `guardian_alive: true`
- [ ] Telegram `/status` replies with `Cloud: ☁️ 24/7 VPS` and live scanning telemetry
- [ ] `MOBILE_APP_PIN` is set in `/opt/sovereign-v18/.env`
- [ ] Binance API key is locked strictly to `<VPS_STATIC_IP>` with Withdrawals **disabled**
- [ ] BNB is funded in USDⓈ-M Futures Wallet and **10% BNB fee discount** is active
- [ ] Walk-forward audit passes: `/opt/sovereign-v18/venv/bin/python3 /opt/sovereign-v18/v18_walkforward_auditor.py --days 5`

### Flipping to Live Mode

When ready, edit `/opt/sovereign-v18/v18_config.json` (set `"live_mode": true`, start with conservative `major_tier_risk_pct: 5.0` and `max_daily_loss_pct: 5.0`), then restart the engine:

```bash
sudo systemctl restart sovereign-v18.service
tail -f /opt/sovereign-v18/v18_fresh.log
```

### Emergency Kill-Switch & Instant Rollback

1. **Close all positions immediately:** Send `/close ALL` in Telegram OR tap **Emergency Close All** in the Mobile App.
2. **Halt engine immediately:**
   ```bash
   sudo systemctl stop sovereign-v18.service
   ```
3. **Return to SIM mode:** Set `"live_mode": false` in `/opt/sovereign-v18/v18_config.json` and `sudo systemctl start sovereign-v18.service`.
