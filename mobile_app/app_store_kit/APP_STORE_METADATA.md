# Apple App Store Connect — Submission Metadata & Review Kit

Ready-to-paste submission sheet for **Antigravity V18** (`com.antigravity.sovereignv18`) in [App Store Connect](https://appstoreconnect.apple.com).

---

## 1. App Information

| Field | Value | Limit / Notes |
| :--- | :--- | :--- |
| **Name** | `Antigravity V18` | 15 / 30 chars |
| **Subtitle** | `Quant Telemetry & Node Control` | 30 / 30 chars |
| **Bundle ID** | `com.antigravity.sovereignv18` | Matches `capacitor.config.json` & `project.pbxproj` |
| **SKU** | `ANTIGRAVITY-V18-IOS` | Internal identifier |
| **Primary Language** | `English (U.S.)` | |
| **Primary Category** | `Developer Tools` | Aligns with Grafana / Termius / Portainer |
| **Secondary Category** | `Utilities` | |
| **Content Rights** | `Does not contain, show, or access third-party content` | |
| **Age Rating** | `4+` (All answers "No" / "None") | |

---

## 2. Version `18.0.0` Listing Copy

### Promotional Text (170 char limit)
```text
Real-time OLED mission control for your self-hosted V18 quantitative simulation & execution node. 2s WebSocket telemetry, equity curves, radar & risk guards.
```

### Keywords (100 char limit, comma-separated, no spaces after commas)
```text
telemetry,quant,server,monitor,dashboard,orderflow,backtest,simulation,devops,node,console,metrics
```

### Description (4000 char limit)
```text
Antigravity V18 is a high-precision mobile telemetry monitor and remote administration console built for developers and quantitative engineers operating their own self-hosted V18 OrderFlow simulation and execution engine.

Designed with a dark institutional OLED Liquid Glass interface, Antigravity V18 connects directly over WebSocket and REST to your self-hosted V18 node—giving you instant visibility into simulation performance, system health, and risk parameters from anywhere.

KEY CAPABILITIES
• Pulse Mission Control: Real-time equity curve trajectory with interactive touch scrubbing, win-rate & profit-factor analytics, fee-efficiency tracking, and daemon health telemetry (Engine, Autonomous Guardian, CPU, RAM, and Battery).
• Position & Free-Roll Monitor: Inspect active simulation or node runners, 50/25/25 structural partial-bank milestones, real-time ROE %, and protective stop-loss / target levels.
• Multi-Asset OrderFlow Radar: Monitor volume-spike multipliers and 30-minute range-box breakout positioning across your node's configured universe.
• Execution Ledger: Filter historical simulation and node logs across All, Wins, and Losses with transparent gross, fee, and net breakdowns.
• Launch & Safety Guard: Connect to local Wi-Fi or TLS-secured cloud endpoints with optional X-App-Pin authentication, adjust risk & volume thresholds, and keep Simulation Shield locked against unintended live changes.

PRIVACY & NON-CUSTODIAL ARCHITECTURE
• Zero Data Collection: Telemetry streams directly between your iPhone and your own self-hosted server. No analytics, tracking SDKs, or developer cloud intermediaries.
• Non-Custodial Infrastructure Tool: Antigravity V18 never custodies funds, never requests or stores exchange API keys on your phone, and offers no brokerage, pooled funds, or paid signal services.
```

### What's New in This Version (`18.0.0`)
```text
Initial App Store release of Antigravity V18 featuring 2-second live WebSocket telemetry, interactive Retina equity curve scrubbing, 13-instrument OrderFlow radar, full execution ledger, and Simulation Shield safety controls.
```

---

## 3. Required URLs & Assets

- **Privacy Policy URL:** `https://<YOUR-HTTPS-DOMAIN>/app/privacy.html` *(built into `mobile_app/www/privacy.html`)*
- **Support URL:** `https://<YOUR-HTTPS-DOMAIN>/app/support.html` *(built into `mobile_app/www/support.html`)*
- **Marketing URL (Optional):** `https://github.com/janmamun/antigravity-prime`
- **App Store Icon (`1024×1024` RGB PNG, zero alpha):**
  - `mobile_app/www/assets/icon-1024.png`
  - Already installed in `mobile_app/ios/App/App/Assets.xcassets/AppIcon.appiconset/AppIcon-512@2x.png`
- **6.7" / 6.9" iPhone Screenshots (`1290×2796` RGB PNG, zero alpha):**
  1. `mobile_app/app_store_kit/screenshots_6.7_1290x2796/01_pulse_mission_control.png`
  2. `mobile_app/app_store_kit/screenshots_6.7_1290x2796/02_orderflow_radar.png`
  3. `mobile_app/app_store_kit/screenshots_6.7_1290x2796/03_execution_ledger.png`
  4. `mobile_app/app_store_kit/screenshots_6.7_1290x2796/04_positions_freeroll.png`
  5. `mobile_app/app_store_kit/screenshots_6.7_1290x2796/05_launch_safety_guard.png`

*(Note: `TARGETED_DEVICE_FAMILY` is set to `1` (iPhone) so App Store Connect only requires the 5 iPhone screenshots above while still allowing iPad and Apple Silicon Mac users to install and run the app seamlessly.)*

---

## 4. App Privacy & Export Compliance Answers

- **App Privacy ("Data Collection"):** Select **No, we do not collect data from this app.** (`PrivacyInfo.xcprivacy` is bundled directly in `Copy Bundle Resources` with `NSPrivacyTracking = false` and empty `NSPrivacyCollectedDataTypes`).
- **Export Compliance:** Automatically satisfied via `ITSAppUsesNonExemptEncryption = false` in `Info.plist` (uses standard iOS HTTPS/TLS only).

---

## 5. App Review Information (Guideline 3.1.5 Companion-Tool Notes)

- **Sign-In Required:** Uncheck (or provide your public HTTPS simulation demo node URL below so Apple Reviewers can test live telemetry in 1 tap).
- **Review Notes (Copy & Paste):**
```text
Antigravity V18 is a self-hosted server telemetry dashboard and remote administration companion tool for developers running their own open-architecture V18 simulation/execution daemon (similar in architecture and category to Grafana, Portainer, or Termius).

Compliance Summary:
1. Non-Custodial: The app does NOT custody user funds, accept deposits, or process payments.
2. Zero Credentials Stored: No exchange API keys or private keys are entered into or stored by the mobile app.
3. No Brokerage or Paid Signals: The app does not broker trades on behalf of users and contains no paid signal subscriptions or in-app purchases.
4. Built-in Offline/Simulation Telemetry: Even without a custom server configured, all 5 screens (Pulse, Positions, Radar, Ledger, Launch) can be inspected immediately using the built-in simulation telemetry cache, or connected to our live read/simulation demo node:
   • Demo Server Endpoint (Launch tab -> V18 Mobile API Base URL): https://<YOUR-HTTPS-DEMO-DOMAIN>
   • Optional App PIN: <LEAVE-BLANK-OR-DEMO-PIN>
   • Mode: SIMULATION SHIELD LOCKED (live_mode: false, 100% paper simulation)
```
