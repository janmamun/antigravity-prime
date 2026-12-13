# x.ANTIGRAVITY PRIME V18 — Mobile & App Store Launch Guide

Complete production launch runbook for **Antigravity V18** (`com.antigravity.sovereignv18`), covering:
1. **Instant Today (Zero App Store Wait):** 10-second full-screen standalone PWA install on iPhone & Android over Wi-Fi or Cloud HTTPS.
2. **Native iOS TestFlight & App Store Launch:** Capacitor 7 Xcode workspace signing, `PrivacyInfo.xcprivacy`, App Store Guideline 3.1.5 / financial companion-tool compliance positioning, and TestFlight upload.
3. **Native Android APK Sideload & Google Play Launch:** Keystore generation, `network_security_config.xml`, `./gradlew assembleRelease` (APK), and `./gradlew bundleRelease` (Play Console AAB).

---

## Launch Path Comparison

| Launch Track | Time to Phone | Distribution | Best For |
| :--- | :--- | :--- | :--- |
| **1. Standalone PWA (`:8580/app`)** | **10 seconds** | Safari *Add to Home Screen* / Chrome *Install* | Immediate daily trading control on personal iPhone/Android (LAN, Tailscale, or Cloud HTTPS) |
| **2. iOS TestFlight / App Store** | **15 min** (TestFlight internal) / **24–48h** (Store review) | Xcode Archive → App Store Connect | Native iOS binary (`WKWebView`), FaceID/keychain ecosystem, up to 100 internal TestFlight testers immediately |
| **3. Android APK / Google Play** | **2 min** (Signed APK) / **24–72h** (Play Console AAB) | Direct `.apk` install or Google Play Internal/Production track | Instant Android phone install or public Play Store listing |

---

## 1. Instant Today (Zero App Store Wait — 10-Second iPhone & Android Install)

Antigravity V18 ships with a standalone Progressive Web App (`manifest.json` + `sw.js` + iOS Dynamic Island safe-area OLED chrome) hosted directly by `v18_mobile_api.py` on port `8580`.

### 1.1 Local Wi-Fi Launch (Mac / Home Server)

From the workspace root, run the non-destructive stack launcher (it preserves any running `run_v18_async.py` trades without restarting healthy daemons):

```bash
cd /Users/mamunjan/.gemini/antigravity/scratch/new_workspace
./start_mobile_stack.sh
```

The launcher verifies all 4 services (`run_v18_async.py`, `v18_autonomous_guardian.py`, `dashboard_v18.py` on `:8506`, and `v18_mobile_api.py` on `:8580`), prints your exact LAN URL (`http://<LAN-IP>:8580/app`), and renders a scannable terminal QR code.

#### Install on iPhone (iOS Safari — 10 Seconds)
1. Connect your iPhone to the **same Wi-Fi network** as your V18 machine (or connect via **Tailscale** from anywhere on 5G/LTE).
2. Scan the terminal QR code with your iPhone Camera or open **`http://<LAN-IP>:8580/app`** in **Safari**.
3. Tap the **Share** button (bottom center square with upward arrow).
4. Scroll down and tap **Add to Home Screen** → tap **Add**.
5. Launch **Antigravity V18** from your iPhone Home Screen:
   - Runs full-screen (`apple-mobile-web-app-capable`) with **zero Safari URL bar**.
   - Native dark `#05070D` OLED framing around the Dynamic Island and home indicator.
   - Streams live 2-second telemetry over `/ws/live` WebSocket with automatic REST fallback.

#### Install on Android (Chrome — 10 Seconds)
1. Open **`http://<LAN-IP>:8580/app`** in **Chrome for Android**.
2. Tap the **⋮** menu (top right) → **Add to Home screen** / **Install app** → **Install**.

### 1.2 24/7 Cloud VPS HTTPS + PIN Security (Access Anywhere on 5G)

When running V18 on an Ubuntu Cloud VPS (Tokyo / Frankfurt), put automatic HTTPS in front of `:8580` and enable PIN protection so both standalone PWAs and native Capacitor apps connect over encrypted `https://` + `wss://`:

1. **Enable Mobile App PIN Auth** before starting `v18_mobile_api.py` (or inside `sovereign-mobile-api.service`):
   ```bash
   export MOBILE_APP_PIN="choose-a-strong-pin"
   ```
   Then open **Launch / Settings** inside the mobile app and enter your `X-App-Pin`.

2. **Automatic TLS + WebSocket Proxy with Caddy (`/etc/caddy/Caddyfile`):**
   ```caddyfile
   v18.yourdomain.com {
       encode zstd gzip
       reverse_proxy 127.0.0.1:8580
   }
   ```
   Caddy automatically provisions Let's Encrypt TLS certificates and transparently upgrades `/ws/live` to `wss://v18.yourdomain.com/ws/live`. Open `https://v18.yourdomain.com/app` on your iPhone and **Add to Home Screen** — or paste `https://v18.yourdomain.com` into the **Server Endpoint** field of the native iOS/Android app!

---

## 2. Native iOS TestFlight & App Store Launch

### 2.1 Sync Web Assets & Native Configs

Whenever `mobile_app/www/` changes, sync the bundle into the native iOS project:

```bash
cd /Users/mamunjan/.gemini/antigravity/scratch/new_workspace/mobile_app
npm install
npx cap sync ios
npm run apply:native-configs
```

> **Note on Xcode & CocoaPods:** Ensure full **Xcode 16+** is installed from the Mac App Store and selected as the active developer directory:
> ```bash
> sudo xcode-select -s /Applications/Xcode.app/Contents/Developer
> cd /Users/mamunjan/.gemini/antigravity/scratch/new_workspace/mobile_app/ios/App
> pod install
> ```
> Then open **`ios/App/App.xcworkspace`** in Xcode (`npx cap open ios`). Always open `.xcworkspace` (not `.xcodeproj`) when using CocoaPods.

### 2.2 Xcode Signing & Target Configuration

1. In Xcode's left Project Navigator, select **App** → Target **App** → **General**:
   - **Display Name:** `Antigravity V18`
   - **Bundle Identifier:** `com.antigravity.sovereignv18`
   - **Version:** `18.0.0`
   - **Build:** `1` (increment for each TestFlight upload: `2`, `3`, ...)
   - **Minimum Deployments:** `iOS 15.0` (or `16.0`)
   - **Device Orientation:** Check **Portrait** (uncheck Upside Down / Landscape for locked institutional mobile ergonomics).
2. Switch to the **Signing & Capabilities** tab:
   - Check **Automatically manage signing**.
   - Select your **Apple Developer Team**. Xcode automatically creates the Provisioning Profile for `com.antigravity.sovereignv18`.
3. **App Icons (`Assets.xcassets`):**
   - Generate a `1024×1024` RGB PNG (no alpha transparency) from `www/assets/icon-512.png` or `www/assets/icon.svg`:
     ```bash
     sips -z 1024 1024 www/assets/icon-512.png --out ios/App/App/Assets.xcassets/AppIcon.appiconset/AppIcon-512@2x.png
     ```
4. **Info.plist — Network & Export Compliance Keys (`ios/App/App/Info.plist`):**
   - **Skip repetitive TestFlight encryption prompts** (standard HTTPS/TLS only):
     ```xml
     <key>ITSAppUsesNonExemptEncryption</key>
     <false/>
     ```
   - **Local Wi-Fi Node + Cloud HTTPS Support (`NSAppTransportSecurity`):**
     Apple approves `NSAllowsLocalNetworking` without special ATS justification, allowing local Wi-Fi (`192.168.x.x:8580`) over HTTP while keeping public Internet connections on HTTPS:
     ```xml
     <key>NSAppTransportSecurity</key>
     <dict>
         <key>NSAllowsLocalNetworking</key>
         <true/>
     </dict>
     ```
     *(For private TestFlight builds connecting to a raw non-TLS VPS IP, you may optionally set `NSAllowsArbitraryLoads` to `true`, though production App Store builds should connect to a TLS `https://` VPS endpoint.)*

### 2.3 Required Apple Privacy Manifest (`PrivacyInfo.xcprivacy`)

Apple rejects builds lacking a valid `PrivacyInfo.xcprivacy` when using `UserDefaults` or file timestamp APIs inside Capacitor/WKWebView.

- `mobile_app/PrivacyInfo.xcprivacy` is pre-authored and copied to `ios/App/App/PrivacyInfo.xcprivacy` via `npm run apply:native-configs`.
- **Verify in Xcode:** Select `ios/App/App/PrivacyInfo.xcprivacy` in the Project Navigator (drag it into the `App` group if not listed) and confirm it is checked under **Target `App` → Build Phases → Copy Bundle Resources**.
- **App Store Connect Privacy Questionnaire Answers:**
  - *Does your app collect data from this app?* → **No** (`NSPrivacyCollectedDataTypes` is empty; telemetry flows directly between the user's device and the user's own self-hosted server).
  - *Tracking (`NSPrivacyTracking`):* → **No**.

### 2.4 App Store Financial & Crypto Compliance Positioning (Critical for Smooth Approval)

Apple App Review Guideline **3.1.5(iii)** restricts apps that directly broker cryptocurrency trades, custody pooled customer funds, or offer regulated brokerage services without regional financial licenses.

**How Antigravity V18 Complies cleanly as a Self-Hosted Infrastructure Companion Tool:**
- **Category Selection:** Primary Category **Developer Tools** or **Utilities**; Secondary Category **Finance**.
- **Product Positioning:** Position the app strictly as a **Self-Hosted Quantitative Engine Telemetry & Server Administration Remote** (the same regulatory and App Store category as *Termius*, *Grafana*, *Portainer*, or *Home Assistant*).
- **Key Compliance Facts to State Clearly:**
  1. **Zero Custody / Zero Pooled Funds:** The developer never holds, transmits, or has access to user funds, exchange deposits, or private keys.
  2. **Bring-Your-Own Self-Hosted Node:** The app is a read/control dashboard client for a user-operated `v18_mobile_api.py` server instance. No exchange API keys (`BINANCE_API_KEY`) are stored in or entered into the mobile app.
  3. **No Financial Advice or Paid Signal Subscriptions:** No in-app signal marketplace, copy-trading pool, or IAP signal paywall.
  4. **Simulation Mode Default (`SIMULATION SAFE`):** Provide Apple App Review with a read-only or simulation-mode demo endpoint URL (`https://demo-v18.yourdomain.com` with `"live_mode": false`) and demo PIN in **App Review Information → Notes** so reviewers can inspect all 5 tabs (`Pulse`, `Positions`, `Radar`, `Ledger`, `Launch/Settings`) live during review.

#### Ready-to-Paste App Store Review Notes Template
> *"Antigravity V18 is a self-hosted server telemetry monitor and remote administration console for developers operating their own open-architecture V18 simulation/execution node (similar to Grafana or Portainer). The app does NOT custody user funds, does NOT store exchange credentials, does NOT broker financial transactions on behalf of users, and offers NO paid trading signals. To test all tabs live in Simulation Mode: open the Launch/Settings tab, enter Demo Node URL `https://<YOUR-DEMO-VPS-DOMAIN>` and Demo PIN `<DEMO-PIN>`."*

### 2.5 Archive & Upload to TestFlight

1. In Xcode's top toolbar, set the run destination to **Any iOS Device (arm64)**.
2. Click **Product → Clean Build Folder** (`⇧⌘K`), then **Product → Archive**.
3. When the **Organizer** window opens with your new archive:
   - Click **Distribute App** → **TestFlight & App Store** → **Distribute**.
4. Within ~5–10 minutes of processing in [App Store Connect](https://appstoreconnect.apple.com) → **TestFlight**:
   - **Internal Testing** builds become installable **immediately** via the Apple TestFlight iPhone app for up to 100 team members (zero App Review wait!).
   - When ready for public listing, submit the same verified TestFlight build under the **App Store** tab.

### 2.6 Automated One-Command CLI & Cloud GitHub Actions Publishing (Ready Out-of-the-Box)

All App Store submission assets are pre-built and pre-wired inside `mobile_app/`:
- **1024×1024 24-bit RGB AppIcon (no alpha)** installed at `ios/App/App/Assets.xcassets/AppIcon.appiconset/AppIcon-512@2x.png` & `www/assets/icon-1024.png`.
- **Dark `#05070B` OLED Launch Splash** installed in `Splash.imageset` & `LaunchScreen.storyboard`.
- **`PrivacyInfo.xcprivacy`** linked directly inside `ios/App/App.xcodeproj/project.pbxproj` (`Copy Bundle Resources`).
- **5× Official 6.7" iPhone Screenshots (`1290×2796` RGB PNG)** in `mobile_app/app_store_kit/screenshots_6.7_1290x2796/`.
- **Copy-Paste Listing Sheet** in `mobile_app/app_store_kit/APP_STORE_METADATA.md` + hosted `www/privacy.html` & `www/support.html`.

#### Option A — Local One-Command CLI Upload (`publish_app_store.sh`)
Once Xcode 16+ is installed from the Mac App Store:
```bash
cd /Users/mamunjan/.gemini/antigravity/scratch/new_workspace/mobile_app
./publish_app_store.sh --preflight

# Full Archive + Export .ipa + Upload to App Store Connect / TestFlight:
APPLE_TEAM_ID="YOUR10CHARID" \
ASC_KEY_ID="YOURKEYID" \
ASC_ISSUER_ID="xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx" \
./publish_app_store.sh --build-number 1
```

#### Option B — Zero Local Xcode Download (Cloud macOS GitHub Actions Builder)
If you prefer not to install the 12 GB Xcode app locally, `.github/workflows/ios-appstore-publish.yml` builds, signs, archives, and uploads the `.ipa` on GitHub's hosted `macos-15` (Xcode 16) runner:
1. Add repository secrets on GitHub (`Settings → Secrets and variables → Actions`):
   - `APPLE_TEAM_ID` — 10-character Apple Developer Team ID
   - `BUILD_CERTIFICATE_BASE64` — `base64 -i Certificates.p12 | pbcopy` (Apple Distribution `.p12`)
   - `P12_PASSWORD` — password used when exporting `Certificates.p12`
   - `BUILD_PROVISION_PROFILE_BASE64` — `base64 -i AntigravityV18_AppStore.mobileprovision | pbcopy`
   - `ASC_KEY_ID`, `ASC_ISSUER_ID`, `ASC_PRIVATE_KEY_P8` — App Store Connect API Key (`.p8` contents)
2. Go to **GitHub → Actions → Publish iOS App to App Store Connect & TestFlight → Run workflow**.

---

## 3. Native Android APK & Google Play Launch

### 3.1 Sync Web Assets & Android Network Security Config

```bash
cd /Users/mamunjan/.gemini/antigravity/scratch/new_workspace/mobile_app
npm install
npx cap sync android
npm run apply:native-configs
```

This syncs `www/` into `android/app/src/main/assets/public/` and installs `network_security_config.xml` into `android/app/src/main/res/xml/network_security_config.xml` (referenced in `AndroidManifest.xml` via `android:networkSecurityConfig="@xml/network_security_config"`).

### 3.2 Generate Your Production Release Keystore (One-Time Setup)

Keep your `.jks` keystore backed up securely (never commit it to git — `.gitignore` already excludes `*.jks` and `*.keystore`):

```bash
cd /Users/mamunjan/.gemini/antigravity/scratch/new_workspace/mobile_app
keytool -genkeypair -v \
  -keystore antigravity-v18-release.jks \
  -keyalg RSA \
  -keysize 2048 \
  -validity 10000 \
  -alias antigravity-v18
```

Create `mobile_app/android/keystore.properties` (also git-ignored):

```properties
storeFile=../../antigravity-v18-release.jks
storePassword=YOUR_KEYSTORE_PASSWORD
keyAlias=antigravity-v18
keyPassword=YOUR_KEY_PASSWORD
```

### 3.3 Build a Direct-Install Android APK (`assembleRelease` / `assembleDebug`)

Ensure **JDK 21** (bundled with Android Studio Ladybug+ or via `brew install openjdk@21`) and the Android SDK (`ANDROID_HOME`) are configured.

- **Quick Debug APK (for immediate USB / AirDrop / Telegram phone testing without a keystore):**
  ```bash
  cd /Users/mamunjan/.gemini/antigravity/scratch/new_workspace/mobile_app/android
  ./gradlew assembleDebug
  ```
  Output APK:
  `mobile_app/android/app/build/outputs/apk/debug/app-debug.apk`

- **Signed Production Release APK (for direct sideload distribution):**
  ```bash
  cd /Users/mamunjan/.gemini/antigravity/scratch/new_workspace/mobile_app/android
  ./gradlew assembleRelease
  ```
  Output APK:
  `mobile_app/android/app/build/outputs/apk/release/app-release.apk`
  *(If `keystore.properties` is not yet created, Gradle outputs `app-release-unsigned.apk`, which can also be signed manually via `apksigner sign --ks antigravity-v18-release.jks app-release-unsigned.apk`.)*

### 3.4 Build Signed AAB & Publish to Google Play Console

Google Play requires the **Android App Bundle (`.aab`)** format:

```bash
cd /Users/mamunjan/.gemini/antigravity/scratch/new_workspace/mobile_app/android
./gradlew bundleRelease
```

Output AAB:
`mobile_app/android/app/build/outputs/bundle/release/app-release.aab`

#### Google Play Console Submission Checklist
1. Create a new app in [Google Play Console](https://play.google.com/console) → **App name:** `Antigravity V18`, **Default language:** `English (US)`, **App or game:** `App`, **Free or paid:** `Free`.
2. **Play App Signing:** Opt in to Google Play App Signing (automatic when uploading your signed `app-release.aab`).
3. **App Content Declarations:**
   - **Data Safety:** Select *No, my app does not collect or share any of the required user data types* (all requests go directly to the user's self-configured V18 endpoint).
   - **Financial Features Declaration:** Select *My app doesn't provide any financial features* (it does not custody funds, facilitate banking/loans, or operate a cryptocurrency exchange; explain in reviewer notes that it is a self-hosted server telemetry monitor).
   - **App Access (Test Credentials):** Provide the Simulation Mode demo VPS URL + demo `X-App-Pin` so Google Play reviewers can verify live telemetry without needing their own server.
4. **Release Track Strategy:**
   - Upload `app-release.aab` to **Testing → Internal testing** first (available to up to 100 testers via Play Store link within **minutes**, no full review delay!).
   - Promote the verified bundle to **Closed testing** or **Production**.

---

## 4. Day-2 Maintenance Cheat Sheet

| Task | Command |
| :--- | :--- |
| Start/verify full V18 + Mobile PWA stack | `./start_mobile_stack.sh` |
| Read-only stack health & Wi-Fi QR check | `./start_mobile_stack.sh --status` |
| Re-sync `mobile_app/www/` into iOS & Android | `cd mobile_app && npm run cap:sync && npm run apply:native-configs` |
| Open iOS project in Xcode | `cd mobile_app && npm run ios:open` |
| Open Android project in Android Studio | `cd mobile_app && npm run android:open` |
| Build signed Android Release APK | `cd mobile_app && npm run android:apk:release` |
| Build signed Google Play Release AAB | `cd mobile_app && npm run android:aab:release` |
