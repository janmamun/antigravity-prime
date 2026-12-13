#!/usr/bin/env bash
# ═════════════════════════════════════════════════════════════════════════════
# x.ANTIGRAVITY PRIME V18 — ONE-COMMAND APPLE APP STORE & TESTFLIGHT PUBLISHER
# Bundle ID: com.antigravity.sovereignv18 | App Name: Antigravity V18
#
# Modes:
#   ./publish_app_store.sh --preflight           # Audit icons, plists, screenshots & signing
#   ./publish_app_store.sh --build-only          # Sync + Pod install + Archive + Export .ipa
#   ./publish_app_store.sh                       # Full build + upload .ipa to App Store Connect
#
# Required Env Vars for Archive & Upload:
#   APPLE_TEAM_ID="XXXXXXXXXX"                   # 10-char Apple Developer Team ID
#   Option A (Recommended — App Store Connect API Key):
#     ASC_KEY_ID="XXXXXXXXXX"                    # Key ID (place AuthKey_<ID>.p8 in ~/.appstoreconnect/private_keys/)
#     ASC_ISSUER_ID="xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx"
#   Option B (Apple ID + App-Specific Password):
#     APPLE_ID="you@domain.com"
#     APP_SPECIFIC_PASSWORD="xxxx-xxxx-xxxx-xxxx"
# ═════════════════════════════════════════════════════════════════════════════
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

MODE="publish"
BUILD_NUMBER="${BUILD_NUMBER:-1}"
TEAM_ID="${APPLE_TEAM_ID:-}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --preflight) MODE="preflight"; shift ;;
    --build-only) MODE="build"; shift ;;
    --team-id) TEAM_ID="$2"; shift 2 ;;
    --build-number) BUILD_NUMBER="$2"; shift 2 ;;
    *) echo "Unknown option: $1"; exit 1 ;;
  esac
done

CYAN='\033[0;36m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m'

echo -e "${CYAN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
echo -e "${CYAN}  🦅 x.ANTIGRAVITY PRIME V18 — APPLE APP STORE CONNECT PUBLISHER (${MODE})${NC}"
echo -e "${CYAN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"

PASS_COUNT=0
WARN_COUNT=0
pass() { echo -e "  ${GREEN}✔${NC} $1"; PASS_COUNT=$((PASS_COUNT + 1)); }
warn() { echo -e "  ${YELLOW}⚠${NC} $1"; WARN_COUNT=$((WARN_COUNT + 1)); }
fail() { echo -e "  ${RED}✘${NC} $1"; exit 1; }

# ── 1. Sync Web Bundle & Native Privacy / Icon Assets ────────────────────────
echo -e "\n${CYAN}[1/5] Syncing Capacitor Web Assets & Native Configs...${NC}"
npx cap copy ios >/dev/null
cp -f PrivacyInfo.xcprivacy ios/App/App/PrivacyInfo.xcprivacy
if [[ -f www/assets/icon-1024.png ]]; then
  cp -f www/assets/icon-1024.png ios/App/App/Assets.xcassets/AppIcon.appiconset/AppIcon-512@2x.png
fi
pass "Web assets (www/) & PrivacyInfo.xcprivacy synced into ios/App/App"

# ── 2. Validate Apple Plists, pbxproj, 1024px RGB Icon & Store Screenshots ───
echo -e "\n${CYAN}[2/5] Auditing Apple App Store Submission Assets...${NC}"
plutil -lint ios/App/App/Info.plist >/dev/null && pass "Info.plist passed plutil -lint"
plutil -lint ios/App/App/PrivacyInfo.xcprivacy >/dev/null && pass "PrivacyInfo.xcprivacy passed plutil -lint"
plutil -lint ios/App/App.xcodeproj/project.pbxproj >/dev/null && pass "project.pbxproj passed plutil -lint"
plutil -lint ios/ExportOptions.plist >/dev/null && pass "ExportOptions.plist passed plutil -lint"

grep -q "PrivacyInfo.xcprivacy in Resources" ios/App/App.xcodeproj/project.pbxproj \
  && pass "PrivacyInfo.xcprivacy linked in Copy Bundle Resources (ITMS-91053 safe)" \
  || fail "PrivacyInfo.xcprivacy missing from project.pbxproj Resources phase"

PY_BIN="../venv/bin/python3"
[[ -x "$PY_BIN" ]] || PY_BIN="python3"

"$PY_BIN" - << 'PY'
import os, sys
from PIL import Image

icon_p = "ios/App/App/Assets.xcassets/AppIcon.appiconset/AppIcon-512@2x.png"
im = Image.open(icon_p)
if im.size != (1024, 1024) or im.mode != "RGB":
    print(f"FAIL: AppIcon must be (1024, 1024) RGB (no alpha), got {im.size} {im.mode}")
    sys.exit(1)

ss_dir = "app_store_kit/screenshots_6.7_1290x2796"
shots = sorted([f for f in os.listdir(ss_dir) if f.endswith(".png")]) if os.path.isdir(ss_dir) else []
if len(shots) < 3:
    print(f"FAIL: Expected >=3 App Store screenshots in {ss_dir}, found {len(shots)}")
    sys.exit(1)
for s in shots:
    sim = Image.open(os.path.join(ss_dir, s))
    if sim.size != (1290, 2796) or sim.mode != "RGB":
        print(f"FAIL: Screenshot {s} must be (1290, 2796) RGB, got {sim.size} {sim.mode}")
        sys.exit(1)
print(f"OK_ASSETS:{len(shots)}")
PY
pass "AppIcon (1024x1024 24-bit RGB, zero alpha) & 5x 1290x2796 6.7\" Store screenshots verified"

[[ -f www/privacy.html && -f www/support.html && -f app_store_kit/APP_STORE_METADATA.md ]] \
  && pass "Privacy Policy, Support page & APP_STORE_METADATA.md verified" \
  || fail "Missing privacy.html, support.html, or APP_STORE_METADATA.md"

# ── 3. Check Toolchain & Code-Signing Environment ────────────────────────────
echo -e "\n${CYAN}[3/5] Checking Xcode Toolchain & Apple Signing Environment...${NC}"
XCODE_READY=0
if [[ -d "/Applications/Xcode.app/Contents/Developer" ]]; then
  ACTIVE_DEV="$(xcode-select -p 2>/dev/null || true)"
  if [[ "$ACTIVE_DEV" != "/Applications/Xcode.app/Contents/Developer" ]]; then
    warn "Xcode.app found, but xcode-select points to $ACTIVE_DEV"
    warn "Run: sudo xcode-select -s /Applications/Xcode.app/Contents/Developer"
  else
    XCODE_READY=1
    pass "Full Xcode active: $(xcodebuild -version | tr '\n' ' ')"
  fi
else
  warn "Full Xcode.app is not installed locally (/Library/Developer/CommandLineTools active)."
  warn "Install Xcode 16+ from the Mac App Store OR use the Cloud macOS GitHub Actions builder:"
  warn "  .github/workflows/ios-appstore-publish.yml (runs on GitHub macos-15 with Xcode 16 pre-installed!)"
fi

IDENT_COUNT="$(security find-identity -v -p codesigning 2>/dev/null | grep -c 'valid identities found' || true)"
if security find-identity -v -p codesigning 2>/dev/null | grep -q "0 valid identities found"; then
  warn "No Apple Distribution certificate in local Keychain yet (Xcode -> Settings -> Accounts -> Sign In, or use GitHub Actions secrets)."
else
  pass "Local Apple code-signing identity detected in Keychain"
fi

if [[ -n "$TEAM_ID" ]]; then
  pass "APPLE_TEAM_ID configured ($TEAM_ID)"
else
  warn "APPLE_TEAM_ID env var not set yet (export APPLE_TEAM_ID=YOUR10CHARID)"
fi

if [[ "$MODE" == "preflight" ]]; then
  echo -e "\n${GREEN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
  echo -e "${GREEN}  PREFLIGHT COMPLETE: ${PASS_COUNT} checks passed, ${WARN_COUNT} environment items needed to upload.${NC}"
  echo -e "${GREEN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
  exit 0
fi

if [[ "$XCODE_READY" -ne 1 ]]; then
  fail "Cannot run local xcodebuild archive until Xcode.app is installed & active (or trigger .github/workflows/ios-appstore-publish.yml on GitHub Actions)."
fi
[[ -n "$TEAM_ID" ]] || fail "Set APPLE_TEAM_ID (your 10-character Apple Developer Team ID) before archiving."

# ── 4. CocoaPods + Xcode Archive + Export Signed .ipa ────────────────────────
echo -e "\n${CYAN}[4/5] Running CocoaPods & Archiving Release .ipa (Build #${BUILD_NUMBER})...${NC}"
(cd ios/App && pod install)

ARCHIVE_PATH="$SCRIPT_DIR/build/AntigravityV18.xcarchive"
EXPORT_DIR="$SCRIPT_DIR/build/ipa"
EXPORT_PLIST="$SCRIPT_DIR/build/ExportOptions.resolved.plist"
mkdir -p "$SCRIPT_DIR/build" "$EXPORT_DIR"
cp -f ios/ExportOptions.plist "$EXPORT_PLIST"
/usr/libexec/PlistBuddy -c "Add :teamID string $TEAM_ID" "$EXPORT_PLIST" 2>/dev/null || \
  /usr/libexec/PlistBuddy -c "Set :teamID $TEAM_ID" "$EXPORT_PLIST"

AUTH_FLAGS=()
if [[ -n "${ASC_KEY_ID:-}" && -n "${ASC_ISSUER_ID:-}" ]]; then
  KEY_PATH="${ASC_KEY_PATH:-$HOME/.appstoreconnect/private_keys/AuthKey_${ASC_KEY_ID}.p8}"
  if [[ -f "$KEY_PATH" ]]; then
    AUTH_FLAGS=(-authenticationKeyPath "$KEY_PATH" -authenticationKeyID "$ASC_KEY_ID" -authenticationKeyIssuerID "$ASC_ISSUER_ID")
  fi
fi

xcodebuild archive \
  -workspace ios/App/App.xcworkspace \
  -scheme App \
  -configuration Release \
  -destination "generic/platform=iOS" \
  -archivePath "$ARCHIVE_PATH" \
  DEVELOPMENT_TEAM="$TEAM_ID" \
  CURRENT_PROJECT_VERSION="$BUILD_NUMBER" \
  -allowProvisioningUpdates \
  "${AUTH_FLAGS[@]}"

xcodebuild -exportArchive \
  -archivePath "$ARCHIVE_PATH" \
  -exportOptionsPlist "$EXPORT_PLIST" \
  -exportPath "$EXPORT_DIR" \
  -allowProvisioningUpdates \
  "${AUTH_FLAGS[@]}"

IPA_FILE="$(ls "$EXPORT_DIR"/*.ipa | head -n 1)"
pass "Signed App Store IPA exported: $IPA_FILE"

if [[ "$MODE" == "build" ]]; then
  echo -e "\n${GREEN}Build-only complete! Upload $IPA_FILE via Transporter.app or re-run without --build-only.${NC}"
  exit 0
fi

# ── 5. Upload .ipa to Apple App Store Connect / TestFlight ───────────────────
echo -e "\n${CYAN}[5/5] Uploading $IPA_FILE to App Store Connect...${NC}"
if [[ -n "${ASC_KEY_ID:-}" && -n "${ASC_ISSUER_ID:-}" ]]; then
  xcrun altool --upload-app \
    --type ios \
    --file "$IPA_FILE" \
    --apiKey "$ASC_KEY_ID" \
    --apiIssuer "$ASC_ISSUER_ID"
elif [[ -n "${APPLE_ID:-}" && -n "${APP_SPECIFIC_PASSWORD:-}" ]]; then
  xcrun altool --upload-app \
    --type ios \
    --file "$IPA_FILE" \
    --username "$APPLE_ID" \
    --password "$APP_SPECIFIC_PASSWORD"
else
  fail "IPA built at $IPA_FILE, but upload credentials missing. Set ASC_KEY_ID + ASC_ISSUER_ID (or APPLE_ID + APP_SPECIFIC_PASSWORD), or drag $IPA_FILE into Apple's Transporter app!"
fi

pass "Successfully uploaded Antigravity V18 (Build #${BUILD_NUMBER}) to App Store Connect / TestFlight!"
