#!/bin/bash
# Wraps a finished store build (STORE=1 KEEP=1 ios/build.sh) as an Xcode archive: archive.sh <build folder> <where to put it>
# It uploads nothing and makes nothing at Apple. Signing it for the store, and sending it, come later, with the owner's word:
#   xcodebuild -exportArchive -archivePath <archive> -exportOptionsPlist <method app-store-connect> -exportPath <folder>
set -euo pipefail
APP=$(cd "$1" && pwd)/WriterTest.app; TO=$2
get() { /usr/libexec/PlistBuddy -c "Print :$1" "$APP/Info.plist"; }
[ ! -e "$APP/prompts.json" ] || { echo "This is a bench build."; exit 1; }
# Only the free Shakespeare text may be sold, so the text inside must be the one made from it.
grep -q "\"$(shasum -a 256 < "$APP/banks/shakespeare/plays.json" | cut -d' ' -f1)\"" "$(dirname "$0")/../banks/shakespeare/sources.json" || { echo "This is not the free Shakespeare text."; exit 1; }
[ -f "$APP/banks/shared/say.json" ] || { echo "The word list is missing."; exit 1; }
[ -f "$APP/banks/shared/safety.json" ] && [ -f "$APP/models/guard/guard.onnx" ] || { echo "The safety rules or the picture check are missing."; exit 1; }
[ -f "$APP/music/band.bin" ] || { echo "The AI band is missing: set MUSIC when building."; exit 1; }
for key in CFBundleIdentifier CFBundleShortVersionString CFBundleVersion DTSDKName DTXcodeBuild CFBundleIcons UILaunchScreen; do get "$key" > /dev/null || exit 1; done
[ -f "$APP/PrivacyInfo.xcprivacy" ]; codesign --verify --strict --deep "$APP"
mkdir "$TO"; mkdir -p "$TO/Products/Applications" "$TO/dSYMs"
cp -R "$APP" "$TO/Products/Applications/"
cat > "$TO/Info.plist" <<P
<?xml version="1.0" encoding="UTF-8"?>
<plist version="1.0"><dict>
<key>ApplicationProperties</key><dict>
<key>ApplicationPath</key><string>Applications/WriterTest.app</string>
<key>Architectures</key><array><string>arm64</string></array>
<key>CFBundleIdentifier</key><string>$(get CFBundleIdentifier)</string>
<key>CFBundleShortVersionString</key><string>$(get CFBundleShortVersionString)</string>
<key>CFBundleVersion</key><string>$(get CFBundleVersion)</string>
</dict>
<key>ArchiveVersion</key><integer>2</integer>
<key>CreationDate</key><date>$(date -u +%Y-%m-%dT%H:%M:%SZ)</date>
<key>Name</key><string>$(get CFBundleDisplayName)</string>
<key>SchemeName</key><string>$(get CFBundleDisplayName)</string>
</dict></plist>
P
plutil -lint "$TO/Info.plist"; echo "ARCHIVED $(get CFBundleShortVersionString) ($(get CFBundleVersion)), $(du -sm "$APP" | cut -f1) MB"
