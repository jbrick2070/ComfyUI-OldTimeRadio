#!/bin/bash
# Builds, signs and installs the test app on the iPhone named in $IPHONE.
# Uses the existing wildcard development profile, so no new app ID is made.
set -euo pipefail
cd "$(dirname "$0")"
: "${IPHONE:?set IPHONE to the device identifier}"
: "${TEAM:?set TEAM to the Apple team id}"
ID=com.jbrick2070.storywritertest
APP=build/WriterTest.app
rm -rf build
mkdir -p "$APP"
found=0
SDK=$(xcrun --sdk iphoneos --show-sdk-path)
# Kokoro is added when $KOKORO names a folder holding engine/ (sherpa-onnx) and files/ (the voices).
EXTRA=()
if [ -n "${KOKORO:-}" ]; then
  F="$KOKORO/engine/SherpaOnnxC.xcframework/ios-arm64"
  mkdir -p "$APP/Frameworks" "$APP/kokoro"
  cp -R "$F/SherpaOnnxC.framework" "$APP/Frameworks/"
  cp "$KOKORO"/files/{model.half.onnx,voices.bin,tokens.txt,lexicon-us-en.txt,lexicon-gb-en.txt,LICENSE} "$APP/kokoro/"
  EXTRA=(-F "$F" -framework SherpaOnnxC -Xlinker -rpath -Xlinker @executable_path/Frameworks Kokoro.swift Magenta.swift Band.swift Sound.swift Score.swift Ledger.swift Visuals.swift Face.swift Looks.swift Assembly.swift Loudness.swift Rooms.swift Paper.swift Figure.swift Sets.swift Projector.swift Shadow.swift PaintRoom.swift Panels.swift PaintShop.swift Mouths.swift MovieMaker.swift Theater.swift Studio.swift StudioView.swift AddBank.swift Shelf.swift Reader.swift Models.swift ModelViews.swift Painter.swift Pictures.swift Workshop.swift
    -import-objc-header Onnx.h build/Onnx.o -F "$ORT" -framework onnxruntime -framework CoreML -lc++ -lsqlite3 -lz)
  # The picture engine: ONNX Runtime, linked in, and the smallest picture model. $ORT holds onnxruntime.framework, $MINI the model.
  : "${ORT:?set ORT}" "${MINI:?set MINI}"
  xcrun --sdk iphoneos clang++ -std=c++20 -fobjc-arc -O2 -target arm64-apple-ios26.0 -isysroot "$SDK" -I "$ORT/onnxruntime.framework/Headers" -c Onnx.mm -o build/Onnx.o
  mkdir -p "$APP/models/mini"
  cp "$MINI"/m-p1/model.onnx "$MINI"/{vocab.json,palette.bin,LICENSE,NOTICE} "$APP/models/mini/"
  cp -R ../art "$APP/"
  # The AI band is added when $MUSIC names a folder holding its three models, codebooks, start.bin and band.bin.
  if [ -n "${MUSIC:-}" ]; then
    mkdir -p "$APP/music"
    cp -R "$MUSIC"/{MRT2TemporalBodyStreamingCarry.mlmodelc,MRT2DepthBodyRollout.f16.mlmodelc,SpectroStreamDecoder.f16.mlmodelc,SpectroStreamRVQCodebooks.f32.bin,start.bin,band.bin} "$APP/music/"
  fi
  xcrun --sdk iphoneos metal -std=metal3.1 -mios-version-min=26.0 Glass.metal -o "$APP/default.metallib"
fi
xcrun --sdk iphoneos swiftc -parse-as-library -O -target arm64-apple-ios26.0 -sdk "$SDK" App.swift Script.swift Casting.swift Banks.swift Feeds.swift OwnBanks.swift Writers.swift StoryLoop.swift Voices.swift Pronounce.swift ${EXTRA[@]+"${EXTRA[@]}"} -o "$APP/WriterTest"
cp ../prompts.json ../voice_script.json ../looks.json "$APP/"
# The source banks: only what the phone reads, not the notes they are made from.
(cd .. && for f in banks/banks.json banks/*/{ideas,rules,deck,stories,plays,feeds,saved}.json; do [ -f "$f" ] && mkdir -p "$OLDPWD/$APP/$(dirname "$f")" && cp "$f" "$OLDPWD/$APP/$f"; done; true)
cat > "$APP/Info.plist" <<P
<?xml version="1.0" encoding="UTF-8"?>
<plist version="1.0"><dict>
<key>CFBundleIdentifier</key><string>$ID</string>
<key>CFBundleExecutable</key><string>WriterTest</string>
<key>CFBundleName</key><string>Writer Test</string>
<key>CFBundlePackageType</key><string>APPL</string>
<key>CFBundleShortVersionString</key><string>1.0</string>
<key>CFBundleVersion</key><string>1</string>
<key>MinimumOSVersion</key><string>26.0</string>
<key>CFBundleSupportedPlatforms</key><array><string>iPhoneOS</string></array>
<key>UIDeviceFamily</key><array><integer>1</integer></array>
<key>UILaunchScreen</key><dict/>
<key>UISupportedInterfaceOrientations</key><array><string>UIInterfaceOrientationPortrait</string><string>UIInterfaceOrientationLandscapeLeft</string><string>UIInterfaceOrientationLandscapeRight</string></array>
<key>NSPhotoLibraryAddUsageDescription</key><string>To save the pictures and movies you make here to your photos.</string>
</dict></plist>
P
for f in "$HOME/Library/Developer/Xcode/UserData/Provisioning Profiles/"*.mobileprovision; do
  security cms -D -i "$f" 2>/dev/null > build/p.plist
  if [ "$(/usr/libexec/PlistBuddy -c 'Print :Entitlements:application-identifier' build/p.plist)" = "$TEAM.*" ] \
     && grep -q "$IPHONE" build/p.plist; then
    cp "$f" "$APP/embedded.mobileprovision"
    found=1
    break
  fi
done
[ "$found" = 1 ] || { echo "No wildcard development profile covers this iPhone."; exit 1; }
/usr/libexec/PlistBuddy -x -c 'Print :Entitlements' build/p.plist > build/ent.plist
/usr/libexec/PlistBuddy -c "Set :application-identifier $TEAM.$ID" build/ent.plist
HASH=$(/usr/libexec/PlistBuddy -x -c 'Print :DeveloperCertificates:0' build/p.plist | sed -n '/<data>/,/<\/data>/p' | grep -v data | base64 -D | shasum -a 1 | cut -d' ' -f1 | tr a-f A-F)
echo "signing with $HASH"
for f in "$APP"/Frameworks/*.framework; do [ -e "$f" ] && codesign -f -s "$HASH" "$f"; done
codesign -f -s "$HASH" --entitlements build/ent.plist "$APP"
codesign --verify --strict "$APP"
xcrun devicectl device install app --device "$IPHONE" "$APP"
echo BUILD_DONE
