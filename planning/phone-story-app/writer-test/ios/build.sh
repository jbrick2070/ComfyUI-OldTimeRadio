#!/bin/bash
# Builds, signs and installs the test app on the iPhone named in $IPHONE.
# Uses the existing wildcard development profile, so no new app ID is made.
set -euo pipefail
cd "$(dirname "$0")"
: "${IPHONE:?set IPHONE to the device identifier}"
: "${TEAM:?set TEAM to the Apple team id}"
ID=com.jbrick2070.storywritertest
[ -z "${STORE:-}" ] || ID=com.jbrick2070.storyster   # the store build has its own, so the test build and its shows stay as they are
# The one place the version is written. MARK names the exact source; it comes from git, or from a file named MARK beside this one.
read -r VERSION BUILD < VERSION
MARK=${MARK:-$(cat MARK 2>/dev/null || git rev-parse --short=8 HEAD 2>/dev/null || true)}
APP=build/WriterTest.app
rm -rf build
mkdir -p "$APP"
found=0
SDK=$(xcrun --sdk iphoneos --show-sdk-path)
# $KOKORO names a folder holding engine/ (sherpa-onnx) and files/ (the voices).
: "${KOKORO:?set KOKORO}"
F="$KOKORO/engine/SherpaOnnxC.xcframework/ios-arm64"
mkdir -p "$APP/Frameworks" "$APP/kokoro"
cp -R "$F/SherpaOnnxC.framework" "$APP/Frameworks/"
cp "$KOKORO"/files/{model.half.onnx,voices.bin,tokens.txt,lexicon-us-en.txt,lexicon-gb-en.txt,LICENSE} "$APP/kokoro/"
# The picture engine: ONNX Runtime, linked in, and the smallest picture model. $ORT holds onnxruntime.framework, $MINI the model.
: "${ORT:?set ORT}" "${MINI:?set MINI}"
xcrun --sdk iphoneos clang++ -std=c++20 -fobjc-arc -O2 -target arm64-apple-ios26.0 -isysroot "$SDK" -I "$ORT/onnxruntime.framework/Headers" -c Onnx.mm -o build/Onnx.o
mkdir -p "$APP/models/mini"
cp "$MINI"/m-p1/model.onnx "$MINI"/{vocab.json,palette.bin,LICENSE,NOTICE} "$APP/models/mini/"
# Mouths that fit the words: LipSync-2D, 4 MB. $LIPS holds it.
: "${LIPS:?set LIPS}"
mkdir -p "$APP/models/lipsync"
cp "$LIPS/lipsync_student_offline_int8.onnx" "$APP/models/lipsync/lipsync.onnx"; cp "$LIPS/slaney_mel_fb.bin" "$APP/models/lipsync/"
# Rooms the camera can move through: Depth Anything V2 Small, 19 MB. $DEPTH holds it, compiled.
: "${DEPTH:?set DEPTH}"
mkdir -p "$APP/models/depth"
cp -R "$DEPTH/DepthAnythingV2SmallF16P6.mlmodelc" "$APP/models/depth/"
cp -R ../art licenses "$APP/"
# The AI band is added when $MUSIC names a folder holding its three models, codebooks, start.bin and band.bin.
if [ -n "${MUSIC:-}" ]; then
  mkdir -p "$APP/music"
  cp -R "$MUSIC"/{MRT2TemporalBodyStreamingCarry.mlmodelc,MRT2DepthBodyRollout.f16.mlmodelc,SpectroStreamDecoder.f16.mlmodelc,SpectroStreamRVQCodebooks.f32.bin,start.bin,band.bin} "$APP/music/"
fi
xcrun --sdk iphoneos metal -std=metal3.1 -mios-version-min=26.0 Glass.metal -o "$APP/default.metallib"
# Every Swift file here is part of the app, except the Mac checks. A bench build takes test words when it is launched; STORE=1 leaves all of that out.
CODE=$(ls *.swift | grep -v '^checks.swift$'); BENCH=(-D BENCH)
if [ -n "${STORE:-}" ]; then CODE=$(echo "$CODE" | grep -vE '^(Trials|Bench).swift$'); BENCH=(); else cp ../prompts.json ../voice_script.json "$APP/"; fi
xcrun --sdk iphoneos swiftc -parse-as-library -O ${BENCH[@]+"${BENCH[@]}"} -target arm64-apple-ios26.0 -sdk "$SDK" -F "$F" -framework SherpaOnnxC -Xlinker -rpath -Xlinker @executable_path/Frameworks \
  -import-objc-header Onnx.h build/Onnx.o -F "$ORT" -framework onnxruntime -framework CoreML -lc++ -lsqlite3 -lz $CODE -o "$APP/WriterTest"
cp ../looks.json "$APP/"
# The source banks: only what the phone reads, not the notes they are made from.
(cd .. && for f in banks/banks.json banks/*/{ideas,rules,deck,stories,plays,feeds,saved}.json; do [ -f "$f" ] && mkdir -p "$OLDPWD/$APP/$(dirname "$f")" && cp "$f" "$OLDPWD/$APP/$f"; done; true)
# The Shakespeare text here may not be sold, so a store build goes without it.
if [ -n "${STORE:-}" ]; then rm -r "$APP/banks/shakespeare"; python3 -c 'import json,sys; f=sys.argv[1]; d=json.load(open(f)); d["banks"]=[b for b in d["banks"] if b["id"]!="shakespeare"]; json.dump(d,open(f,"w"),ensure_ascii=False)' "$APP/banks/banks.json"; fi
cat > "$APP/Info.plist" <<P
<?xml version="1.0" encoding="UTF-8"?>
<plist version="1.0"><dict>
<key>CFBundleIdentifier</key><string>$ID</string>
<key>CFBundleExecutable</key><string>WriterTest</string>
<key>CFBundleName</key><string>Storyster</string>
<key>CFBundlePackageType</key><string>APPL</string>
<key>CFBundleShortVersionString</key><string>$VERSION</string>
<key>CFBundleVersion</key><string>$BUILD</string>
<key>SourceMark</key><string>$MARK</string>
<key>CFBundleDisplayName</key><string>Storyster</string>
<key>MinimumOSVersion</key><string>26.0</string>
<key>CFBundleSupportedPlatforms</key><array><string>iPhoneOS</string></array>
<key>UIDeviceFamily</key><array><integer>1</integer><integer>2</integer></array>
<key>UILaunchScreen</key><dict><key>UIColorName</key><string>LaunchColor</string></dict>
<key>UIUserInterfaceStyle</key><string>Dark</string>
<key>LSApplicationCategoryType</key><string>public.app-category.entertainment</string>
<key>ITSAppUsesNonExemptEncryption</key><false/>
<key>UISupportedInterfaceOrientations</key><array><string>UIInterfaceOrientationPortrait</string><string>UIInterfaceOrientationLandscapeLeft</string><string>UIInterfaceOrientationLandscapeRight</string></array>
<key>UISupportedInterfaceOrientations~ipad</key><array><string>UIInterfaceOrientationPortrait</string><string>UIInterfaceOrientationPortraitUpsideDown</string><string>UIInterfaceOrientationLandscapeLeft</string><string>UIInterfaceOrientationLandscapeRight</string></array>
<key>NSPhotoLibraryAddUsageDescription</key><string>To save the pictures and movies you make here to your photos.</string>
</dict></plist>
P
# The icon, from Assets.xcassets, and what the app tells Apple about privacy.
xcrun actool Assets.xcassets --compile "$APP" --platform iphoneos --minimum-deployment-target 26.0 --target-device iphone --target-device ipad --app-icon AppIcon --output-partial-info-plist build/icon.plist > build/actool.log
/usr/libexec/PlistBuddy -c "Merge build/icon.plist" "$APP/Info.plist"
cp PrivacyInfo.xcprivacy "$APP/"
# Xcode writes these for an app it builds itself, and the App Store asks for them.
B=/usr/libexec/PlistBuddy; X=$(xcodebuild -version | awk 'NR==2{print $3}'); V=$(xcrun --sdk iphoneos --show-sdk-version); K=$(xcrun --sdk iphoneos --show-sdk-build-version)
for pair in "CFBundleInfoDictionaryVersion 6.0" "CFBundleDevelopmentRegion en" "DTPlatformName iphoneos" "DTPlatformVersion $V" "DTPlatformBuild $K" "DTSDKName iphoneos$V" "DTSDKBuild $K" "DTXcodeBuild $X" \
  "DTXcode $(defaults read "$(xcode-select -p)/../Info" DTXcode)" "DTCompiler com.apple.compilers.llvm.clang.1_0" "BuildMachineOSBuild $(sw_vers -buildVersion)"; do $B -c "Add :${pair%% *} string ${pair#* }" "$APP/Info.plist"; done
$B -c "Add :UIRequiredDeviceCapabilities array" -c "Add :UIRequiredDeviceCapabilities:0 string arm64" "$APP/Info.plist"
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
[ -n "${KEEP:-}" ] || xcrun devicectl device install app --device "$IPHONE" "$APP"   # KEEP=1 builds without installing
echo BUILD_DONE
