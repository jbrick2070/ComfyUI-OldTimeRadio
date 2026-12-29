#!/bin/bash
# Makes the file Google Play wants. The upload key's password comes from this Mac's Keychain, where ./save-password.sh puts it once.
# Without it, the script asks, and only the owner should type it. Signing uploads nothing: sending a version to Google still needs the owner's yes.
#   ./release.sh [path to the upload key]      The first time, it makes the key.
set -euo pipefail
cd "$(dirname "$0")"
export JAVA_HOME="${JAVA_HOME_21:-$HOME/Library/Java/JavaVirtualMachines/jbr-21.0.11/Contents/Home}"
key="${1:-$HOME/Documents/secrets/storyster-upload.jks}"
# The saved password belongs to the usual key only.
pass=""
if [ $# -eq 0 ] && [ -f "$key" ]; then pass="$(security find-generic-password -a "$USER" -s storyster-upload-key -w 2>/dev/null || true)"; fi
[ -n "$pass" ] || [ -t 0 ] || { echo "The key at $key needs its password, and there is no terminal to ask in. For the usual key, the owner runs ./save-password.sh once."; exit 1; }
[ -z "$(git status --porcelain .)" ] || { echo "Commit first, so the version mark in the app is true."; exit 1; }
./gradlew -q :app:testDebugUnitTest :app:bundleRelease
bundle=app/build/outputs/bundle/release/app-release.aab
# Only the free Shakespeare text may be sold, so the text inside must be the one made from it.
grep -q "\"$(unzip -p "$bundle" base/assets/banks/shakespeare/plays.json | shasum -a 256 | cut -d' ' -f1)\"" ../writer-test/banks/shakespeare/sources.json || { echo "This is not the free Shakespeare text. Stop."; exit 1; }
unzip -l "$bundle" base/assets/banks/shared/say.json > /dev/null || { echo "The word list is missing. Stop."; exit 1; }
# What this app will not make, and the picture checker.
cmp -s <(unzip -p "$bundle" base/assets/banks/shared/safety.json) ../writer-test/banks/shared/safety.json || { echo "The safety rules are missing or old. Stop."; exit 1; }
[ "$(unzip -p "$bundle" base/assets/guard/guard.onnx | shasum -a 256 | cut -d' ' -f1)" = c129876be1225b4a21add47c02d0e02c92a10865631e862fa52291fe3da0c856 ] || { echo "The picture checker is missing or changed. Stop."; exit 1; }
python3 - "$bundle" <<'P'
import struct, sys, zipfile
with zipfile.ZipFile(sys.argv[1]) as z:
    size = sum(i.compress_size for i in z.infolist() if i.filename.startswith("base/"))
    for name in z.namelist():
        if not name.endswith(".so"): continue
        b = z.read(name); start = struct.unpack_from("<Q", b, 32)[0]; each, count = struct.unpack_from("<HH", b, 54)
        if min(struct.unpack_from("<Q", b, start + i * each + 48)[0] for i in range(count) if struct.unpack_from("<I", b, start + i * each)[0] == 1) < 16384: sys.exit(name + " does not fit 16 KB pages.")
print(f"About {size / 1e6:.0f} MB to download.")
if size > 200e6: sys.exit("Google Play takes 200 MB at most.")
P
if [ ! -f "$key" ]; then
    echo "There is no upload key yet. Making one at $key. Keep a copy off this Mac."
    mkdir -p "$(dirname "$key")"
    "$JAVA_HOME/bin/keytool" -genkeypair -keystore "$key" -alias upload -dname "CN=Storyster" -keyalg RSA -keysize 4096 -validity 10000
fi
out="app/build/storyster-$(tr ' ' '-' < VERSION).aab"
if [ -n "$pass" ]; then
    # Through the environment, so the password is not in the list of running commands.
    STORYSTER_PASS="$pass" "$JAVA_HOME/bin/jarsigner" -storepass:env STORYSTER_PASS -keystore "$key" -signedjar "$out" "$bundle" upload < /dev/null
else
    "$JAVA_HOME/bin/jarsigner" -keystore "$key" -signedjar "$out" "$bundle" upload
fi
# Names for crash reports, from the libraries that still carry them. Add it in Play Console: App bundle explorer, Downloads, Native debug symbols.
python3 - "$out" <<'P'
import struct, sys, zipfile
with zipfile.ZipFile(sys.argv[1]) as z, zipfile.ZipFile(sys.argv[1].replace(".aab", "-symbols.zip"), "w", zipfile.ZIP_DEFLATED) as made:
    for name in z.namelist():
        if not name.endswith(".so"): continue
        b = z.read(name); start = struct.unpack_from("<Q", b, 40)[0]; each, count = struct.unpack_from("<HH", b, 58)
        if any(struct.unpack_from("<I", b, start + i * each + 4)[0] == 2 for i in range(count)): made.writestr(name.split("lib/", 1)[1], b)
P
"$JAVA_HOME/bin/jarsigner" -verify "$out" | grep -q "jar verified" && echo "Ready to upload: $PWD/$out"
