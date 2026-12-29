#!/bin/bash
# Run this once yourself. It puts the upload key's password in this Mac's Keychain, so that release.sh can sign without asking.
#   To take it out again: security delete-generic-password -a "$USER" -s storyster-upload-key
set -euo pipefail
export JAVA_HOME="${JAVA_HOME_21:-$HOME/Library/Java/JavaVirtualMachines/jbr-21.0.11/Contents/Home}"
key="$HOME/Documents/secrets/storyster-upload.jks"
[ -f "$key" ] || { echo "There is no upload key at $key."; exit 1; }
echo "Type the Storyster upload key's password, then the same again. Nothing shows as you type."
security add-generic-password -U -a "$USER" -s storyster-upload-key -l "Storyster upload key" -w
if STORYSTER_PASS="$(security find-generic-password -a "$USER" -s storyster-upload-key -w)" "$JAVA_HOME/bin/keytool" -list -keystore "$key" -storepass:env STORYSTER_PASS -alias upload < /dev/null > /dev/null 2>&1; then
    echo "Saved, and it opens the key. You are done."
else
    security delete-generic-password -a "$USER" -s storyster-upload-key > /dev/null
    echo "That password does not open the key, so nothing was saved. Run this again."; exit 1
fi
