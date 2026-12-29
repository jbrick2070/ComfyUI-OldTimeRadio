#!/bin/bash
# Run this once yourself. It puts the upload key's password in this Mac's Keychain, so that release.sh can sign without asking.
#   To take it out again: security delete-generic-password -a "$USER" -s storyster-upload-key
set -euo pipefail
export JAVA_HOME="${JAVA_HOME_21:-$HOME/Library/Java/JavaVirtualMachines/jbr-21.0.11/Contents/Home}"
key="$HOME/Documents/secrets/storyster-upload.jks"
[ -f "$key" ] || { echo "There is no upload key at $key."; exit 1; }
"$JAVA_HOME/bin/keytool" -help > /dev/null 2>&1 || { echo "Java is missing at $JAVA_HOME."; exit 1; }
read -rsp "Type the Storyster upload key's password. Nothing shows as you type: " pass; echo
# Checked before it is saved, so a typing mistake leaves an older saved password alone.
STORYSTER_PASS="$pass" "$JAVA_HOME/bin/keytool" -list -keystore "$key" -storepass:env STORYSTER_PASS -alias upload < /dev/null > /dev/null 2>&1 || { echo "That password does not open the key. Nothing was changed. Run this again."; exit 1; }
# In hex and through a pipe, so the password is not in the list of running commands.
echo "add-generic-password -U -a \"$USER\" -s storyster-upload-key -l \"Storyster upload key\" -X $(printf %s "$pass" | xxd -p | tr -d '\n')" | security -i > /dev/null
[ "$(security find-generic-password -a "$USER" -s storyster-upload-key -w)" = "$pass" ] || { echo "The Keychain did not take the password."; exit 1; }
echo "Saved, and it opens the key. You are done."
