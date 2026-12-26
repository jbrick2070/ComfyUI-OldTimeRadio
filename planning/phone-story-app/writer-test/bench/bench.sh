#!/bin/bash
# One round of the bench on the Mac: bench.sh <built bench> <folder of a show> <models folder> <results folder> <round, or all>
# Contenders run one after another, each in an app of its own, so none of them takes speed or memory from the next.
set -e
B=$1; SHOW=$2; M=$3; OUT=$4; R=${5:-all}
"$B" | while read -r round id; do
  [ "$R" = all ] || [ "$R" = "$round" ] || continue
  "$B" "$SHOW" "$M" "$id" "$OUT/$id" 2>&1 </dev/null | tail -1
done
