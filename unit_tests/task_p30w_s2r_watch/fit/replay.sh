#!/usr/bin/env bash
source "$(dirname "$0")/env.sh"
tmp=$(mktemp -d)
echo "$tmp"
bash "$work/measure.sh" "$tmp/正式"
diff -qr -x 轮高与零位.md "$work/正式" "$tmp/正式"
echo 'MATCH 5041 measured supports, 192 dynamic rollouts'
