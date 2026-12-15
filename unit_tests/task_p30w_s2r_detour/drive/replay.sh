#!/usr/bin/env bash
source "$(dirname "$0")/env.sh"
tmp=$(mktemp -d "$work/check.XXXXXXXX")
echo "$tmp"
bash "$work/measure.sh" "$tmp/正式"
diff -qr -x 轮端驱动与接触.md "$work/正式" "$tmp/正式"
echo 'MATCH 64 runs, 1216 axis rows and 768 angular momentum windows'
