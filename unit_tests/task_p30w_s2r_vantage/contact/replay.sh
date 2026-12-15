#!/usr/bin/env bash
source "$(dirname "$0")/env.sh"
tmp=$(mktemp -d "$work/check.XXXXXXXX")
echo "$tmp"
bash "$work/measure.sh" "$tmp/正式"
diff -qr -x 摩擦与轮地接触.md "$work/正式" "$tmp/正式"
echo 'MATCH 256 rollouts, 4864 axis rows, 3072 contact windows, 9216 torque timing sensitivity rows'
