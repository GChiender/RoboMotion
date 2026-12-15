#!/usr/bin/env bash
source "$(dirname "$0")/env.sh"
copy=$(mktemp -d "$r/replay.XXXXXXXX")
echo "$copy"
p=("$o" "$main" "$cc")
"$py" -Bu -m s2r_reserve.rr_roll "${p[@]}" "$copy/search"
"$py" -Bu -m s2r_reserve.rr_fit "${p[@]}" "$copy/search" "$copy/正式"
for step in rr_replay rr_report; do
 "$py" -Bu -m s2r_reserve."$step" "${p[@]}" "$copy/正式"
done
diff -qr -x 右后轮.md "$r/正式" "$copy/正式"
echo "MATCH $(find "$copy/正式" -type f | wc -l)"
