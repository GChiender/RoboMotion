#!/usr/bin/env bash
source "$(dirname "$0")/env.sh"
out=${1:?new output}
test ! -e "$out"
for group in dev review;do
  "$py" -Bu -m s2r_vantage.contact_roll "$main" "$cc" "$out" "$group"
done
"$py" -Bu -m s2r_vantage.contact_score "$out"
