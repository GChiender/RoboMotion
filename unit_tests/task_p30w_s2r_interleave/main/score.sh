#!/usr/bin/env bash
set -euo pipefail
d=$1;py=$HOME/miniconda3/envs/p30-sim2sim/bin/python
[[ -s "$d/长测/长测.csv" ]] || exit 3
test ! -f "$d/长测/结论.json"
"$py" -Bum s2r_interleave.long_check "$d/长测"
