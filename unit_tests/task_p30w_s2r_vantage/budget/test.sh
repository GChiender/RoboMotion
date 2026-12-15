#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
d="$PWD/unit_tests/task_p30w_s2r_vantage/budget"
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools"
p="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
log=$(/usr/bin/python3 "${P30W_TEST_RUNNER:-unit_test_line.py}" --root . --task task_p30w_s2r_vantage --phase "$1" -- "$p" -B -m unittest discover -v -s "$d") || { tail -13 "$log/stderr.log";exit 1; }
tail -8 "$log/stderr.log"
echo "$log"
