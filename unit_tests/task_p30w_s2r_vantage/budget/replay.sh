#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
d="$PWD/unit_tests/task_p30w_s2r_vantage/budget"
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools"
p="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
"$p" -B -m unittest discover -v -s "$d"
scratch=$(mktemp -d)
"$p" -B -m s2r_vantage.ingress "$scratch/接替预算.csv"
cmp "$scratch/接替预算.csv" "$d/接替预算.csv"
echo 'MATCH budget'
