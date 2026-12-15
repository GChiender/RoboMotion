#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
source unit_tests/task_p30w_s2r_reserve/rr/env.sh
"$HOME/miniconda3/envs/isaaclab/bin/python" -B unit_tests/task_p30w_s2r_refuge/wheel/verify_lp.py
